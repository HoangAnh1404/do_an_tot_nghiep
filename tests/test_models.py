"""CPU contract tests for official ChangeFormer integration and weight loading."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urbanchange.models import ChangeFormerAdapter, build_model
from urbanchange.weights import WeightLoadError, load_weights


class WeightLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "weights.pt"

    def test_nested_wrapper_and_module_prefix_load_actual_parameters(self):
        model = nn.Linear(3, 2)
        torch.save({"model_state_dict": {"module.net_G.weight": torch.full((2, 3), 4.),
                                         "module.net_G.bias": torch.tensor([5., 6.])}}, self.path)
        report = load_weights(model, self.path)
        self.assertTrue(torch.equal(model.weight, torch.full((2, 3), 4.)))
        self.assertTrue(torch.equal(model.bias, torch.tensor([5., 6.])))
        self.assertEqual(report["counts"], {"loaded": 2, "missing": 0, "unexpected": 0, "mismatched": 0})
        self.assertEqual(len(report["sha256"]), 64)

    def test_adapter_prefix_maps_official_keys(self):
        model = nn.Module()
        model.model = nn.Linear(3, 2)
        torch.save({"model": {"weight": torch.ones(2, 3), "bias": torch.ones(2)}}, self.path)
        report = load_weights(model, self.path)
        self.assertEqual(report["counts"]["loaded"], 2)
        self.assertTrue(torch.equal(model.model.weight, torch.ones(2, 3)))

    def test_official_training_checkpoint_model_g_wrapper_loads(self):
        model = nn.Linear(3, 2)
        torch.save({"epoch_id": 176, "model_G_state_dict": {
            "weight": torch.full((2, 3), 8.), "bias": torch.ones(2)},
            "optimizer_G_state_dict": {"state": {}}}, self.path)
        report = load_weights(model, self.path)
        self.assertEqual(report["wrapper"], "model_G_state_dict")
        self.assertTrue(torch.equal(model.weight, torch.full((2, 3), 8.)))

    def test_mismatch_writes_report_and_does_not_mutate_even_partial(self):
        model = nn.Linear(3, 2)
        before = model.bias.detach().clone()
        torch.save({"state_dict": {"weight": torch.ones(4, 3), "bias": torch.ones(2)}}, self.path)
        report_path = Path(self.temp.name) / "report.json"
        with self.assertRaises(WeightLoadError) as caught:
            load_weights(model, self.path, report_path=report_path, allow_partial=True)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["counts"]["mismatched"], 1)
        self.assertEqual(report["status"], "error")
        self.assertEqual(caught.exception.report["mismatched"][0]["model_shape"], [2, 3])
        self.assertTrue(torch.equal(model.bias, before))

    def test_strict_missing_parameters_fail_before_mutation(self):
        model = nn.Linear(3, 2)
        before = model.weight.detach().clone()
        torch.save({"weight": torch.ones(2, 3)}, self.path)
        with self.assertRaises(WeightLoadError) as caught:
            load_weights(model, self.path)
        self.assertEqual(caught.exception.report["missing"], ["bias"])
        self.assertTrue(torch.equal(model.weight, before))

    def test_encoder_backbone_is_explicitly_mapped_in_partial_mode(self):
        model = nn.Module()
        model.model = nn.Module()
        model.model.Tenc_x2 = nn.Linear(3, 2)
        model.model.TDec_x2 = nn.Linear(2, 2)
        torch.save({"state_dict": {"backbone.weight": torch.full((2, 3), 7.),
                                    "backbone.bias": torch.ones(2),
                                    "decode_head.weight": torch.ones(1)}}, self.path)
        report = load_weights(model, self.path, allow_partial=True)
        self.assertEqual(report["counts"], {"loaded": 2, "missing": 2, "unexpected": 1, "mismatched": 0})
        self.assertTrue(torch.equal(model.model.Tenc_x2.weight, torch.full((2, 3), 7.)))

    def test_no_matching_keys_fails_even_with_partial_loading(self):
        torch.save({"unrelated.weight": torch.ones(2, 3)}, self.path)
        with self.assertRaises(WeightLoadError) as caught:
            load_weights(nn.Linear(3, 2), self.path, allow_partial=True)
        self.assertEqual(caught.exception.report["counts"]["loaded"], 0)

    def test_duplicate_prefix_aliases_fail_before_any_parameter_changes(self):
        model = nn.Linear(3, 2)
        before = model.weight.detach().clone()
        torch.save({"weight": torch.ones(2, 3), "module.weight": torch.zeros(2, 3),
                    "bias": torch.ones(2)}, self.path)
        with self.assertRaises(WeightLoadError) as caught:
            load_weights(model, self.path, allow_partial=True)
        self.assertEqual(len(caught.exception.report["ambiguous"]), 1)
        self.assertTrue(torch.equal(model.weight, before))


class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_unet_pair_forward_backward_batch_one(self):
        model = build_model({"name": "unet_ef", "base_channels": 4, "n_class": 2})
        a = torch.randn(1, 3, 32, 32)
        logits = model(a, torch.randn_like(a))
        self.assertEqual(tuple(logits.shape), (1, 2, 32, 32))
        logits.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_model_rejects_misaligned_pair(self):
        model = build_model({"name": "unet_ef", "base_channels": 4})
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 32, 32), torch.randn(1, 3, 32, 64))

    def test_factory_rejects_unknown_name(self):
        with self.assertRaises(ValueError):
            build_model({"name": "invented_model"})

    def test_existing_unrelated_models_package_is_preserved(self):
        unrelated = types.ModuleType("models")
        with patch.dict(sys.modules, {"models": unrelated}):
            with self.assertRaises(ImportError):
                build_model({"name": "changeformer_v6", "repo": "ChangeFormer"})
            self.assertIs(sys.modules["models"], unrelated)

    def test_official_changeformer_returns_final_raw_logits(self):
        model = build_model({"name": "changeformer_v6", "repo": "ChangeFormer", "embed_dim": 256})
        self.assertIsInstance(model, ChangeFormerAdapter)
        self.assertEqual(type(model.model).__name__, "ChangeFormerV6")
        self.assertFalse(model.model.TDec_x2.output_softmax)
        model.eval()
        a, b = torch.randn(1, 3, 32, 32), torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            expected = model.model(a, b)[-1]
            logits = model(a, b)
        self.assertEqual(tuple(logits.shape), (1, 2, 32, 32))
        self.assertTrue(torch.equal(logits, expected))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 48, 32), torch.randn(1, 3, 48, 32))


if __name__ == "__main__":
    unittest.main()
