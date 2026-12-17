"""Contracts for the torchvision FCN-ResNet50 early-fusion baseline."""
from pathlib import Path
import unittest
from unittest.mock import patch

from src.urbanchange.config import load_config, normalize_config


class FCNConfigTests(unittest.TestCase):
    def test_factory_config_accepts_binary_fcn(self):
        cfg = normalize_config({'model': {'name': 'fcn_resnet50_ef'}})
        self.assertEqual(cfg['model']['n_class'], 2)

    def test_full_recipe_matches_unet_baseline_except_model_and_paths(self):
        fcn = load_config('configs/fcn_levir_train.json')
        unet = load_config('configs/unet_levir_train.json')
        self.assertEqual(fcn['data'], unet['data'])
        self.assertEqual(fcn['loss'], unet['loss'])
        self.assertEqual(fcn['seed'], unet['seed'])
        for key, value in unet['train'].items():
            if key != 'run_dir':
                self.assertEqual(fcn['train'][key], value, key)
        self.assertEqual(fcn['model']['name'], 'fcn_resnet50_ef')
        self.assertNotEqual(fcn['train']['run_dir'], unet['train']['run_dir'])
        smoke = load_config('configs/fcn_levir_smoke.json')
        self.assertEqual(smoke['train']['max_updates'], 10)
        self.assertEqual(smoke['data']['val_limit'], 1)
        self.assertEqual(smoke['data']['patch_size'], 256)

    def test_rejects_nonbinary_classes_and_unsupported_patch_sizes(self):
        with self.assertRaises(ValueError):
            normalize_config({'model': {'name': 'fcn_resnet50_ef', 'n_class': 3}})
        for size in (16, 48):
            with self.assertRaisesRegex(ValueError, 'FCN patch_size'):
                normalize_config({'model': {'name': 'fcn_resnet50_ef'},
                                  'data': {'patch_size': size}})


class FCNModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def test_real_fcn_offline_early_fusion_raw_logits_backward_and_strict_reload(self):
        import torch
        from torch import nn
        from torchvision.models.segmentation import FCN
        from src.urbanchange.models import build_model
        from src.urbanchange.weights import load_weights
        import tempfile

        # A hidden ImageNet-backbone download is a regression even if COCO is disabled.
        with patch('torchvision.models.resnet.load_state_dict_from_url',
                   side_effect=AssertionError('Unexpected backbone weights')), \
                patch('torchvision.models.segmentation.segmentation.load_state_dict_from_url',
                      side_effect=AssertionError('Unexpected segmentation weights')):
            model = build_model({'name': 'fcn_resnet50_ef', 'n_class': 2})
        self.assertIsInstance(model.model, FCN)
        self.assertIsNone(model.model.aux_classifier)
        self.assertEqual(model.model.backbone.conv1.in_channels, 6)
        self.assertEqual(model.model.classifier[-1].out_channels, 2)
        a, b = torch.randn(1, 3, 32, 32), torch.randn(1, 3, 32, 32)
        fused_inputs = []
        hook = model.model.backbone.conv1.register_forward_pre_hook(
            lambda module, inputs: fused_inputs.append(inputs[0].detach().clone()))
        model.train()
        logits = model(a, b)
        hook.remove()
        self.assertEqual(tuple(logits.shape), (1, 2, 32, 32))
        self.assertTrue(torch.equal(fused_inputs[0], torch.cat((a, b), dim=1)))
        target = torch.randint(0, 2, (1, 32, 32), dtype=torch.long)
        nn.functional.cross_entropy(logits, target).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        # Both temporal halves of the first convolution receive gradients.
        self.assertGreater(model.model.backbone.conv1.weight.grad[:, :3].abs().sum().item(), 0)
        self.assertGreater(model.model.backbone.conv1.weight.grad[:, 3:].abs().sum().item(), 0)
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            reference = model.model(torch.cat((a, b), 1))['out']
            self.assertTrue(torch.equal(model(a, b), reference))
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'fcn.pt'
            torch.save({'model_state_dict': model.state_dict()}, checkpoint)
            model.model.classifier[-1].weight.data.zero_()
            report = load_weights(model, checkpoint)
            self.assertEqual(report['status'], 'loaded')
            self.assertEqual(report['counts']['missing'], 0)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(a, b), reference))
        with self.assertRaises(ValueError):
            model(a, torch.randn(1, 3, 32, 64))


if __name__ == '__main__':
    unittest.main()
