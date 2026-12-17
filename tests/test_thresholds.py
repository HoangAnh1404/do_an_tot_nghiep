import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io

import numpy as np
import torch
from torch import nn

from src.urbanchange import inference, thresholds
from src.urbanchange.config import load_config
from src.urbanchange.cli import main
from src.urbanchange.metrics import BinaryMetrics
from tests.test_data import make_pair


class ConstantModel(nn.Module):
    def forward(self, a, b):
        return torch.cat((torch.zeros_like(a[:, :1]), torch.ones_like(a[:, :1])), 1)


class ThresholdTests(unittest.TestCase):
    def test_histograms_match_direct_global_metrics_including_threshold_equality(self):
        p = np.array([[0., .5, .7], [.71, .9, 1.]], dtype=np.float32)
        y = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        sweep = thresholds.ThresholdSweep([.5, .7, .9])
        sweep.update(p[:1], y[:1]); sweep.update(p[1:], y[1:])
        for row in sweep.rows():
            meter = BinaryMetrics(); meter.update(p > row['threshold'], y)
            for key, expected in meter.compute().items():
                self.assertEqual(row[key], expected)

    def test_invalid_probabilities_or_labels_cannot_pollute_counts(self):
        sweep = thresholds.ThresholdSweep([.5])
        for p, y in (([[float('nan')]], [[0]]), ([[1.1]], [[0]]), ([[.5]], [[255]])):
            with self.assertRaises(ValueError): sweep.update(np.array(p), np.array(y))
        with self.assertRaises(ValueError): sweep.rows()
        for values in ([float('nan')], [-.1], [True], []):
            with self.assertRaises(ValueError): thresholds.ThresholdSweep(values)

    def test_selection_uses_global_f1_and_deterministic_ties(self):
        rows = [{'threshold': .7, 'f1': .8}, {'threshold': .5, 'f1': .8},
                {'threshold': .9, 'f1': .7}]
        self.assertEqual(thresholds.select_best(rows)['threshold'], .5)
        rows[0]['f1'] = .9
        self.assertEqual(thresholds.select_best(rows)['threshold'], .7)

    def test_histogram_matches_float32_boundary_values_for_dense_grid(self):
        p = np.array([thresholds.DEFAULT_THRESHOLDS], dtype=np.float32)
        y = (np.arange(p.size) % 2).astype(np.uint8)[None]
        sweep = thresholds.ThresholdSweep(thresholds.DEFAULT_THRESHOLDS); sweep.update(p, y)
        for row in sweep.rows():
            meter = BinaryMetrics(); meter.update(p > row['threshold'], y)
            self.assertEqual(row['tp'], meter.tp); self.assertEqual(row['fp'], meter.fp)

    def test_probability_tiling_discards_padding_and_threshold_changes_mask(self):
        a = np.zeros((3, 5, 3), dtype=np.uint8)
        p = inference.predict_probabilities(ConstantModel(), a, a, patch_size=4)
        self.assertEqual(p.shape, (3, 5)); self.assertEqual(p.dtype, np.float32)
        self.assertTrue(np.allclose(p, 1 / (1 + np.exp(-1))))
        self.assertEqual(int(inference.predict_pair(ConstantModel(), a, a, 4, threshold=.5).sum()), 15)
        self.assertEqual(int(inference.predict_pair(ConstantModel(), a, a, 4, threshold=.8).sum()), 0)

    def test_val_only_tuning_exports_scope_figures_and_bound_decision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pair = make_pair(root / 'data', split='val', shape=(3, 5))
            output = root / 'out'
            report = thresholds.tune_thresholds(ConstantModel(), [pair], output,
                        total_val_pairs=1, checkpoint_sha256='a'*64, patch_size=4,
                        thresholds=[.5, .8], save_limit=1)
            self.assertEqual(report['baseline']['pixels'], 15)
            self.assertEqual(report['selection_scope'], 'full_val')
            self.assertTrue((output / 'threshold_curve.png').is_file())
            self.assertTrue((output / 'baseline' / 'errors' / 'tile.png').is_file())
            decision = thresholds.load_threshold_artifact(output / 'threshold.json', 'a'*64,
                          {'patch_size': 4, 'mean': [.5]*3, 'std': [.5]*3})
            self.assertEqual(decision, report['threshold'])
            with self.assertRaises(ValueError):
                thresholds.load_threshold_artifact(output / 'threshold.json', 'b'*64, report['preprocessing'])
            with self.assertRaises(ValueError):
                thresholds.load_threshold_artifact(output / 'threshold.json', 'a'*64,
                          dict(report['preprocessing'], patch_size=8))
            with self.assertRaises(ValueError):
                thresholds.tune_thresholds(ConstantModel(), [make_pair(root/'test', split='test')],
                    root/'bad', total_val_pairs=1, checkpoint_sha256='a'*64, patch_size=4)
            subset = thresholds.tune_thresholds(ConstantModel(), [pair], root/'subset',
                     total_val_pairs=2, checkpoint_sha256='a'*64, patch_size=4, save_limit=0)
            self.assertFalse(subset['finalized'])
            with self.assertRaises(ValueError):
                thresholds.load_threshold_artifact(root/'subset'/'threshold.json','a'*64,subset['preprocessing'])

    def test_ce2_ablation_changes_only_class_weight_and_output_paths(self):
        old = load_config('configs/changeformer_improved.json')
        new = load_config('configs/changeformer_precision_ce2.json')
        self.assertEqual(new['loss']['class_weights'], [1., 2.])
        self.assertNotEqual(old['train']['run_dir'], new['train']['run_dir'])
        old, new = copy.deepcopy(old), copy.deepcopy(new)
        for cfg in (old, new):
            cfg['loss'].pop('class_weights'); cfg['train'].pop('run_dir'); cfg.pop('eval')
        self.assertEqual(old, new)

    def test_cli_tunes_val_only_and_predict_accepts_numeric_threshold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ('train', 'val', 'test'):
                make_pair(root/'data', split=split, name=split+'_tile', shape=(3,5))
            path = root/'config.json'
            path.write_text(json.dumps({'device':'cpu', 'data':{'root':str(root/'data')},
                                        'train':{'amp':False}, 'eval':{'checkpoint':'ignored.pt'}}))
            cfg = load_config(path); cfg['data']['patch_size'] = 4
            loaded = (ConstantModel(), cfg, torch.device('cpu'), {'sha256':'a'*64})
            with patch('src.urbanchange.cli.load_inference_model', return_value=loaded), \
                    contextlib.redirect_stdout(io.StringIO()):
                main(['tune-threshold','--config',str(path),'--output',str(root/'tuned'),
                      '--thresholds','.5','.8'])
                a = root/'data'/'val'/'Image1'/'val_tile.png'
                main(['predict','--config',str(path),'--before',str(a),'--after',str(a),
                      '--threshold','.8','--output',str(root/'predicted')])
                main(['predict','--config',str(path),'--before',str(a),'--after',str(a),
                      '--threshold-file',str(root/'tuned'/'threshold.json'),
                      '--output',str(root/'calibrated')])
            result = json.loads((root/'predicted'/'prediction.json').read_text())
            self.assertEqual(result['decision_threshold'], .8)
            self.assertEqual(result['predicted_change_pixels'], 0)
            calibrated = json.loads((root/'calibrated'/'prediction.json').read_text())
            self.assertEqual(calibrated['inference_precision'], 'fp32')
            self.assertEqual(calibrated['predicted_change_pixels'], 15)
            self.assertEqual(json.loads((root/'tuned'/'threshold.json').read_text())['pair_ids'], ['val_tile'])

    def test_decision_artifact_is_shared_by_demo_and_cli(self):
        cfg = load_config('configs/changeformer_improved.json')
        cfg['eval']['threshold_file'] = None
        cfg['eval']['threshold'] = .8
        value, amp = thresholds.decision_settings(cfg, cfg['data'], {'sha256':'a'*64})
        self.assertEqual(value, .8)
        cfg['eval']['threshold'] = float('nan')
        with self.assertRaises(ValueError): thresholds.decision_settings(cfg, cfg['data'], {})

    def test_artifact_rejects_inconsistent_full_val_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            prep = dict(patch_size=4,mean=[.5]*3,std=[.5]*3)
            report = dict(schema_version=1,threshold=.5,decision_rule=thresholds.DECISION_RULE,
                checkpoint_sha256='a'*64,preprocessing=prep,selection_split='val',
                selection_scope='full_val',finalized=True,inference_precision='fp32',
                evaluated_pair_count=2,total_val_pairs=2,pair_ids=['same','same'])
            path = Path(temporary)/'threshold.json'; path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'pair counts'):
                thresholds.load_threshold_artifact(path,'a'*64,prep)

    def test_nan_padding_is_excluded_from_probability_map(self):
        class PaddingNaN(ConstantModel):
            def forward(self, a, b):
                output = super().forward(a, b)
                output[..., 3, :] = float('nan')
                return output
        a = np.zeros((3,5,3), dtype=np.uint8)
        result = inference.predict_probabilities(PaddingNaN(), a, a, patch_size=4)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result.size, 15)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA needed for actual inference overflow')
    def test_probability_inference_retries_real_fp16_overflow(self):
        from tests.test_training import TinyChange
        model = TinyChange().cuda().eval()
        with torch.no_grad():
            model.conv.weight[0].fill_(20000.); model.conv.weight[1].fill_(-20000.)
            model.conv.bias.zero_()
        a = np.full((3,5,3),255,dtype=np.uint8)
        with contextlib.redirect_stdout(io.StringIO()):
            result = inference.predict_probabilities(model,a,a,4,'cuda',amp=True)
            direct = inference.predict_probabilities(model,a,a,4,'cuda',amp=False)
        np.testing.assert_array_equal(result,direct)


if __name__ == '__main__': unittest.main()
