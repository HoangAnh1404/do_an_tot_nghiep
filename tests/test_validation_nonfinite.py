"""Numerical failures must identify their validation batch before JSON logging."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.urbanchange.losses import BinaryChangeLoss, ValidationLossMeter
from src.urbanchange.config import DEFAULTS
from src.urbanchange.train import run_training, validate
from tests.test_data import make_pair
from tests.test_training import TinyChange, batches


class ValidationNonfiniteTests(unittest.TestCase):
    def test_bad_statistics_fail_immediately_without_polluting_totals(self):
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                meter = ValidationLossMeter(objective)
                meter.update(torch.zeros(1, 2, 2, 2), target)
                previous = list(meter.totals)
                bad = torch.zeros(1, 2, 2, 2)
                bad[0, 0, 0, 0] = value
                with self.assertRaisesRegex(FloatingPointError, 'Nonfinite validation loss statistics.*ce_sum'):
                    meter.update(bad, target)
                self.assertEqual(meter.totals, previous)
                json.dumps(meter.compute(), allow_nan=False)

    def test_nonfinite_padding_is_excluded_from_loss(self):
        logits = torch.zeros(1, 2, 1, 3)
        logits[0, :, 0, 2] = float('nan')
        target = torch.tensor([[[0, 1, 99]]])
        valid = torch.tensor([[[True, True, False]]])
        meter = ValidationLossMeter(BinaryChangeLoss(name='ce_dice', class_weights=[1, 4]))
        meter.update(logits, target, valid)
        self.assertTrue(math.isfinite(meter.compute()['loss']))
        self.assertEqual(meter.totals[-1], 2)

    def test_one_sided_infinite_logit_cannot_silently_pass_finite_ce(self):
        # CE([0, -inf], class=0) is zero, but the model output is invalid.
        logits = torch.tensor([[[[0.]], [[-float('inf')]]]])
        target = torch.zeros(1, 1, 1, dtype=torch.long)
        meter = ValidationLossMeter(BinaryChangeLoss())
        with self.assertRaisesRegex(FloatingPointError, 'logits'):
            meter.update(logits, target)
        self.assertEqual(meter.totals, [0.] * 7)

    def test_validation_error_identifies_pair_crop_and_batch(self):
        class BadLogits(TinyChange):
            def forward(self, a, b):
                logits = super().forward(a, b)
                logits[0, 0, 0, 0] = float('nan')
                return logits

        data = batches(2)
        data[0]['pair_id'] = ['example_1001']
        data[0]['crop'] = torch.tensor([[256, 512, 4, 4]])
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(FloatingPointError, 'Validation batch 1/2.*example_1001.*256, 512, 4, 4.*ce_sum'):
                validate(BadLogits(), data, torch.device('cpu'))

    def test_failure_saves_diagnostic_weights_and_preserves_last_good_checkpoint(self):
        class BadSecondValidation(TinyChange):
            def __init__(self):
                super().__init__()
                self.validation_calls = 0

            def forward(self, a, b):
                logits = super().forward(a, b)
                if not self.training:
                    self.validation_calls += 1
                    if self.validation_calls == 2:
                        logits[0, 0, 0, 0] = float('nan')
                return logits

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ('train', 'val', 'test'):
                make_pair(root / 'data', split=split, name=split + '_example', shape=(32, 32))
            cfg = copy.deepcopy(DEFAULTS)
            cfg['device'] = 'cpu'
            cfg['data'].update(root=str(root / 'data'), patch_size=32, kind='synthetic_test_only')
            cfg['train'].update(run_dir=str(root / 'run'), epochs=2, amp=False)
            model = BadSecondValidation()
            with patch('src.urbanchange.models.build_model', return_value=model), \
                    patch('src.urbanchange.environment.capture_environment'), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(FloatingPointError, 'validation_failure.pt'):
                    run_training(cfg)
            diagnostic = torch.load(root / 'run' / 'validation_failure.pt', map_location='cpu')
            self.assertTrue(diagnostic['diagnostic_only'])
            self.assertEqual(diagnostic['global_step'], 2)
            self.assertEqual(diagnostic['training_epoch'], 2)
            self.assertEqual(diagnostic['config'], cfg)
            self.assertNotIn('optimizer', diagnostic)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(diagnostic['model_state_dict'][key], tensor))
            last = torch.load(root / 'run' / 'last.pt', map_location='cpu')
            self.assertEqual((last['epoch'], last['global_step']), (1, 1))
            self.assertEqual(len((root / 'run' / 'history.jsonl').read_text().splitlines()), 1)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA needed to reproduce actual FP16 overflow')
    def test_amp_overflow_retries_fp32_and_counts_every_pixel_once(self):
        model = TinyChange().cuda().eval()
        with torch.no_grad():
            model.conv.weight[0].fill_(20000.)
            model.conv.weight[1].fill_(-20000.)
            model.conv.bias.zero_()
        data = batches(3)
        for index, batch in enumerate(data):
            batch['A'].fill_(1. if index == 1 else 0.)
            batch['B'].fill_(1. if index == 1 else 0.)
            batch['pair_id'] = ['example_1188']
            batch['crop'] = torch.tensor([[768, 0, 4, 4]])
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4]).cuda()
        with torch.no_grad(), torch.cuda.amp.autocast():
            overflow = model(data[1]['A'].cuda(), data[1]['B'].cuda())
        self.assertFalse(bool(torch.isfinite(overflow).all()))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            reference = validate(model, data, torch.device('cuda'), amp=False, criterion=objective)
            actual = validate(model, data, torch.device('cuda'), amp=True, criterion=objective)
        self.assertEqual(actual['fp32_retry_batches'], 1)
        self.assertEqual(actual['fp32_retry_samples'], [
            {'batch': 2, 'pair_id': ['example_1188'], 'crop': [[768, 0, 4, 4]]}])
        self.assertEqual(actual['pixels'], 48)
        for key in ('tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'f1', 'iou'):
            self.assertEqual(actual[key], reference[key], key)
        for key in ('loss', 'ce_loss', 'weighted_ce_loss', 'dice_loss'):
            self.assertAlmostEqual(actual[key], reference[key], places=5)
        self.assertIn('retrying in FP32', output.getvalue())
        json.dumps(actual, allow_nan=False)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA needed to test AMP and FP32 attempts')
    def test_nonfinite_fp32_retry_still_stops_validation(self):
        class AlwaysBad(TinyChange):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, a, b):
                self.calls += 1
                return super().forward(a, b) * float('nan')

        model = AlwaysBad().cuda()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(FloatingPointError, 'FP32 retry failed'):
                validate(model, batches(1), torch.device('cuda'), amp=True)
        self.assertEqual(model.calls, 2)


if __name__ == '__main__':
    unittest.main()
