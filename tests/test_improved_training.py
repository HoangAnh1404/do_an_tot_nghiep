import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.urbanchange.config import DEFAULTS, load_config
from src.urbanchange.losses import BinaryChangeLoss
from src.urbanchange.train import _resume_signature, train_epoch, validate
from tests.test_training import TinyChange, batches


class ImprovedTrainingTests(unittest.TestCase):
    def test_training_uses_combined_objective_with_partial_accumulation(self):
        torch.manual_seed(5)
        model, reference = TinyChange(), TinyChange()
        reference.load_state_dict(model.state_dict())
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        data = batches(3)
        for group in (data[:2], data[2:]):
            ref_optimizer.zero_grad()
            for batch in group:
                loss = objective(reference(batch['A'], batch['B']), batch['M'], batch['valid'])
                (loss / len(group)).backward()
            ref_optimizer.step()
        with contextlib.redirect_stdout(io.StringIO()):
            stats = train_epoch(model, data, optimizer, torch.cuda.amp.GradScaler(enabled=False),
                                'cpu', accumulation_steps=2, criterion=objective)
        self.assertEqual(stats['updates'], 2)
        self.assertEqual(stats['loss_name'], 'ce_dice')
        for actual, expected in zip(model.parameters(), reference.parameters()):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-7))

    def test_validation_reports_global_objective_and_plain_ce(self):
        model = TinyChange()
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        data = batches(2)
        data[0]['valid'][:, -1] = False
        data[0]['M'][:, -1] = 99
        with contextlib.redirect_stdout(io.StringIO()):
            result = validate(model, data, torch.device('cpu'), criterion=objective)
        # Concatenate the two original patches; padding must be absent from loss/counts.
        logits = torch.cat([model(batch['A'], batch['B']) for batch in data])
        target = torch.cat([batch['M'] for batch in data])
        valid = torch.cat([batch['valid'] for batch in data])
        self.assertAlmostEqual(result['loss'], float(objective(logits, target, valid)), places=6)
        self.assertIn('ce_loss', result)
        self.assertEqual(result['pixels'], 28)

    def test_old_resume_config_matches_explicit_new_defaults(self):
        legacy = copy.deepcopy(DEFAULTS)
        legacy.pop('loss', None)
        for key in ('positive_crop_probability', 'min_change_fraction', 'positive_crop_attempts'):
            legacy['data'].pop(key, None)
        modern = copy.deepcopy(legacy)
        modern['data'].update(positive_crop_probability=0.0, min_change_fraction=.001, positive_crop_attempts=10)
        modern['loss'] = dict(name='ce', class_weights=None, ce_weight=1.0, dice_weight=1.0, smooth=1.0)
        self.assertEqual(_resume_signature(legacy), _resume_signature(modern))
        changed = copy.deepcopy(modern)
        changed['loss']['class_weights'] = [1, 4]
        self.assertNotEqual(_resume_signature(legacy), _resume_signature(changed))

    def test_json_supports_new_controls_and_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'config.json'
            path.write_text(json.dumps({'data': {'positive_crop_probability': .5},
                                        'loss': {'name': 'ce_dice', 'class_weights': [1, 4]}}))
            config = load_config(path)
            self.assertEqual(config['data']['positive_crop_probability'], .5)
            self.assertEqual(config['loss']['name'], 'ce_dice')
            for update in ({'data': {'positive_crop_probability': 1.1}},
                           {'data': {'positive_crop_attempts': 0}},
                           {'data': {'positive_crop_probability': True}},
                           {'loss': {'class_weights': [1, float('nan')]}},
                           {'loss': {'dice_weight': -1}}):
                path.write_text(json.dumps(update))
                with self.subTest(update=update), self.assertRaises(ValueError):
                    load_config(path)


if __name__ == '__main__':
    unittest.main()
