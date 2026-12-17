"""Resume at an optimizer boundary inside an epoch matches uninterrupted work."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.urbanchange.config import DEFAULTS
from src.urbanchange.train import run_training


class DropoutChange(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(6, 4, 1), nn.Dropout(.2), nn.Conv2d(4, 2, 1))

    def forward(self, a, b):
        return self.net(torch.cat((a, b), dim=1))


class OverflowSuffixScaler:
    """CPU simulation of GradScaler: first update succeeds, suffix overflows."""
    def __init__(self):
        self.calls, self.value = 0, 1024.

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        if self.calls == 0:
            optimizer.step()

    def update(self):
        if self.calls > 0:
            self.value /= 2
        self.calls += 1

    def get_scale(self):
        return self.value

    def is_enabled(self):
        return True

    def state_dict(self):
        return {'calls': self.calls, 'value': self.value}

    def load_state_dict(self, state):
        self.calls, self.value = state['calls'], state['value']


class ResumeIntegrationTests(unittest.TestCase):
    def test_combined_loss_and_positive_sampling_resume_exactly(self):
        self.run_case(overflow=False, improved=True)

    def test_legacy_config_without_new_fields_can_resume(self):
        self.run_case(overflow=False, legacy=True)

    def test_mid_epoch_resume_matches_weights_and_scheduler(self):
        self.run_case(overflow=False)

    def test_resume_scheduler_remembers_updates_before_all_overflow_suffix(self):
        with patch('src.urbanchange.train.torch.cuda.amp.GradScaler', side_effect=lambda **_: OverflowSuffixScaler()):
            self.run_case(overflow=True)

    def run_case(self, overflow, improved=False, legacy=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, count in (('train', 5), ('val', 1), ('test', 1)):
                for index in range(count):
                    values = np.arange(36 * 40, dtype=np.uint16).reshape(36, 40)
                    rgb = np.repeat(((values + index) % 256).astype(np.uint8)[..., None], 3, 2)
                    new, dem = np.zeros_like(rgb), np.zeros_like(rgb)
                    new[..., 2] = ((values % 5) == index) * 255
                    dem[..., 0] = ((values % 9) == index) * 255
                    for folder, image in (('Image1', rgb), ('Image2', rgb[:, ::-1]), ('label1', new), ('label2', dem)):
                        target = root / 'data' / split / folder / '{}_{}.png'.format(split, index)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(image).save(target)
            config = copy.deepcopy(DEFAULTS)
            config['device'] = 'cpu'
            config['data'].update(root=str(root / 'data'), patch_size=32)
            config['train'].update(epochs=1 if overflow else 2, amp=False, run_dir=str(root / 'full'))
            if improved:
                config['data'].update(positive_crop_probability=.5, min_change_fraction=.01, positive_crop_attempts=3)
                config['loss'] = dict(name='ce_dice', class_weights=[1, 4], ce_weight=1., dice_weight=1., smooth=1.)
            with patch('src.urbanchange.models.build_model', side_effect=lambda _: DropoutChange()), \
                    patch('src.urbanchange.environment.capture_environment'), contextlib.redirect_stdout(io.StringIO()):
                run_training(config)
                interrupted = copy.deepcopy(config)
                bound = 1 if overflow else 3
                interrupted['train'].update(run_dir=str(root / 'resumed'), max_updates=bound)
                run_training(interrupted)
                halfway = torch.load(root / 'resumed' / 'last.pt', map_location='cpu')
                self.assertEqual((halfway['epoch'], halfway['next_batch'], halfway['global_step']), (0, bound, bound))
                if legacy:
                    halfway['config'].pop('loss', None)
                    for key in ('positive_crop_probability', 'min_change_fraction', 'positive_crop_attempts'):
                        halfway['config']['data'].pop(key, None)
                    torch.save(halfway, root / 'resumed' / 'last.pt')
                interrupted['train']['max_updates'] = None
                run_training(interrupted, root / 'resumed' / 'last.pt')
            complete = torch.load(root / 'full' / 'last.pt', map_location='cpu')
            resumed = torch.load(root / 'resumed' / 'last.pt', map_location='cpu')
            self.assertEqual(resumed['global_step'], 1 if overflow else 10)
            self.assertEqual(resumed['epoch'], 1 if overflow else 2)
            self.assertEqual(resumed['scheduler'], complete['scheduler'])
            for key, tensor in complete['model_state_dict'].items():
                self.assertTrue(torch.equal(tensor, resumed['model_state_dict'][key]), key)
            for index in complete['optimizer']['state']:
                for key, value in complete['optimizer']['state'][index].items():
                    other = resumed['optimizer']['state'][index][key]
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(value, other))
                    else:
                        self.assertEqual(value, other)


if __name__ == '__main__':
    unittest.main()
