import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from src.urbanchange.train import train_epoch, save_checkpoint, restore_checkpoint
from src.urbanchange.config import load_config


class TinyChange(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 2, 1)

    def forward(self, a, b):
        return self.conv(torch.cat([a, b], dim=1))


def batches(n=3):
    g = torch.Generator().manual_seed(2)
    return [dict(A=torch.rand(1, 3, 4, 4, generator=g),
                 B=torch.rand(1, 3, 4, 4, generator=g),
                 M=torch.randint(0, 2, (1, 4, 4), generator=g),
                 valid=torch.ones(1, 4, 4, dtype=torch.bool)) for _ in range(n)]


class TrainingTests(unittest.TestCase):
    def test_partial_accumulation_matches_reference_and_excludes_padding(self):
        torch.manual_seed(4)
        model = TinyChange()
        reference = TinyChange()
        reference.load_state_dict(model.state_dict())
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        refopt = torch.optim.SGD(reference.parameters(), lr=0.1)
        data = batches()
        # Poison padded targets: they must not contribute to CE.
        for batch in data:
            batch['valid'][:, -1] = False
            batch['M'][:, -1] = 99
        for group in (data[:2], data[2:]):
            refopt.zero_grad()
            for batch in group:
                out = reference(batch['A'], batch['B']).permute(0, 2, 3, 1)
                loss = nn.functional.cross_entropy(out[batch['valid']], batch['M'][batch['valid']])
                (loss / len(group)).backward()
            refopt.step()
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        stats = train_epoch(model, data, opt, scaler, 'cpu', accumulation_steps=2)
        self.assertEqual(stats['updates'], 2)
        self.assertEqual(stats['batches'], 3)
        for actual, expected in zip(model.parameters(), reference.parameters()):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-7))

    def test_complete_resume_restores_optimizer_scheduler_rng_and_step(self):
        import random
        import numpy as np
        model = TinyChange()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=.5)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        train_epoch(model, batches(1), opt, scaler, 'cpu')
        scheduler.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'last.pt'
            config = {'seed': 123}
            save_checkpoint(path, model, opt, scheduler, scaler, epoch=2,
                            next_batch=3, global_step=7, best_f1=.4, config=config)
            expected = (random.random(), np.random.rand(), torch.rand(1))
            copy = TinyChange()
            other = torch.optim.AdamW(copy.parameters(), lr=.2)
            sched2 = torch.optim.lr_scheduler.StepLR(other, 1, gamma=.5)
            state = restore_checkpoint(path, copy, other, sched2, scaler)
            self.assertEqual(state['global_step'], 7)
            self.assertEqual(state['next_batch'], 3)
            self.assertEqual(state['best_f1'], .4)
            self.assertEqual(other.param_groups[0]['lr'], opt.param_groups[0]['lr'])
            self.assertEqual(sched2.state_dict(), scheduler.state_dict())
            self.assertEqual(len(other.state), len(opt.state))
            self.assertEqual(expected[0], random.random())
            self.assertEqual(expected[1], np.random.rand())
            self.assertTrue(torch.equal(expected[2], torch.rand(1)))

    def test_config_rejects_string_boolean(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.json'
            path.write_text(json.dumps({'train': {'amp': 'False'}}))
            with self.assertRaisesRegex(ValueError, 'boolean'):
                load_config(path)


if __name__ == '__main__':
    unittest.main()
