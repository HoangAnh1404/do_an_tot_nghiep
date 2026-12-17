from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from src.urbanchange.data import ChangeDataset
from tests.test_data import make_pair


class PositiveSamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.record = make_pair(self.root, name='sparse', shape=(32, 40))
        mask = np.zeros((32, 40, 3), dtype=np.uint8)
        mask[15, 19, 2] = 255
        Image.fromarray(mask).save(self.record.new)
        Image.fromarray(np.zeros_like(mask)).save(self.record.dem)

    def dataset(self, probability, **kwargs):
        return ChangeDataset([self.record], patch_size=8, training=True, augment=False,
                             positive_crop_probability=probability, **kwargs)

    def test_positive_crop_contains_sparse_change_and_corresponding_image_pixels(self):
        random.seed(31)
        dataset = self.dataset(1.0)
        for _ in range(12):
            sample = dataset[0]
            self.assertEqual(int(sample['M'].sum()), 1)
            self.assertGreater(sample['change_fraction'], 0)
            y, x, _, _ = sample['crop'].tolist()
            self.assertEqual(int(sample['M'][15-y, 19-x]), 1)
            self.assertTrue(torch.equal(sample['A'], sample['B']))

    def test_empty_mask_pairs_are_retained_as_uniform_background_crops(self):
        Image.fromarray(np.zeros((32, 40, 3), dtype=np.uint8)).save(self.record.new)
        dataset = self.dataset(1.0)
        sample = dataset[0]
        self.assertEqual(len(dataset), 1)
        self.assertEqual(int(sample['M'].sum()), 0)
        self.assertEqual(sample['crop_strategy'], 'random_empty_pair')

    def test_impossible_positive_fraction_uses_bounded_best_effort(self):
        sample = self.dataset(1.0, min_change_fraction=1.0, positive_crop_attempts=2)[0]
        self.assertEqual(sample['crop_strategy'], 'positive_best_effort')
        self.assertAlmostEqual(sample['change_fraction'], 1 / 64)

    def test_zero_probability_preserves_original_crop_rng_sequence(self):
        random.seed(42)
        expected_y, expected_x = random.randint(0, 24), random.randint(0, 32)
        expected_state = random.getstate()
        random.seed(42)
        sample = self.dataset(0.0)[0]
        self.assertEqual(sample['crop'].tolist(), [expected_y, expected_x, 8, 8])
        self.assertEqual(random.getstate(), expected_state)

    def test_validation_grid_and_rng_are_unchanged_by_sampling_configuration(self):
        dataset = ChangeDataset([self.record], patch_size=8, training=False,
                                positive_crop_probability=1.0)
        random.seed(20)
        state = random.getstate()
        first = dataset[0]
        self.assertEqual(len(dataset), 20)
        self.assertEqual(first['crop'].tolist(), [0, 0, 8, 8])
        self.assertTrue(torch.equal(first['M'], dataset[0]['M']))
        self.assertEqual(random.getstate(), state)

    def test_mixed_sampling_keeps_random_branch_and_synchronized_augmentation(self):
        random.seed(19)
        dataset = ChangeDataset([self.record], patch_size=8, training=True,
                                positive_crop_probability=.5, augment=True)
        strategies = set()
        for _ in range(50):
            sample = dataset[0]
            strategies.add(sample['crop_strategy'])
            self.assertTrue(torch.equal(sample['A'], sample['B']))
            self.assertTrue(set(sample['M'].unique().tolist()).issubset({0, 1}))
        self.assertIn('positive', strategies)
        self.assertIn('random', strategies)


if __name__ == '__main__':
    unittest.main()
