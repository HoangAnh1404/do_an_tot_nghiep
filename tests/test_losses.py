import math
import unittest

import torch
from torch.nn import functional as F

from src.urbanchange.losses import BinaryChangeLoss, ValidationLossMeter


class LossTests(unittest.TestCase):
    def test_default_ce_is_identical_to_existing_pytorch_ce(self):
        torch.manual_seed(3)
        logits = torch.randn(2, 2, 3, 4, requires_grad=True)
        target = torch.randint(0, 2, (2, 3, 4))
        expected = F.cross_entropy(logits, target)
        actual = BinaryChangeLoss()(logits, target)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7))

    def test_weighted_ce_and_foreground_dice_match_hand_calculation(self):
        # Both pixels have p(change)=0.5; one positive, one background.
        logits = torch.zeros(1, 2, 1, 2, requires_grad=True)
        target = torch.tensor([[[0, 1]]])
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        # CE=ln2; Dice=(2*0.5+1)/(1+1+1)=2/3.
        loss = objective(logits, target)
        self.assertAlmostEqual(float(loss), math.log(2) + 1 / 3, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)

    def test_weighted_ce_uses_sum_of_target_weights_as_denominator(self):
        logits = torch.tensor([[[[2., -1., .5]], [[-2., 1., -.5]]]])
        target = torch.tensor([[[0, 1, 1]]])
        expected = F.cross_entropy(logits, target, weight=torch.tensor([1., 4.]))
        actual = BinaryChangeLoss(class_weights=[1, 4])(logits, target)
        self.assertTrue(torch.allclose(actual, expected))

    def test_padding_is_removed_before_ce_and_dice(self):
        logits = torch.tensor([[[[1., -1., 999.]], [[-1., 1., -999.]]]], requires_grad=True)
        target = torch.tensor([[[0, 1, 99]]])
        valid = torch.tensor([[[True, True, False]]])
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        actual = objective(logits, target, valid)
        expected = objective(logits[..., :2], target[..., :2])
        self.assertTrue(torch.equal(actual, expected))
        actual.backward()
        self.assertTrue(torch.equal(logits.grad[..., 2], torch.zeros_like(logits.grad[..., 2])))

    def test_empty_foreground_is_finite_and_false_positives_are_penalized(self):
        target = torch.zeros(1, 2, 2, dtype=torch.long)
        good = torch.tensor([10., -10.]).view(1, 2, 1, 1).expand(1, 2, 2, 2)
        bad = -good
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        self.assertTrue(torch.isfinite(objective(good, target)))
        self.assertLess(float(objective(good, target)), float(objective(bad, target)))

    def test_validation_aggregates_weighted_ce_and_dice_over_all_valid_pixels(self):
        logits = torch.tensor([[[[1., -2., 3., -.5]], [[-1., 2., -3., .5]]]])
        target = torch.tensor([[[0, 1, 0, 1]]])
        objective = BinaryChangeLoss(name='ce_dice', class_weights=[1, 4])
        meter = ValidationLossMeter(objective)
        # Unequal chunks catch an incorrect average of batch Dice/CE values.
        meter.update(logits[..., :1], target[..., :1])
        meter.update(logits[..., 1:], target[..., 1:])
        result = meter.compute()
        self.assertAlmostEqual(result['loss'], float(objective(logits, target)), places=6)
        self.assertAlmostEqual(result['ce_loss'], float(F.cross_entropy(logits, target)), places=6)
        self.assertEqual(result['loss_name'], 'ce_dice')

    def test_no_valid_pixels_and_invalid_loss_parameters_fail(self):
        with self.assertRaises(ValueError):
            BinaryChangeLoss()(torch.zeros(1, 2, 2, 2), torch.zeros(1, 2, 2, dtype=torch.long),
                               torch.zeros(1, 2, 2, dtype=torch.bool))
        for options in ({'name': 'unknown'}, {'class_weights': [1, -1]},
                        {'class_weights': [1]}, {'dice_weight': -1}, {'smooth': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BinaryChangeLoss(**options)


if __name__ == '__main__':
    unittest.main()
