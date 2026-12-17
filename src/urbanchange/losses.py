"""Two-logit CE and foreground soft Dice, excluding all padded pixels."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class BinaryChangeLoss(nn.Module):
    def __init__(self, name='ce', class_weights=None, ce_weight=1.0,
                 dice_weight=1.0, smooth=1.0):
        super().__init__()
        if name not in ('ce', 'ce_dice'):
            raise ValueError('loss.name must be ce or ce_dice')
        if (not all(math.isfinite(float(x)) for x in (ce_weight, dice_weight, smooth))
                or ce_weight <= 0 or dice_weight < 0 or smooth <= 0):
            raise ValueError('CE coefficient/smoothing must be positive; Dice coefficient nonnegative')
        if class_weights is not None:
            if len(class_weights) != 2 or any(not math.isfinite(float(x)) or x <= 0 for x in class_weights):
                raise ValueError('class_weights must contain two finite positive numbers')
            weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            weights = None
        self.register_buffer('class_weights', weights)
        self.name, self.ce_weight = name, float(ce_weight)
        self.dice_weight, self.smooth = float(dice_weight), float(smooth)

    def _select(self, logits, target, valid):
        if logits.ndim != 4 or logits.shape[1] != 2 or target.shape != logits.shape[:1] + logits.shape[2:]:
            raise ValueError('Expected logits[B,2,H,W] and target[B,H,W]')
        if target.dtype != torch.long:
            raise ValueError('Target must be torch.long class indices')
        if valid is None:
            valid = torch.ones_like(target, dtype=torch.bool)
        if valid.shape != target.shape or valid.dtype != torch.bool:
            raise ValueError('valid must be a boolean tensor matching target')
        if not valid.any():
            raise ValueError('Loss needs at least one valid pixel')
        # FP32 protects softmax/Dice reductions when model logits are AMP FP16.
        selected = logits.permute(0, 2, 3, 1)[valid].float()
        return selected, target[valid]

    def _weights(self, selected):
        return None if self.class_weights is None else self.class_weights.to(selected)

    def forward(self, logits, target, valid=None):
        selected, labels = self._select(logits, target, valid)
        ce = F.cross_entropy(selected, labels, weight=self._weights(selected))
        if self.name == 'ce':
            return self.ce_weight * ce
        probability = selected.softmax(dim=1)[:, 1]
        foreground = labels.float()
        dice = 1 - (2 * (probability * foreground).sum() + self.smooth) / (
            probability.sum() + foreground.sum() + self.smooth)
        return self.ce_weight * ce + self.dice_weight * dice

    def statistics(self, logits, target, valid=None):
        """Additive terms, permitting exact global validation loss reduction."""
        selected, labels = self._select(logits, target, valid)
        pixel_ce = F.cross_entropy(selected, labels, reduction='none')
        weights = self._weights(selected)
        pixel_weights = torch.ones_like(pixel_ce) if weights is None else weights[labels]
        zero = selected.new_zeros(())
        intersection, prediction_sum, target_sum = zero, zero, zero
        if self.name == 'ce_dice':
            probability = selected.softmax(dim=1)[:, 1]
            foreground = labels.float()
            intersection = (probability * foreground).sum()
            prediction_sum, target_sum = probability.sum(), foreground.sum()
        return torch.stack((pixel_ce.sum(), (pixel_ce * pixel_weights).sum(),
                            pixel_weights.sum(), intersection, prediction_sum,
                            target_sum, selected.new_tensor(labels.numel())))


class ValidationLossMeter:
    def __init__(self, objective):
        self.objective = objective
        self.totals = [0.0] * 7

    def update(self, logits, target, valid=None):
        values = self.objective.statistics(logits, target, valid).detach().cpu().tolist()
        # Check before accumulating: one bad patch would otherwise poison the
        # whole validation loss and fail much later at strict JSON serialization.
        names = ('ce_sum', 'weighted_ce_sum', 'weight_sum', 'intersection',
                 'prediction_sum', 'target_sum', 'valid_pixels')
        invalid = ['{}={}'.format(name, value) for name, value in zip(names, values)
                   if not math.isfinite(value)]
        # A one-sided -Inf can still yield finite CE for the other class.
        # Reject invalid model outputs too, while continuing to exclude padding.
        selected_logits = logits.permute(0, 2, 3, 1)
        if valid is not None:
            selected_logits = selected_logits[valid]
        if not torch.isfinite(selected_logits).all():
            invalid.append('logits contain NaN/Inf')
        if invalid:
            raise FloatingPointError('Nonfinite validation loss statistics: ' + ', '.join(invalid))
        self.totals = [old + value for old, value in zip(self.totals, values)]

    def compute(self):
        ce_sum, numerator, denominator, intersection, prediction, target, pixels = self.totals
        if pixels <= 0:
            raise ValueError('Validation loss needs at least one valid pixel')
        weighted_ce = numerator / denominator
        dice = 0.0
        if self.objective.name == 'ce_dice':
            dice = 1 - (2 * intersection + self.objective.smooth) / (prediction + target + self.objective.smooth)
        return {'loss': self.objective.ce_weight * weighted_ce + self.objective.dice_weight * dice,
                'ce_loss': ce_sum / pixels, 'weighted_ce_loss': weighted_ce,
                'dice_loss': dice, 'loss_name': self.objective.name}


def build_loss(config=None):
    return BinaryChangeLoss(**(config or {}))
