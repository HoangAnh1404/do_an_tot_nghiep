"""Streaming binary change metrics counted over valid image pixels only."""

import numpy as np


def binary_array(value, name="array"):
    """Convert NumPy arrays or tensors to validated binary NumPy arrays."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if not np.all((array == 0) | (array == 1)):
        raise ValueError("{} must contain only binary values 0 and 1".format(name))
    return array.astype(bool, copy=False)


class BinaryMetrics:
    """Accumulate a confusion matrix without averaging per-image scores."""

    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, prediction, target, valid=None):
        prediction = binary_array(prediction, "prediction")
        target = binary_array(target, "target")
        if prediction.shape != target.shape:
            raise ValueError("prediction and target shapes must match")
        if valid is not None:
            valid = binary_array(valid, "valid mask")
            if valid.shape != target.shape:
                raise ValueError("valid mask and target shapes must match")
            prediction = prediction[valid]
            target = target[valid]
        self.tp += int(np.count_nonzero(prediction & target))
        self.fp += int(np.count_nonzero(prediction & ~target))
        self.fn += int(np.count_nonzero(~prediction & target))
        self.tn += int(np.count_nonzero(~prediction & ~target))

    def compute(self):
        """Return micro metrics; every undefined ratio is explicitly zero."""
        def ratio(numerator, denominator):
            return float(numerator) / denominator if denominator else 0.0

        return {
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "iou": ratio(self.tp, self.tp + self.fp + self.fn),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "pixels": self.tp + self.fp + self.fn + self.tn,
        }
