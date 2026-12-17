"""Non-overlapping full-image tiled inference and pixel-weighted evaluation."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import BinaryMetrics
from .visualize import safe_pair_id, save_prediction


def predict_probabilities(model, a, b, patch_size=256, device="cpu",
                          mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), amp=False):
    """Return FP32 p(change) at original resolution, excluding all padding."""
    from .data import extract_patch, grid_patches, image_tensor

    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 3 or a.shape[-1] != 3 or a.shape != b.shape or min(a.shape[:2]) < 1:
        raise ValueError("before and after must have matching nonempty HWC RGB shapes")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("before and after images must use uint8 pixels")
    if isinstance(patch_size, bool) or not isinstance(patch_size, int) or patch_size < 1:
        raise ValueError("patch_size must be a positive integer")
    if (len(mean) != 3 or len(std) != 3 or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(np.asarray(std) <= 0)):
        raise ValueError("normalization needs three finite means and positive standard deviations")

    device = torch.device(device)
    model = model.to(device)
    model.eval()
    height, width = a.shape[:2]
    probability = np.zeros((height, width), dtype=np.float32)
    with torch.no_grad():
        for window in grid_patches(height, width, patch_size):
            first = image_tensor(extract_patch(a, window, patch_size), mean, std).unsqueeze(0).to(device)
            second = image_tensor(extract_patch(b, window, patch_size), mean, std).unsqueeze(0).to(device)
            enabled = bool(amp and device.type == 'cuda')
            for use_amp in ((True, False) if enabled else (False,)):
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(first, second)
                if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 2, patch_size, patch_size):
                    raise ValueError("model must return a [1, 2, patch_size, patch_size] logits tensor")
                valid_logits = logits[..., :window.height, :window.width]
                if torch.isfinite(valid_logits).all():
                    break
                if not use_amp:
                    raise ValueError("model returned nonfinite logits; refusing to export invalid predictions")
                print('Nonfinite AMP inference at ({}, {}); retrying in FP32'.format(window.y, window.x), flush=True)
                del logits, valid_logits
            tile = valid_logits.float().softmax(dim=1)[0, 1].cpu().numpy()
            probability[window.y:window.y + window.height, window.x:window.x + window.width] = tile
    return probability


def validate_threshold(value):
    if isinstance(value, (bool, str)) or not np.isscalar(value) or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('threshold must be a finite number in [0,1]')
    return float(value)


def predict_pair(model, a, b, patch_size=256, device="cpu",
                 mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), amp=False, threshold=0.5):
    """A pixel changes iff p(change) > threshold; equality stays class zero."""
    threshold = validate_threshold(threshold)
    probability = predict_probabilities(model, a, b, patch_size, device, mean, std, amp)
    return (probability > threshold).astype(np.uint8)


def evaluate_records(model, records, output_dir=None, patch_size=256, device="cpu",
                     mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), amp=False,
                     save_limit=8, evaluation_scope="supplied_records", threshold=0.5):
    """Evaluate supplied records without assuming they represent a full split.

    Metrics aggregate original-resolution confusion counts, so padded pixels
    and unweighted per-pair averages never affect the reported scores. Every
    prediction is exported when an output directory is supplied; ``save_limit``
    caps comparison figures only.
    """
    from .data import load_pair

    records = list(records)
    threshold = validate_threshold(threshold)
    if not records:
        raise ValueError("evaluation requires at least one pair")
    if isinstance(save_limit, bool) or not isinstance(save_limit, int) or save_limit < 0:
        raise ValueError("save_limit must be a nonnegative integer")
    if not isinstance(evaluation_scope, str) or not evaluation_scope.strip():
        raise ValueError("evaluation_scope must describe the supplied selection")
    pair_ids = [safe_pair_id(record.pair_id) for record in records]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("evaluation pair identifiers must be unique")

    totals = BinaryMetrics()
    rows = []
    for index, record in enumerate(records):
        a, b, target = load_pair(record)
        prediction = predict_pair(model, a, b, patch_size, device, mean, std, amp, threshold)
        totals.update(prediction, target)
        pair_metrics = BinaryMetrics()
        pair_metrics.update(prediction, target)
        rows.append(dict(pair_id=record.pair_id, split=record.split, **pair_metrics.compute()))
        if output_dir is not None:
            save_prediction(output_dir, record.pair_id, a, b, prediction, target,
                            save_figure=index < save_limit)

    result = totals.compute()
    result.update({
        "evaluated_pair_count": len(records),
        "evaluated_pair_ids": pair_ids,
        "evaluation_scope": evaluation_scope,
        "splits": sorted(set(record.split for record in records)),
        "aggregation": "global_pixel_confusion_counts",
        "patch_size": patch_size,
        "decision_threshold": threshold,
        "decision_rule": "p_change > threshold",
    })
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow(dict(pair_id="__total__", split="all_supplied", **totals.compute()))
    return result
