"""Validation-only probability threshold selection with streaming pixel counts."""
import csv
import json
from pathlib import Path

import numpy as np

from .config import resolve_path, write_json
from .inference import predict_probabilities, validate_threshold
from .metrics import BinaryMetrics, binary_array
from .visualize import safe_pair_id, save_prediction

DEFAULT_THRESHOLDS = [i / 20 for i in range(1, 20)]
DECISION_RULE = 'p_change > threshold'


class ThresholdSweep:
    def __init__(self, thresholds):
        values = list(thresholds)
        if not values:
            raise ValueError('Provide at least one threshold')
        self.thresholds = sorted(set(validate_threshold(x) for x in values) | {.5})
        self.positive = np.zeros(len(self.thresholds) + 1, dtype=np.int64)
        self.negative = self.positive.copy()

    def update(self, probability, target):
        p = np.asarray(probability, dtype=np.float32)
        y = binary_array(target, 'target')
        if p.shape != y.shape or p.ndim != 2 or not p.size:
            raise ValueError('Probability and target must have matching nonempty HW shapes')
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Probabilities must be finite in [0,1]')
        # Match NumPy's float32 p > scalar threshold, including exact equality.
        indices = np.searchsorted(np.asarray(self.thresholds, dtype=np.float32), p, side='left')
        self.positive += np.bincount(indices[y], minlength=len(self.positive))
        self.negative += np.bincount(indices[~y], minlength=len(self.negative))

    def rows(self):
        positives, negatives = int(self.positive.sum()), int(self.negative.sum())
        if positives + negatives == 0:
            raise ValueError('No valid pixels accumulated')
        rows = []
        for index, threshold in enumerate(self.thresholds):
            meter = BinaryMetrics()
            meter.fn = int(self.positive[:index + 1].sum())
            meter.tn = int(self.negative[:index + 1].sum())
            meter.tp, meter.fp = positives - meter.fn, negatives - meter.tn
            rows.append(dict(threshold=threshold, **meter.compute()))
        return rows


def select_best(rows):
    return max(rows, key=lambda row: (row['f1'], -abs(row['threshold'] - .5), -row['threshold']))


def _csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _plot(path, rows, title):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(7, 4), tight_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for name in ('precision', 'recall', 'f1', 'iou'):
        axis.plot([r['threshold'] for r in rows], [r[name] for r in rows], label=name)
    axis.set(xlabel='Change probability threshold', ylabel='Class-1 score', ylim=(0, 1))
    axis.set_title(title)
    axis.grid(alpha=.25); axis.legend()
    figure.savefig(str(path), dpi=180)


def tune_thresholds(model, records, output_dir, *, total_val_pairs, checkpoint_sha256,
                    patch_size=256, device='cpu', mean=(.5, .5, .5), std=(.5, .5, .5),
                    thresholds=DEFAULT_THRESHOLDS, save_limit=8):
    """Infer each val pair once; re-infer only selected worst-FP pairs for figures.

    FP32 is intentional: calibration and its downstream artifact use the same
    precision. All original pixels are included; no pixel/image subsampling.
    """
    from .data import load_pair
    records = list(records)
    if not records or any(record.split != 'val' for record in records):
        raise ValueError('Threshold selection requires val records only; never train/test')
    if type(total_val_pairs) is not int or total_val_pairs < len(records):
        raise ValueError('total_val_pairs must include all selected original pairs')
    ids = [safe_pair_id(r.pair_id) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate validation pair IDs')
    if type(save_limit) is not int or save_limit < 0:
        raise ValueError('save_limit must be a nonnegative integer')
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64:
        raise ValueError('A checkpoint SHA256 is required')
    sweep = ThresholdSweep(thresholds)
    output = Path(output_dir)
    if (output / 'threshold.json').exists():
        raise FileExistsError('Threshold results already exist: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    per_pair = []
    for index, record in enumerate(records, 1):
        a, b, target = load_pair(record)
        p = predict_probabilities(model, a, b, patch_size, device, mean, std, amp=False)
        sweep.update(p, target)
        individual = ThresholdSweep(sweep.thresholds); individual.update(p, target)
        per_pair.extend(dict(pair_id=record.pair_id, **row) for row in individual.rows())
        print('Threshold validation {}/{} | pair={}'.format(index, len(records), record.pair_id), flush=True)
    rows = sweep.rows()
    selected = select_best(rows)
    baseline = next(row for row in rows if row['threshold'] == .5)
    full = len(records) == total_val_pairs
    prep = dict(patch_size=patch_size, mean=list(mean), std=list(std))
    report = dict(schema_version=1, threshold=selected['threshold'], decision_rule=DECISION_RULE,
                  checkpoint_sha256=checkpoint_sha256, preprocessing=prep,
                  selection_split='val', selection_scope='full_val' if full else 'selected_val_subset',
                  finalized=full, evaluated_pair_count=len(records), total_val_pairs=total_val_pairs,
                  pair_ids=ids, inference_precision='fp32', baseline=baseline,
                  selected_metrics=selected, f1_delta=selected['f1'] - baseline['f1'],
                  tie_break='max global F1, closest to 0.5, then smaller threshold')
    _csv(output / 'threshold_metrics.csv', rows)
    _csv(output / 'per_pair_metrics.csv', per_pair)
    _plot(output / 'threshold_curve.png', rows,
          'Validation: {}/{} original pairs ({})'.format(len(records), total_val_pairs,
                                                       'full split' if full else 'subset only'))
    ranking = sorted((r for r in per_pair if r['threshold'] == selected['threshold']),
                     key=lambda r: (-r['fp'], r['pair_id']))
    _csv(output / 'worst_fp.csv', ranking)
    by_id = {record.pair_id: record for record in records}
    for row in ranking[:save_limit]:
        record = by_id[row['pair_id']]
        a, b, target = load_pair(record)
        p = predict_probabilities(model, a, b, patch_size, device, mean, std, amp=False)
        for folder, threshold in (('baseline', .5), ('selected', selected['threshold'])):
            save_prediction(output / folder, record.pair_id, a, b,
                            (p > threshold).astype(np.uint8), target)
    write_json(output / 'threshold.json', report)
    return report


def load_threshold_artifact(path, checkpoint_sha256, preprocessing):
    with Path(path).open(encoding='utf-8') as stream:
        report = json.load(stream)
    if (report.get('schema_version') != 1 or report.get('selection_split') != 'val'
            or report.get('selection_scope') != 'full_val' or report.get('finalized') is not True
            or report.get('decision_rule') != DECISION_RULE or report.get('inference_precision') != 'fp32'):
        raise ValueError('Threshold artifact must be finalized on full val; subset results are provisional')
    if report.get('checkpoint_sha256') != checkpoint_sha256:
        raise ValueError('Threshold artifact belongs to another checkpoint; recalibrate this checkpoint')
    ids, count = report.get('pair_ids'), report.get('evaluated_pair_count')
    if (not isinstance(ids, list) or not all(isinstance(x, str) for x in ids)
            or type(count) is not int or count <= 0
            or count != report.get('total_val_pairs') or count != len(ids) or len(set(ids)) != count):
        raise ValueError('Threshold artifact has inconsistent full-val pair counts')
    prep = {key: preprocessing[key] for key in ('patch_size', 'mean', 'std')}
    if report.get('preprocessing') != prep:
        raise ValueError('Threshold artifact preprocessing does not match checkpoint')
    return validate_threshold(report['threshold'])


def decision_settings(config, preprocessing, checkpoint_report):
    """Shared CLI/demo decision, preserving calibrated FP32 execution."""
    evaluation = config['eval']
    artifact = evaluation.get('threshold_file')
    if artifact:
        return load_threshold_artifact(resolve_path(artifact), checkpoint_report['sha256'], preprocessing), False
    return validate_threshold(evaluation.get('threshold', .5)), bool(config['train']['amp'])
