"""Export recorded losses, metrics and descriptive correlations without Torch."""
import argparse
import csv
import json
import math
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (WORKSPACE / path).resolve()


CORRELATION_COLUMNS = ['train_loss', 'val_loss', 'val_precision', 'val_recall', 'val_f1', 'val_iou']


def read_history(history_path):
    """Read one snapshot; latest completed record wins for repeated epochs."""
    history_path = Path(history_path)
    content = history_path.read_text(encoding='utf-8-sig')
    lines = content.splitlines()
    completed = {}
    skipped_partial, duplicates = 0, 0
    unfinished = False
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) and not content.endswith('\n'):
                unfinished = True
                break
            raise ValueError('Invalid JSON at {}:{}'.format(history_path, index))
        if record['next_batch'] != 0:
            skipped_partial += 1
            continue
        row = {'epoch': record['epoch_next'], 'global_step': record['global_step'],
               'train_loss': record['train']['loss'], 'val_loss': record['val']['loss'],
               'val_f1': record['val']['f1'], 'train_batches': record['train']['batches'],
               'val_precision': record['val']['precision'], 'val_recall': record['val']['recall'],
               'val_iou': record['val']['iou'], 'learning_rate': record.get('learning_rate')}
        if not all(value is None or math.isfinite(float(value)) for value in row.values()):
            raise ValueError('Nonfinite history value at line {}'.format(index))
        if any(not 0 <= row[key] <= 1 for key in ('val_precision', 'val_recall', 'val_f1', 'val_iou')):
            raise ValueError('Validation metrics must be ratios in [0,1]')
        if row['epoch'] in completed:
            duplicates += 1
        completed[row['epoch']] = (row, record['val'].get('scope', 'unknown'),
                                   record['val'].get('evaluated_pair_count'), record.get('data_kind', 'unknown'),
                                   tuple(sorted(record['val']['evaluated_pair_ids']))
                                   if 'evaluated_pair_ids' in record['val'] else None)
    rows = [completed[key][0] for key in sorted(completed)]
    if not rows:
        raise ValueError('No completed epochs found; wait until validation finishes.')
    scopes = {(item[1], item[2], item[3], item[4]) for item in completed.values()}
    if len(scopes) != 1:
        raise ValueError('Cannot combine different validation scope/pair counts/IDs/datasets in one curve')
    scope, pair_count, kind, pair_ids = next(iter(scopes))
    metadata = {'skipped_partial_records': skipped_partial, 'duplicate_epoch_records': duplicates,
                'duplicate_policy': 'last completed record per epoch',
                'ignored_unfinished_tail': unfinished, 'validation_scope': scope,
                'evaluated_pair_count': pair_count, 'data_kind': kind,
                'evaluated_pair_ids': None if pair_ids is None else list(pair_ids)}
    return rows, metadata


def correlations(rows, names=CORRELATION_COLUMNS):
    """Pearson r; undefined correlations are None, never invented zero values."""
    columns = [[float(row[name]) for row in rows] for name in names]
    centered = []
    for values in columns:
        # Subtract an anchor first so a constant decimal column (e.g.0.1)
        # cannot gain a fake variance through rounding of its mean.
        offsets = [value - values[0] for value in values] if values else []
        mean = math.fsum(offsets) / len(offsets) if offsets else 0.
        centered.append([value - mean for value in offsets])
    matrix = []
    for x in centered:
        line = []
        for y in centered:
            denominator = math.sqrt(math.fsum(v*v for v in x)) * math.sqrt(math.fsum(v*v for v in y))
            line.append(max(-1., min(1., math.fsum(a*b for a, b in zip(x, y)) / denominator))
                        if len(rows) >= 2 and denominator > 0 else None)
        matrix.append(line)
    return matrix


def _extended_plots(output, rows, title):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    best = max(rows, key=lambda r: r['val_f1'])
    epochs = [row['epoch'] for row in rows]
    files = {}

    def save(figure, name):
        for suffix in ('png', 'svg'):
            path = output / (name + '.' + suffix)
            figure.savefig(path, dpi=300)
            files[name + '_' + suffix] = str(path)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for name, label, color in (('val_precision', 'Precision', '#1769aa'),
                                ('val_recall', 'Recall', '#d95f02'),
                                ('val_f1', 'F1', '#238b45'), ('val_iou', 'IoU', '#8064a2')):
        axis.plot(epochs, [row[name] for row in rows], label=label, color=color, linewidth=1.6)
    axis.scatter([best['epoch']], [best['val_f1']], marker='*', s=140, color='#238b45', zorder=5,
                 label='Best F1 {:.2%}, epoch {}'.format(best['val_f1'], best['epoch']))
    axis.set(xlabel='Completed epoch', ylabel='Validation class-1 score', ylim=(0, 1),
             title='Validation metrics\n' + title)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=.22); axis.legend(frameon=False)
    save(figure, 'metrics_curve')

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, xname, yname, xlabel, ylabel in (
            (axes[0], 'val_loss', 'val_f1', 'Validation loss', 'Validation F1'),
            (axes[1], 'val_precision', 'val_recall', 'Validation precision', 'Validation recall')):
        points = axis.scatter([r[xname] for r in rows], [r[yname] for r in rows],
                              c=epochs, cmap='viridis', s=32, alpha=.85)
        axis.scatter([best[xname]], [best[yname]], marker='*', s=160,
                     color='red', edgecolors='black', label='Best F1', zorder=5)
        axis.set(xlabel=xlabel, ylabel=ylabel, ylim=(0, 1))
        if xname == 'val_precision': axis.set_xlim(0, 1)
        axis.grid(alpha=.22); axis.legend(frameon=False)
    figure.colorbar(points, ax=list(axes), label='Completed epoch')
    figure.suptitle('Relationships across epochs (not a threshold PR curve)\n' + title, fontsize=11)
    save(figure, 'correlation_scatter')

    matrix = correlations(rows)
    values = np.array([[np.nan if x is None else x for x in row] for row in matrix])
    labels = ['Train loss', 'Val loss', 'Precision', 'Recall', 'F1', 'IoU']
    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
    cmap = plt.get_cmap('coolwarm').copy(); cmap.set_bad('#dddddd')
    heatmap = axis.imshow(np.ma.masked_invalid(values), vmin=-1, vmax=1, cmap=cmap)
    axis.set_xticks(range(len(labels))); axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=35, ha='right'); axis.set_yticklabels(labels)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            axis.text(j, i, 'N/A' if value is None else '{:.2f}'.format(value), ha='center', va='center',
                      color='white' if value is not None and abs(value) > .65 else 'black')
    axis.set_title('Pearson correlations across epochs\n' + title, fontsize=11)
    axis.set_xlabel('Descriptive, not causal; F1 and IoU are mathematically linked.\n'
                    'N/A: fewer than 2 samples or constant values.', labelpad=12)
    figure.colorbar(heatmap, ax=axis, label='Pearson r')
    save(figure, 'correlation_matrix')
    with (output / 'correlation_matrix.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(['metric'] + CORRELATION_COLUMNS)
        for name, row in zip(CORRELATION_COLUMNS, matrix):
            writer.writerow([name] + ['' if value is None else value for value in row])
    return files, matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', default='results/unet_s2looking_1/history.jsonl')
    parser.add_argument('--output-dir', help='default: figures/<experiment directory name>')
    args = parser.parse_args(argv)
    history_path = resolve_path(args.history)
    rows, history_metadata = read_history(history_path)

    output = resolve_path(args.output_dir) if args.output_dir else WORKSPACE / 'figures' / history_path.parent.name
    output.mkdir(parents=True, exist_ok=True)
    config_path = history_path.parent / 'config.json'
    loss_config = json.loads(config_path.read_text(encoding='utf-8-sig')).get('loss', {}) if config_path.exists() else {}
    loss_name = loss_config.get('name', 'ce')
    if loss_name == 'ce_dice':
        loss_label = 'CE + foreground soft Dice objective'
    elif loss_config.get('class_weights') is not None:
        loss_label = 'Weighted cross-entropy loss'
    else:
        loss_label = 'Cross-entropy loss'
    csv_path = output / 'loss_history.csv'
    for path in (csv_path, output / 'metrics_history.csv'):
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    epochs = [row['epoch'] for row in rows]
    axis.plot(epochs, [row['train_loss'] for row in rows], color='#1769aa',
              marker='o', markersize=4, linewidth=1.8, label='Train loss (recorded mean)')
    axis.plot(epochs, [row['val_loss'] for row in rows], color='#d95f02',
              marker='s', markersize=4, linewidth=1.8, label='Validation loss')
    scope_title = '{} | {} | {} pairs | {} completed epochs'.format(
        history_path.parent.name, history_metadata['validation_scope'],
        history_metadata['evaluated_pair_count'], len(rows))
    axis.set(xlabel='Completed epoch', ylabel=loss_label,
             title='Training and validation loss\n' + scope_title)
    axis.title.set_fontsize(10)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_ylim(bottom=0)
    axis.grid(True, alpha=.22)
    axis.legend(frameon=False)
    png_path = output / 'loss_curve.png'
    svg_path = output / 'loss_curve.svg'
    figure.savefig(png_path, dpi=300)
    figure.savefig(svg_path)
    plt.close(figure)
    files, matrix = _extended_plots(output, rows, scope_title)
    best = max(rows, key=lambda r: r['val_f1'])
    metadata = {'history': str(history_path), 'completed_epoch_records': len(rows),
                'last_epoch': rows[-1]['epoch'], **history_metadata,
                'smoothing': False, 'latest': rows[-1],
                'loss_config': loss_config, 'loss_label': loss_label,
                'best_epoch': best['epoch'], 'best_val_f1': best['val_f1'],
                'correlation_method': 'Pearson, descriptive across dependent epochs; not causal inference',
                'correlation_columns': CORRELATION_COLUMNS, 'correlation_matrix': matrix,
                'charts': files,
                'note': 'Losses are recorded means; no missing batches reconstructed. F1/IoU are mathematically linked.'}
    (output / 'loss_curve.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(metadata, png=str(png_path), svg=str(svg_path), csv=str(csv_path)), indent=2))


if __name__ == '__main__':
    main()
