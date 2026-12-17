"""Draw thesis Figures 5.1/5.2 for ChangeFormerV6 and FCN on LEVIR-CD.

Uses Matplotlib and recorded epoch losses only; does not import Torch.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

if __package__:
    from .plot_history import read_history, resolve_path
else:
    from plot_history import read_history, resolve_path


def load_run(history_path, expected_model, label):
    history_path = resolve_path(history_path)
    snapshot = history_path.read_bytes()
    rows, scope = read_history(history_path)
    if snapshot != history_path.read_bytes():
        raise ValueError('History changed while reading; rerun after the epoch finishes.')
    config = json.loads(history_path.with_name('config.json').read_text(encoding='utf-8-sig'))
    loss = config.get('loss', {})
    if config['model']['name'] != expected_model:
        raise ValueError('{} does not contain the expected model {}'.format(history_path, expected_model))
    if loss.get('name', 'ce') != 'ce' or loss.get('class_weights') is not None:
        raise ValueError('Figure 5.1 expects unweighted cross-entropy for both runs.')
    if scope['data_kind'] != 'LEVIR-CD' or scope['validation_scope'] != 'full_val':
        raise ValueError('Figure 5.1 expects full LEVIR-CD validation, not a smoke subset.')
    manifest = json.loads(history_path.with_name('data_manifest.json').read_text(encoding='utf-8-sig'))
    return {
        'label': label,
        'history': str(history_path),
        'history_sha256': hashlib.sha256(snapshot).hexdigest(),
        'dataset_manifest_sha256': manifest['sha256'],
        'scope': scope,
        'rows': rows,
        'patch_size': config['data']['patch_size'],
        'mean': config['data']['mean'],
        'std': config['data']['std'],
        'configured_epochs': config['train']['epochs'],
        'batch_size': config['train']['batch_size'],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--changeformer-history',
                        default='results/changeformer_levir_seed2026_labels_fixed/history.jsonl')
    parser.add_argument('--fcn-history', default='results/fcn_resnet50_levir_seed2026/history.jsonl')
    parser.add_argument('--output-dir', default='figures/changeformer_fcn_levir_comparison')
    args = parser.parse_args(argv)
    runs = [load_run(args.changeformer_history, 'changeformer_v6', 'ChangeFormerV6'),
            load_run(args.fcn_history, 'fcn_resnet50_ef', 'FCN–ResNet-50 Early Fusion')]
    for field in ('dataset_manifest_sha256', 'patch_size', 'mean', 'std'):
        if runs[0][field] != runs[1][field]:
            raise ValueError('Cannot compare different data/preprocessing: ' + field)
    for field in ('evaluated_pair_count', 'evaluated_pair_ids'):
        if runs[0]['scope'][field] != runs[1]['scope'][field]:
            raise ValueError('Validation selections differ: ' + field)
    for run in runs:
        epochs = [row['epoch'] for row in run['rows']]
        if epochs != list(range(1, run['configured_epochs'] + 1)):
            raise ValueError('Figure 5.1 requires a complete, consecutive training history: ' + run['history'])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output = resolve_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / 'figure_5_1_loss_comparison'
    maximum = max(row[key] for run in runs for row in run['rows']
                  for key in ('train_loss', 'val_loss'))
    with plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 9,
                         'axes.titlesize': 10, 'axes.labelsize': 9,
                         'legend.fontsize': 8, 'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharex=True, sharey=True,
                                    constrained_layout=True)
        for letter, axis, run in zip(('a', 'b'), axes, runs):
            epochs = [row['epoch'] for row in run['rows']]
            axis.plot(epochs, [row['train_loss'] for row in run['rows']],
                      color='#1769aa', linewidth=1.25, label='Huấn luyện')
            axis.plot(epochs, [row['val_loss'] for row in run['rows']],
                      color='#d95f02', linewidth=1.25, linestyle='--', label='Xác thực')
            axis.set_title('({}) {}'.format(letter, run['label']), pad=9)
            axis.set_xlabel('Epoch')
            axis.set_xlim(1, max(row['epoch'] for item in runs for row in item['rows']))
            axis.set_ylim(0, maximum * 1.08 if maximum else 1)
            if run['configured_epochs'] == 100:
                axis.set_xticks([1, 20, 40, 60, 80, 100])
            else:
                axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
            axis.grid(alpha=.23, linewidth=.6)
            axis.spines['top'].set_visible(False)
            axis.spines['right'].set_visible(False)
            axis.legend(frameon=False, loc='upper right')
        axes[0].set_ylabel('Hàm mất mát cross-entropy')
        for suffix in ('.png', '.svg', '.pdf'):
            figure.savefig(stem.with_suffix(suffix), dpi=400, facecolor='white')
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(7.2, 3.5), constrained_layout=True)
        for run, color in zip(runs, ('#1769aa', '#d95f02')):
            best = max(run['rows'], key=lambda row: row['val_f1'])
            axis.plot([row['epoch'] for row in run['rows']],
                      [row['val_f1'] for row in run['rows']], color=color, linewidth=1.25,
                      label='{} (F1 cao nhất: {:.2%}, epoch {})'.format(
                          run['label'], best['val_f1'], best['epoch']))
            axis.scatter(best['epoch'], best['val_f1'], color=color, marker='*', s=100, zorder=5)
        axis.set(xlabel='Epoch', ylabel='F1 lớp thay đổi trên tập xác thực',
                 xlim=(1, max(row['epoch'] for run in runs for row in run['rows'])), ylim=(0, 1))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.grid(alpha=.23, linewidth=.6)
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.legend(frameon=False, loc='lower right', fontsize=8)
        f1_stem = output / 'figure_5_2_validation_f1'
        for suffix in ('.png', '.svg', '.pdf'):
            figure.savefig(f1_stem.with_suffix(suffix), dpi=400, facecolor='white')
        plt.close(figure)

    with stem.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['model', 'epoch', 'train_loss', 'val_loss', 'val_f1'])
        writer.writeheader()
        for run in runs:
            writer.writerows({'model': run['label'], 'epoch': row['epoch'],
                              'train_loss': row['train_loss'], 'val_loss': row['val_loss'],
                              'val_f1': row['val_f1']}
                             for row in run['rows'])
    metadata = {
        'caption': 'Hình 5.1. Diễn biến loss huấn luyện và xác thực của hai mô hình trên '
                   'LEVIR-CD: (a) ChangeFormerV6; (b) FCN–ResNet-50 Early Fusion.',
        'validation_f1_caption': 'Hình 5.2. Diễn biến F1 lớp thay đổi trên toàn bộ '
                                 '64 cặp ảnh xác thực LEVIR-CD; dấu sao chỉ checkpoint được chọn.',
        'smoothing': False,
        'interpolation_of_missing_epochs': False,
        'shared_y_axis': True,
        'image_dpi': 400,
        'note': 'Train loss is the recorded mean over random augmented crops; validation loss '
                'uses the full validation patch grid. Resume sessions do not reset epoch numbers. '
                'No missing batches are reconstructed.',
        'runs': runs,
        'files': {suffix: str(stem.with_suffix('.' + suffix))
                  for suffix in ('png', 'svg', 'pdf', 'csv', 'json')},
        'validation_f1_files': {suffix: str(f1_stem.with_suffix('.' + suffix))
                                for suffix in ('png', 'svg', 'pdf')},
    }
    stem.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                  allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'files': metadata['files'], 'validation_f1_files': metadata['validation_f1_files'],
                      'epochs': {run['label']: len(run['rows']) for run in runs}}, indent=2))
    return metadata


if __name__ == '__main__':
    main()
