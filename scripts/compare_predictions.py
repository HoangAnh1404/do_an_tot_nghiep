"""Make a five-column LEVIR-CD comparison from existing evaluate outputs.

No model is loaded and Torch is not imported. Pair IDs, split, model names,
binary masks and original image dimensions are checked before rendering.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
from src.urbanchange.config import resolve_path
from src.urbanchange.visualize import confusion_image, safe_pair_id


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_evaluation(directory, model_name):
    directory = resolve_path(directory)
    metrics = read_json(directory / 'metrics.json')
    config = read_json(directory / 'inference_config.json')
    if config['model']['name'] != model_name or config['model']['n_class'] != 2:
        raise ValueError('Wrong model in {}: expected {}'.format(directory, model_name))
    if metrics.get('data_kind') != 'LEVIR-CD' or config['data']['kind'] != 'LEVIR-CD':
        raise ValueError('This figure tool expects LEVIR-CD evaluation outputs.')
    if metrics.get('splits') not in (['val'], ['test']):
        raise ValueError('Use evaluation outputs from exactly one val or test split.')
    return {'directory': str(directory), 'metrics': metrics, 'config': config,
            'technical_preview': config['train'].get('max_updates') is not None}


def load_panel(path, role, sources):
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        if role in ('before', 'after'):
            array = np.array(image.convert('RGB'), dtype=np.uint8)
        else:
            array = np.array(image.convert('RGB') if image.mode == 'P' else image)
            if array.ndim == 3:
                rgb = array[..., :1] if array.shape[-1] == 2 else array[..., :3]
                if not np.all(rgb == rgb[..., :1]):
                    raise ValueError('Mask must be grayscale: ' + str(path))
                array = rgb[..., 0]
            if (array.ndim != 2 or not np.isfinite(array).all()
                    or np.any(array < 0) or np.any(array > 255)
                    or np.any(array != np.floor(array))):
                raise ValueError('Mask must contain grayscale integers in [0,255]: ' + str(path))
            if role == 'ground_truth':
                # Same single-mask policy as data.decode_mask(..., threshold=128).
                array = array > 0 if array.max() <= 1 else array >= 128
            else:
                if not np.isin(array, (0, 1, 255)).all():
                    raise ValueError('Prediction must contain only 0/1/255: ' + str(path))
                array = array > 0
            array = array.astype(np.uint8)
    sources.append({'role': role, 'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
    return array


def find_image(directory, pair_id):
    suffixes = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    matches = [p for p in directory.iterdir() if p.is_file()
               and p.stem.casefold() == pair_id.casefold() and p.suffix.casefold() in suffixes]
    if len(matches) != 1:
        raise ValueError('Expected exactly one image for {} in {}'.format(pair_id, directory))
    return matches[0]


def render(rows, names, output, stem, preview, errors=False, zoom=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    selected = [r for r in rows if not zoom or r['roi'] is not None]
    columns = 4 if errors else 5
    titles = (['Before', 'After', names[0], names[1]] if errors
              else ['Before', 'After', 'Ground truth', names[0], names[1]])
    with plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 8,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(len(selected), columns, squeeze=False,
                                 figsize=(7.6, 1.52 * len(selected) + .55),
                                 constrained_layout=True)
        for line, row in enumerate(selected):
            a, b, gt, first, second = row['panels']
            panels = ([a, b, np.array(confusion_image(first, gt)),
                       np.array(confusion_image(second, gt))] if errors else row['panels'])
            for col, (axis, panel) in enumerate(zip(axes[line], panels)):
                if zoom:
                    x, y, width, height = row['roi']
                    panel = panel[y:y + height, x:x + width]
                axis.imshow(panel, cmap='gray' if panel.ndim == 2 else None,
                            vmin=0 if panel.ndim == 2 else None,
                            vmax=1 if panel.ndim == 2 else None,
                            interpolation='bilinear' if col < 2 else 'nearest')
                if row['roi'] is not None and not zoom and not errors:
                    x, y, width, height = row['roi']
                    axis.add_patch(Rectangle((x - .5, y - .5), width, height,
                                             fill=False, edgecolor='red', linewidth=.8))
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_visible(False)
                if line == 0:
                    axis.set_title(titles[col], fontsize=8, pad=5)
                if col == 0:
                    axis.set_ylabel(row['pair_id'], fontsize=8)
        if preview:
            fig.suptitle('SMOKE CHECKPOINTS - TECHNICAL PREVIEW ONLY', fontsize=9, color='#a32020')
        if errors:
            fig.supxlabel('TP: green | FP: red | FN: blue | TN: black', fontsize=8)
        paths = {}
        for suffix in ('png', 'svg', 'pdf'):
            path = output / (stem + '.' + suffix)
            fig.savefig(path, dpi=350, facecolor='white')
            paths[suffix] = str(path)
        plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--changeformer-results', required=True, help='evaluate output directory')
    parser.add_argument('--fcn-results', required=True, help='evaluate output directory')
    parser.add_argument('--ids', nargs='+', required=True, help='image stems, e.g. test_1 test_10')
    parser.add_argument('--roi', nargs=5, action='append', default=[],
                        metavar=('ID', 'X', 'Y', 'WIDTH', 'HEIGHT'), help='optional original-pixel box')
    parser.add_argument('--error-maps', action='store_true', help='also export a TP/FP/FN comparison')
    parser.add_argument('--output-dir', default='figures/levir_qualitative')
    args = parser.parse_args(argv)
    runs = [load_evaluation(args.changeformer_results, 'changeformer_v6'),
            load_evaluation(args.fcn_results, 'fcn_resnet50_ef')]
    first, second = runs
    if first['metrics']['splits'] != second['metrics']['splits']:
        raise ValueError('Cannot compare different splits.')
    split = first['metrics']['splits'][0]
    data = first['config']['data']
    other_data = second['config']['data']
    if (resolve_path(data['root']) != resolve_path(other_data['root'])
            or data['folders'] != other_data['folders']):
        raise ValueError('Dataset roots/folder mappings must match.')
    pair_ids = [safe_pair_id(value) for value in args.ids]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError('Pair IDs must not repeat.')
    rois = {}
    for pair_id, *coords in args.roi:
        if pair_id not in pair_ids or pair_id in rois:
            raise ValueError('Specify at most one ROI per selected pair ID.')
        rois[pair_id] = tuple(int(value) for value in coords)
    root = resolve_path(data['root']) / split
    folders = data['folders'] or {'a': 'A', 'b': 'B', 'label': 'label'}
    rows = []
    for pair_id in pair_ids:
        for run in runs:
            if pair_id not in run['metrics']['evaluated_pair_ids']:
                raise ValueError('{} was not evaluated in {}'.format(pair_id, run['directory']))
        sources = []
        panels = [load_panel(find_image(root / folders[key], pair_id), role, sources)
                  for key, role in (('a', 'before'), ('b', 'after'), ('label', 'ground_truth'))]
        panels.extend(load_panel(Path(run['directory']) / 'predictions' / (pair_id + '.png'),
                                 name, sources) for run, name in zip(runs, ('changeformer', 'fcn')))
        height, width = panels[2].shape
        if any(panel.shape[:2] != (height, width) for panel in panels):
            raise ValueError('Original RGB/label/prediction sizes differ for ' + pair_id)
        roi = rois.get(pair_id)
        if roi is not None:
            x, y, w, h = roi
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                raise ValueError('ROI is outside the original image for ' + pair_id)
        rows.append({'pair_id': pair_id, 'panels': panels, 'roi': roi,
                     'original_shape': [height, width], 'sources': sources})
    output = resolve_path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a new --output-dir: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    preview = any(run['technical_preview'] for run in runs)
    names = ['ChangeFormerV6', 'FCN-ResNet50']
    files = {'comparison': render(rows, names, output, 'comparison', preview)}
    if rois:
        files['zoom'] = render(rows, names, output, 'comparison_zoom', preview, zoom=True)
    if args.error_maps:
        files['errors'] = render(rows, names, output, 'comparison_errors', preview, errors=True)
    metadata = {'split': split, 'data_root': str(resolve_path(data['root'])),
                'selection': 'Caller-selected IDs; qualitative illustration, not full-split metrics',
                'technical_preview': preview, 'torch_model_loaded': False,
                'roi_coordinate_order': 'x,y,width,height in original pixels',
                'mask_interpolation': 'nearest', 'files': files,
                'models': [{'model': run['config']['model']['name'],
                            'evaluation_directory': run['directory'],
                            'evaluation_scope': run['metrics'].get('evaluation_scope'),
                            'checkpoint_sha256': run['metrics'].get('checkpoint_sha256'),
                            'decision_threshold': run['metrics'].get('decision_threshold'),
                            'inference_precision': run['metrics'].get('inference_precision'),
                            'preprocessing': {key: run['config']['data'].get(key)
                                              for key in ('patch_size', 'mean', 'std')}}
                           for run in runs],
                'rows': [{key: value for key, value in row.items() if key != 'panels'} for row in rows]}
    (output / 'comparison.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                                           encoding='utf-8')
    print(json.dumps({'split': split, 'pair_ids': pair_ids, 'technical_preview': preview,
                      'files': files}, indent=2))
    return metadata


if __name__ == '__main__':
    main()
