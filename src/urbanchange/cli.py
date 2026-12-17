"""PowerShell-friendly command line entrypoint for the shared pipeline."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .config import load_config, resolve_path, write_json


def fresh_output(path):
    path = resolve_path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError('Output already contains files; choose another --output: ' + str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_inference_model(config, checkpoint, report_path=None):
    """Project checkpoint preprocessing is authoritative; upstream uses config."""
    from .models import build_model
    from .train import choose_device
    from .weights import load_weights
    cfg = copy.deepcopy(config)
    path = resolve_path(checkpoint)
    payload = torch.load(str(path), map_location='cpu')
    if isinstance(payload, dict) and 'config' in payload and 'model_state_dict' in payload:
        saved = payload['config']
        cfg['model'] = copy.deepcopy(saved['model'])
        for key in ('mean', 'std', 'patch_size'):
            cfg['data'][key] = copy.deepcopy(saved['data'][key])
    del payload
    torch.set_num_threads(cfg['cpu_threads'])
    model_cfg = dict(cfg['model'], repo=str(resolve_path(cfg['model']['repo'])))
    model = build_model(model_cfg)
    report = load_weights(model, path, report_path=report_path, allow_partial=False)
    device = choose_device(cfg['device'])
    model.to(device).eval()
    return model, cfg, device, report


def _parser():
    parser = argparse.ArgumentParser(description='Binary building change: ChangeFormerV6 / U-Net / FCN-ResNet50')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('audit', 'batch', 'train', 'evaluate', 'predict', 'demo', 'tune-threshold'):
        sub = commands.add_parser(name)
        sub.add_argument('--config', required=True, help='workspace-relative JSON file')
        if name in ('evaluate', 'predict', 'demo', 'tune-threshold'):
            sub.add_argument('--checkpoint', help='trusted local .pt checkpoint')
        if name in ('audit', 'evaluate', 'predict', 'tune-threshold'):
            sub.add_argument('--output')
        if name in ('evaluate', 'predict', 'demo'):
            group = sub.add_mutually_exclusive_group()
            group.add_argument('--threshold', type=float, help='change iff p(change) > this value')
            group.add_argument('--threshold-file', help='finalized full-val threshold.json for this checkpoint')
        if name in ('batch', 'evaluate'):
            sub.add_argument('--split', choices=['train', 'val', 'test'], default=None)
        if name == 'audit':
            sub.add_argument('--mode', choices=['quick', 'full'], default='quick')
            sub.add_argument('--samples-per-split', type=int, default=3)
        elif name == 'train':
            sub.add_argument('--resume')
            sub.add_argument('--run-dir')
            sub.add_argument('--max-updates', type=int, help='total successful optimizer updates, including resumed steps')
        elif name == 'evaluate':
            sub.add_argument('--limit', type=int)
        elif name == 'tune-threshold':
            sub.add_argument('--limit', type=int, help='quick val subset; artifact remains provisional')
            sub.add_argument('--thresholds', type=float, nargs='+', help='probability thresholds; 0.5 is always included')
        elif name == 'predict':
            sub.add_argument('--before', required=True)
            sub.add_argument('--after', required=True)
        elif name == 'demo':
            sub.add_argument('--port', type=int, default=8501)
    sub = commands.add_parser('environment')
    sub.add_argument('--output', default='results/environment.json')
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == 'environment':
        from .environment import capture_environment
        result = capture_environment(resolve_path(args.output))
        print(json.dumps({key: result[key] for key in ('python_executable', 'torch', 'torch_cuda_runtime',
                                                     'cuda_available', 'gpu', 'changeformer_commit')}, indent=2))
        return
    cfg = load_config(args.config)
    if args.command in ('evaluate', 'predict', 'demo'):
        from .config import validate_config
        if args.threshold is not None:
            cfg['eval'].update(threshold=args.threshold, threshold_file=None)
        elif args.threshold_file:
            cfg['eval']['threshold_file'] = args.threshold_file
        validate_config(cfg)
    d = cfg['data']
    if args.command == 'audit':
        from .audit import audit_data
        output = fresh_output(args.output or 'results/data_audit_cli')
        result = audit_data(resolve_path(d['root']), output, args.mode, args.samples_per_split,
                            d['folders'], expected_counts=d['expected_counts'])
        print(json.dumps({k: result[k] for k in ('counts', 'scope', 'sampled_pairs')}, indent=2))
    elif args.command == 'batch':
        from .data import ChangeDataset, discover_pairs
        from .train import seed_everything
        from torch.utils.data import DataLoader
        seed_everything(cfg['seed'])
        split = args.split or 'train'
        pairs = discover_pairs(resolve_path(d['root']), folders=d['folders'])
        dataset = ChangeDataset(pairs[split], d['patch_size'], training=split == 'train', mean=d['mean'], std=d['std'])
        batch = next(iter(DataLoader(dataset, batch_size=cfg['train']['batch_size'], num_workers=0)))
        print(json.dumps({'split': split, 'pair_ids': batch['pair_id'], 'crop': batch['crop'].tolist(),
                          'A': list(batch['A'].shape), 'B': list(batch['B'].shape),
                          'M': list(batch['M'].shape), 'M_dtype': str(batch['M'].dtype),
                          'M_values': batch['M'].unique().tolist(), 'valid_pixels': int(batch['valid'].sum())}, indent=2))
    elif args.command == 'train':
        from .train import run_training
        from .config import validate_config
        if args.run_dir:
            cfg['train']['run_dir'] = args.run_dir
        if args.max_updates is not None:
            cfg['train']['max_updates'] = args.max_updates
        validate_config(cfg)
        print(json.dumps(run_training(cfg, args.resume), indent=2))
    elif args.command == 'tune-threshold':
        from .data import discover_pairs
        from .thresholds import tune_thresholds, DEFAULT_THRESHOLDS
        checkpoint = args.checkpoint or cfg['eval']['checkpoint']
        if not checkpoint:
            raise ValueError('Set --checkpoint for validation threshold selection')
        if args.limit is not None and args.limit < 1:
            raise ValueError('--limit must be positive')
        pairs = discover_pairs(resolve_path(d['root']), folders=d['folders'])['val']
        output = fresh_output(args.output or 'results/threshold_validation')
        model, actual, device, report = load_inference_model(cfg, checkpoint, output / 'weight_load.json')
        prep = actual['data']
        result = tune_thresholds(model, pairs[:args.limit], output,
                    total_val_pairs=len(pairs), checkpoint_sha256=report['sha256'],
                    patch_size=prep['patch_size'], device=device, mean=prep['mean'], std=prep['std'],
                    thresholds=args.thresholds if args.thresholds is not None else DEFAULT_THRESHOLDS,
                    save_limit=cfg['eval']['save_limit'])
        result.update(data_kind=d['kind'], checkpoint=str(resolve_path(checkpoint)))
        write_json(output / 'threshold.json', result)
        write_json(output / 'inference_config.json', actual)
        print(json.dumps(result, indent=2))
    elif args.command == 'evaluate':
        from .data import discover_pairs
        from .inference import evaluate_records
        split = args.split or cfg['eval']['split']
        if split not in ('val', 'test'):
            raise ValueError('Use val for configuration selection; test is evaluated separately')
        checkpoint = args.checkpoint or cfg['eval']['checkpoint']
        if not checkpoint:
            raise ValueError('Set eval.checkpoint or --checkpoint')
        limit = args.limit if args.limit is not None else cfg['eval']['limit']
        if limit is not None and limit < 1:
            raise ValueError('--limit must be positive')
        pairs = discover_pairs(resolve_path(d['root']), folders=d['folders'])[split]
        selected = pairs[:limit]
        output = fresh_output(args.output or cfg['eval']['output_dir'])
        model, actual, device, report = load_inference_model(cfg, checkpoint, output / 'weight_load.json')
        prep = actual['data']
        from .thresholds import decision_settings
        threshold, amp = decision_settings(cfg, prep, report)
        result = evaluate_records(model, selected, output, prep['patch_size'], device,
                                  prep['mean'], prep['std'], amp, cfg['eval']['save_limit'],
                                  'full_split' if len(selected) == len(pairs) else 'selected_subset', threshold)
        result['inference_precision'] = 'amp_with_fp32_retry' if amp and device.type == 'cuda' else 'fp32'
        result.update(data_kind=d['kind'], checkpoint_sha256=report['sha256'])
        write_json(output / 'metrics.json', result)
        write_json(output / 'inference_config.json', actual)
        print(json.dumps(result, indent=2))
    elif args.command == 'predict':
        from .inference import predict_pair
        from .visualize import save_prediction
        checkpoint = args.checkpoint or cfg['eval']['checkpoint']
        if not checkpoint:
            raise ValueError('Set eval.checkpoint or --checkpoint')
        output = fresh_output(args.output or 'results/prediction')
        model, actual, device, report = load_inference_model(cfg, checkpoint, output / 'weight_load.json')
        with Image.open(str(resolve_path(args.before))) as image:
            before = np.array(image.convert('RGB'))
        with Image.open(str(resolve_path(args.after))) as image:
            after = np.array(image.convert('RGB'))
        prep = actual['data']
        from .thresholds import decision_settings
        threshold, amp = decision_settings(cfg, prep, report)
        prediction = predict_pair(model, before, after, prep['patch_size'], device,
                                  prep['mean'], prep['std'], amp, threshold)
        paths = save_prediction(output, 'pair', before, after, prediction)
        result = {'before': str(resolve_path(args.before)), 'after': str(resolve_path(args.after)),
                  'predicted_change_pixel_ratio': float(prediction.mean()),
                  'predicted_change_pixels': int(prediction.sum()), 'pixels': int(prediction.size),
                  'checkpoint_sha256': report['sha256'], 'decision_threshold': threshold,
                  'decision_rule': 'p_change > threshold',
                  'inference_precision': 'amp_with_fp32_retry' if amp and device.type == 'cuda' else 'fp32',
                  'meaning': 'Predicted building-change pixels; not physical area'}
        write_json(output / 'prediction.json', result)
        write_json(output / 'inference_config.json', actual)
        print(json.dumps(result, indent=2))
    elif args.command == 'demo':
        from .demo import serve
        serve(cfg, args.checkpoint or cfg['eval']['checkpoint'], args.port)


if __name__ == '__main__':
    main()
