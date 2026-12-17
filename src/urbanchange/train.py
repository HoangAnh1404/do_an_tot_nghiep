"""Final-output CE training; executable directly or through the project CLI."""
import copy
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from collections import Counter

# VS Code's Run Python File executes a filesystem path without package context.
# Resolve that context from this file, including when the terminal cwd differs.
if __package__ in (None, ''):
    workspace = str(Path(__file__).resolve().parents[2])
    if workspace not in sys.path:
        sys.path.insert(0, workspace)
    __package__ = 'src.urbanchange'

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .config import normalize_config, resolve_path, write_json


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def choose_device(value):
    if value == 'auto':
        value = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(value)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; set device=cpu explicitly')
    return device


def _batch_loss(model, batch, device, amp, criterion=None):
    a, b, target, valid = (batch[key].to(device) for key in ('A', 'B', 'M', 'valid'))
    if not valid.any():
        raise ValueError('Training patch contains no valid pixels')
    with torch.cuda.amp.autocast(enabled=amp):
        logits = model(a, b)
        if criterion is not None:
            return criterion(logits, target, valid)
        # Select valid pixels before CE so padded labels never affect the loss.
        return nn.functional.cross_entropy(logits.permute(0, 2, 3, 1)[valid], target[valid])


def train_epoch(model, loader, optimizer, scaler, device, accumulation_steps=1,
                amp=False, max_updates=None, criterion=None):
    if accumulation_steps < 1:
        raise ValueError('accumulation_steps must be positive')
    model.train()
    device = torch.device(device)
    enabled = bool(amp and device.type == 'cuda')
    iterator = iter(loader)
    updates, consumed, loss_sum = 0, 0, 0.0
    sampled_patches, positive_patches, fraction_sum = 0, 0, 0.0
    crop_strategies = Counter()
    while max_updates is None or updates < max_updates:
        window = list(itertools.islice(iterator, accumulation_steps))
        if not window:
            break
        optimizer.zero_grad(set_to_none=True)
        for batch in window:
            loss = _batch_loss(model, batch, device, enabled, criterion)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            scaler.scale(loss / len(window)).backward()
            loss_sum += float(loss.detach())
            consumed += 1
            if 'change_fraction' in batch:
                fractions = torch.as_tensor(batch['change_fraction']).reshape(-1).tolist()
                sampled_patches += len(fractions)
                positive_patches += sum(fraction > 0 for fraction in fractions)
                fraction_sum += sum(fractions)
                strategies = batch['crop_strategy']
                crop_strategies.update([strategies] if isinstance(strategies, str) else strategies)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # Overflow consumes a batch but does not count as an optimizer update.
        if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
            updates += 1
        print('update={} batches={} loss={:.6f} scale={}'.format(
            updates, consumed, loss_sum / consumed, scaler.get_scale()), flush=True)
    optimizer.zero_grad(set_to_none=True)
    stats = {'updates': updates, 'batches': consumed,
             'loss': loss_sum / consumed if consumed else 0.0,
             'loss_name': criterion.name if criterion is not None else 'ce'}
    if sampled_patches:
        stats['crop_sampling'] = {'patches': sampled_patches, 'positive_patches': positive_patches,
                                 'mean_change_fraction': fraction_sum / sampled_patches,
                                 'strategies': dict(crop_strategies)}
    return stats


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, next_batch,
                    global_step, best_f1, config, **metadata):
    payload = {
        'format_version': 1, 'model_state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(), 'epoch': epoch, 'next_batch': next_batch,
        'global_step': global_step, 'best_f1': best_f1, 'config': config,
        'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        **metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, str(temporary))
    os.replace(str(temporary), str(path))


def restore_checkpoint(path, model, optimizer, scheduler, scaler):
    state = torch.load(str(path), map_location='cpu')
    required = {'model_state_dict', 'optimizer', 'scheduler', 'scaler', 'epoch',
                'next_batch', 'global_step', 'best_f1', 'config', 'rng'}
    missing = required - state.keys()
    if missing:
        raise ValueError('Not a complete project resume checkpoint: {}'.format(sorted(missing)))
    model.load_state_dict(state['model_state_dict'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    random.setstate(state['rng']['python'])
    np.random.set_state(state['rng']['numpy'])
    torch.set_rng_state(state['rng']['torch'])
    if torch.cuda.is_available() and state['rng']['cuda']:
        torch.cuda.set_rng_state_all(state['rng']['cuda'])
    # Avoid retaining another full model/optimizer copy in host RAM.
    return {key: value for key, value in state.items()
            if key not in ('model_state_dict', 'optimizer', 'scheduler', 'scaler', 'rng')}


def _resume_signature(config):
    value = normalize_config(config)
    value.pop('eval', None)
    value['data'].pop('expected_counts', None)  # Audit reference, not a training control.
    value['train'].pop('max_updates', None)
    value['train'].pop('run_dir', None)
    value['train'].pop('min_free_disk_gb', None)
    return value


def _manifest(records):
    entries = []
    for split, pairs in records.items():
        for pair in pairs:
            paths = [p for p in (pair.a, pair.b, pair.new, pair.dem) if p is not None]
            entries.append({'split': split, 'id': pair.pair_id, 'files': [
                {'path': str(p), 'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                for p in paths]})
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode('utf-8')).hexdigest()
    return entries, digest


@torch.no_grad()
def validate(model, loader, device, amp=False, criterion=None):
    from .metrics import BinaryMetrics
    from .losses import build_loss, ValidationLossMeter
    model.eval()
    metrics = BinaryMetrics()
    criterion = criterion if criterion is not None else build_loss().to(device)
    loss_meter = ValidationLossMeter(criterion)
    amp_enabled = bool(amp and device.type == 'cuda')
    fp32_retries = []
    started = time.monotonic()
    total_batches = len(loader)
    print('Validation start: {} batches'.format(total_batches), flush=True)
    for batch_index, batch in enumerate(loader, start=1):
        a, b, target, valid = (batch[k].to(device) for k in ('A', 'B', 'M', 'valid'))
        crop = batch.get('crop')
        if torch.is_tensor(crop):
            crop = crop.tolist()
        # Retry the same pixels once in FP32 if AMP overflows. The meter checks
        # statistics before updating totals, so failed attempts count no pixels.
        for use_amp in ((True, False) if amp_enabled else (False,)):
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(a, b) if use_amp else model(a.float(), b.float())
            try:
                loss_meter.update(logits, target, valid)
            except FloatingPointError as error:
                context = 'Validation batch {}/{} pair_id={} crop={} (y,x,h,w), AMP={}'.format(
                    batch_index, total_batches, batch.get('pair_id', 'unknown'), crop, use_amp)
                if use_amp:
                    print('{}: {}; retrying in FP32'.format(context, error), flush=True)
                    fp32_retries.append({'batch': batch_index,
                                         'pair_id': batch.get('pair_id', 'unknown'), 'crop': crop})
                    del logits
                    continue
                suffix = '; FP32 retry failed' if amp_enabled else ''
                raise FloatingPointError('{}{}: {}'.format(context, suffix, error)) from error
            break
        metrics.update(logits.argmax(1)[valid], target[valid])
        if batch_index == 1 or batch_index % 100 == 0 or batch_index == total_batches:
            elapsed = time.monotonic() - started
            eta = elapsed / batch_index * (total_batches - batch_index)
            print('Validation {}/{} | elapsed={:.1f}s | ETA={:.1f}s'.format(
                batch_index, total_batches, elapsed, eta), flush=True)
    result = metrics.compute()
    result.update(loss_meter.compute())
    result.update(inference_precision='amp_with_fp32_retry' if amp_enabled else 'fp32',
                  fp32_retry_batches=len(fp32_retries), fp32_retry_samples=fp32_retries)
    print('Validation done | loss={:.6f} precision={:.4f} recall={:.4f} '
          'F1={:.4f} IoU={:.4f}'.format(result['loss'], result['precision'],
          result['recall'], result['f1'], result['iou']), flush=True)
    return result


def run_training(config, resume=None):
    from .data import discover_pairs, ChangeDataset
    from .environment import capture_environment
    from .models import build_model
    from .weights import load_weights
    from .losses import build_loss

    cfg = normalize_config(config)
    dcfg, tcfg = cfg['data'], cfg['train']
    device = choose_device(cfg['device'])
    torch.set_num_threads(cfg['cpu_threads'])
    # Exact crop-RNG continuation is guaranteed with workers=0 only.
    if dcfg['num_workers'] != 0:
        raise ValueError('This reproducible trainer requires num_workers=0')
    run_dir = resolve_path(tcfg['run_dir'])
    minimum = tcfg['min_free_disk_gb'] * (1024 ** 3)
    if minimum:
        disk_path = run_dir
        while not disk_path.exists():
            disk_path = disk_path.parent
        free = shutil.disk_usage(disk_path).free
        if free < minimum:
            raise OSError('Insufficient free disk for checkpoints: {:.2f} GiB available, '
                          '{:.2f} GiB required at {}. Free space or choose another run_dir.'.format(
                              free / 1024**3, tcfg['min_free_disk_gb'], disk_path))
    if resume:
        resume = resolve_path(resume)
        prior = torch.load(str(resume), map_location='cpu')
        if 'config' not in prior or _resume_signature(prior['config']) != _resume_signature(cfg):
            raise ValueError('Resume config differs in model/data/optimizer/schedule/seed/device')
        if resume.parent != run_dir:
            raise ValueError('Resume must use the checkpoint experiment run_dir')
        prior_fingerprint = prior.get('dataset_fingerprint')
        del prior
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError('Experiment exists; choose a new train.run_dir or use --resume: ' + str(run_dir))
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg['seed'])
    pairs = discover_pairs(resolve_path(dcfg['root']), folders=dcfg['folders'])
    selected = {split: pairs[split][:dcfg[split + '_limit']] for split in ('train', 'val')}
    if not selected['train'] or not selected['val']:
        raise ValueError('Training and validation need at least one original pair')
    manifest, fingerprint = _manifest(selected)
    if resume and prior_fingerprint != fingerprint:
        raise ValueError('Dataset files/selection changed since checkpoint')
    if not resume:
        write_json(run_dir / 'config.json', cfg)
        write_json(run_dir / 'data_manifest.json', {'sha256': fingerprint, 'pairs': manifest})
        capture_environment(run_dir / 'environment.json', cfg['model']['repo'])
    else:
        write_json(run_dir / ('resume_{}.json'.format(time.time_ns())), {'config': cfg, 'checkpoint': str(resume)})
    model_cfg = dict(cfg['model'], repo=str(resolve_path(cfg['model']['repo'])))
    model = build_model(model_cfg)
    initialization = {'kind': 'random', 'seed': cfg['seed'], 'pretrained_source': None}
    if tcfg['pretrained'] and not resume:
        report = load_weights(model, resolve_path(tcfg['pretrained']), run_dir / 'pretrained_load.json',
                              allow_partial=tcfg['allow_partial_pretrained'])
        initialization = {'kind': 'pretrained', 'report': report,
                          'pretrained_source': tcfg['pretrained_source'] or 'User-supplied local file; source unverified'}
    model.to(device)
    criterion = build_loss(cfg['loss']).to(device)
    print('Training objective: {}'.format(json.dumps(cfg['loss'])), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg['lr'], weight_decay=tcfg['weight_decay'])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg['epochs'])
                 if tcfg['scheduler'] == 'cosine' else torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0))
    scaler = torch.cuda.amp.GradScaler(enabled=tcfg['amp'] and device.type == 'cuda')
    epoch, next_batch, global_step, best_f1 = 0, 0, 0, -1.0
    updates_in_epoch = 0
    if resume:
        state = restore_checkpoint(resume, model, optimizer, scheduler, scaler)
        epoch, next_batch, global_step, best_f1 = (state[k] for k in ('epoch', 'next_batch', 'global_step', 'best_f1'))
        initialization = state.get('initialization', initialization)
        updates_in_epoch = state.get('updates_in_epoch', 0)
    write_json(run_dir / 'initialization.json', initialization)
    train_set = ChangeDataset(selected['train'], dcfg['patch_size'], training=True,
                              mean=dcfg['mean'], std=dcfg['std'],
                              positive_crop_probability=dcfg['positive_crop_probability'],
                              min_change_fraction=dcfg['min_change_fraction'],
                              positive_crop_attempts=dcfg['positive_crop_attempts'])
    val_set = ChangeDataset(selected['val'], dcfg['patch_size'], training=False,
                            mean=dcfg['mean'], std=dcfg['std'])
    val_loader = DataLoader(val_set, batch_size=tcfg['batch_size'], num_workers=0,
                            generator=torch.Generator().manual_seed(cfg['seed']), shuffle=False)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    history = run_dir / 'history.jsonl'
    started = time.monotonic()
    while epoch < tcfg['epochs']:
        remaining = None if tcfg['max_updates'] is None else tcfg['max_updates'] - global_step
        if remaining is not None and remaining <= 0:
            break
        # Local generator isolates sampler state from model dropout and crops.
        order = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(cfg['seed'] + epoch)).tolist()
        offset = next_batch * tcfg['batch_size']
        loader = DataLoader(Subset(train_set, order[offset:]), batch_size=tcfg['batch_size'],
                            num_workers=0, shuffle=False,
                            generator=torch.Generator().manual_seed(cfg['seed'] + epoch))
        epoch_number = epoch + 1
        print('Epoch {}/{} | train: {} remaining batches | global updates={}'.format(
            epoch_number, tcfg['epochs'], len(loader), global_step), flush=True)
        rate = optimizer.param_groups[0]['lr']
        stats = train_epoch(model, loader, optimizer, scaler, device,
                            tcfg['accumulation_steps'], tcfg['amp'], remaining, criterion=criterion)
        global_step += stats['updates']
        updates_in_epoch += stats['updates']
        next_batch += stats['batches']
        complete_epoch = next_batch >= math.ceil(len(train_set) / tcfg['batch_size'])
        print('Epoch {}/{} | train pass done | validation: {} pairs, {} patches'.format(
            epoch_number, tcfg['epochs'], len(selected['val']), len(val_set)), flush=True)
        try:
            validation = validate(model, val_loader, device, tcfg['amp'], criterion=criterion)
        except FloatingPointError as error:
            # Preserve the exact failing weights for diagnosis without replacing
            # last.pt/best.pt or presenting this as a successful validation.
            failure_path = run_dir / 'validation_failure.pt'
            temporary = failure_path.with_suffix('.pt.tmp')
            torch.save({'diagnostic_only': True, 'model_state_dict': model.state_dict(),
                        'config': cfg, 'training_epoch': epoch_number, 'global_step': global_step,
                        'error': str(error)}, str(temporary))
            os.replace(str(temporary), str(failure_path))
            raise FloatingPointError('{}; diagnostic weights saved to {} '
                                     '(not a resume checkpoint)'.format(error, failure_path)) from error
        validation['evaluated_pair_count'] = len(selected['val'])
        validation['evaluated_pair_ids'] = [p.pair_id for p in selected['val']]
        validation['scope'] = 'full_val' if len(selected['val']) == len(pairs['val']) else 'selected_val_subset'
        improved = validation['f1'] > best_f1
        best_f1 = max(best_f1, validation['f1'])
        if complete_epoch:
            if updates_in_epoch:
                scheduler.step()
            epoch += 1
            next_batch = 0
            updates_in_epoch = 0
        record = {'epoch_next': epoch, 'next_batch': next_batch, 'global_step': global_step,
                  'learning_rate': rate, 'train': stats, 'val': validation,
                  'best_val_class1_f1': best_f1, 'elapsed_seconds': time.monotonic() - started,
                  'data_kind': dcfg['kind'], 'bounded_run': tcfg['max_updates'] is not None,
                  'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
        with history.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        meta = dict(epoch=epoch, next_batch=next_batch, global_step=global_step, best_f1=best_f1,
                    config=cfg, initialization=initialization, dataset_fingerprint=fingerprint,
                    last_validation=validation, updates_in_epoch=updates_in_epoch)
        print('Saving checkpoint: {}'.format(run_dir / 'last.pt'), flush=True)
        save_checkpoint(run_dir / 'last.pt', model, optimizer, scheduler, scaler, **meta)
        if improved:
            print('Saving best checkpoint: {} | val class-1 F1={:.4f}'.format(
                run_dir / 'best.pt', best_f1), flush=True)
            save_checkpoint(run_dir / 'best.pt', model, optimizer, scheduler, scaler, **meta)
        print('Epoch {}/{} | checkpoint saved | val F1={:.4f} | best F1={:.4f}'.format(
            epoch_number, tcfg['epochs'], validation['f1'], best_f1), flush=True)
        print(json.dumps(record), flush=True)
        write_json(run_dir / 'run_summary.json', record)
    status = 'Training complete' if epoch >= tcfg['epochs'] else 'Update limit reached'
    print('{} | completed epochs={}/{} | global updates={} | results={}'.format(
        status, epoch, tcfg['epochs'], global_step, run_dir), flush=True)
    return {'run_dir': str(run_dir), 'global_step': global_step, 'best_val_class1_f1': best_f1}


def main(argv=None):
    """Use the existing CLI with a default config for VS Code's Run button."""
    from .cli import main as cli_main
    arguments = sys.argv[1:] if argv is None else list(argv)
    # argparse takes the last --config, so explicit user arguments override it.
    return cli_main(['train', '--config', 'configs/changeformer_improved.json'] + arguments)


if __name__ == '__main__':
    main()
