"""JSON configuration with Windows-friendly, workspace-relative paths."""
import copy
import json
import math
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]

DEFAULTS = {
    'seed': 2026, 'device': 'cuda', 'cpu_threads': 2,
    'data': {'root': 'data/S2Looking', 'patch_size': 256, 'num_workers': 0,
             'mean': [.5, .5, .5], 'std': [.5, .5, .5], 'folders': None,
             'train_limit': None, 'val_limit': None, 'kind': 'S2Looking',
             'positive_crop_probability': 0.0, 'min_change_fraction': .001,
             'positive_crop_attempts': 10, 'expected_counts': None},
    'model': {'name': 'changeformer_v6', 'repo': 'ChangeFormer', 'embed_dim': 256,
              'n_class': 2, 'base_channels': 32},
    'train': {'run_dir': 'results/changeformer_s2looking', 'epochs': 100,
              'batch_size': 1, 'lr': 1e-4, 'weight_decay': .01,
              'accumulation_steps': 1, 'amp': True, 'scheduler': 'cosine',
              'max_updates': None, 'pretrained': None, 'pretrained_source': None,
              'allow_partial_pretrained': False, 'min_free_disk_gb': 0.0},
    'eval': {'split': 'val', 'checkpoint': None, 'output_dir': 'results/evaluation',
             'limit': None, 'save_limit': 8, 'threshold': .5, 'threshold_file': None},
    'loss': {'name': 'ce', 'class_weights': None, 'ce_weight': 1.0,
             'dice_weight': 1.0, 'smooth': 1.0},
}


def resolve_path(path):
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (WORKSPACE / value).resolve()


def _merge(base, update):
    for key, value in update.items():
        if key not in base:
            raise ValueError('Unknown configuration key: {}'.format(key))
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value)
        else:
            base[key] = value


def validate_config(cfg):
    data, model, train, ev = (cfg[k] for k in ('data', 'model', 'train', 'eval'))
    for key in ('amp', 'allow_partial_pretrained'):
        if type(train[key]) is not bool:
            raise ValueError('train.{} must be a JSON boolean'.format(key))
    for section, keys in ((data, ('patch_size',)), (train, ('epochs', 'batch_size', 'accumulation_steps'))):
        for key in keys:
            if type(section[key]) is not int or section[key] < 1:
                raise ValueError('{} must be a positive integer'.format(key))
    counts = data['expected_counts']
    if counts is not None and (not isinstance(counts, dict) or set(counts) != {'train', 'val', 'test'}
                               or any(type(n) is not int or n < 0 for n in counts.values())):
        raise ValueError('data.expected_counts must be null or nonnegative train/val/test counts')
    if type(data['num_workers']) is not int or data['num_workers'] < 0:
        raise ValueError('num_workers must be a nonnegative integer')
    if model['n_class'] != 2:
        raise ValueError('Binary design requires n_class=2')
    if model['name'] not in ('changeformer_v6', 'unet_ef', 'fcn_resnet50_ef'):
        raise ValueError('Unknown model name')
    if model['name'] == 'changeformer_v6' and (data['patch_size'] < 32 or data['patch_size'] % 32):
        raise ValueError('ChangeFormer patch_size must be a multiple of 32, >=32')
    if model['name'] == 'fcn_resnet50_ef' and (data['patch_size'] < 32 or data['patch_size'] % 32):
        raise ValueError('FCN patch_size must be a multiple of 32, >=32')
    if len(data['mean']) != 3 or len(data['std']) != 3 or any(x <= 0 for x in data['std']):
        raise ValueError('RGB mean/std must have length 3; std must be positive')
    for value in (data['train_limit'], data['val_limit'], train['max_updates'], ev['limit']):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError('Limits must be null or a positive integer')
    if ev['split'] not in ('val', 'test'):
        raise ValueError('Evaluation split must be val or test')
    if (type(ev['threshold']) not in (int, float) or not math.isfinite(ev['threshold'])
            or not 0 <= ev['threshold'] <= 1):
        raise ValueError('eval.threshold must be a finite number in [0,1]')
    if ev['threshold_file'] is not None and not isinstance(ev['threshold_file'], str):
        raise ValueError('eval.threshold_file must be null or a path string')
    if train['scheduler'] not in ('cosine', 'constant'):
        raise ValueError('scheduler must be cosine or constant')
    if train['lr'] <= 0 or train['weight_decay'] < 0:
        raise ValueError('Invalid learning rate or weight decay')
    def finite_number(value):
        return type(value) in (int, float) and math.isfinite(value)
    if not finite_number(train['min_free_disk_gb']) or train['min_free_disk_gb'] < 0:
        raise ValueError('train.min_free_disk_gb must be a finite nonnegative number')
    for key in ('positive_crop_probability', 'min_change_fraction'):
        if not finite_number(data[key]) or not 0 <= data[key] <= 1:
            raise ValueError('data.{} must be a finite number in [0,1]'.format(key))
    if type(data['positive_crop_attempts']) is not int or data['positive_crop_attempts'] < 1:
        raise ValueError('positive_crop_attempts must be a positive integer')
    loss = cfg['loss']
    if loss['name'] not in ('ce', 'ce_dice'):
        raise ValueError('loss.name must be ce or ce_dice')
    weights = loss['class_weights']
    if weights is not None and (not isinstance(weights, list) or len(weights) != 2
                               or any(not finite_number(w) or w <= 0 for w in weights)):
        raise ValueError('loss.class_weights must be null or two finite positive numbers')
    for key in ('ce_weight', 'dice_weight', 'smooth'):
        if not finite_number(loss[key]) or loss[key] < 0 or (key != 'dice_weight' and loss[key] == 0):
            raise ValueError('Invalid loss.{}'.format(key))
    return cfg


def normalize_config(update):
    """Fill newly added defaults without changing legacy experiment semantics."""
    cfg = copy.deepcopy(DEFAULTS)
    _merge(cfg, update)
    return validate_config(cfg)


def load_config(path):
    with open(resolve_path(path), encoding='utf-8-sig') as stream:
        update = json.load(stream)
    return normalize_config(update)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
