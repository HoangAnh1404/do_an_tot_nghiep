"""One bounded real-V6 update; report allocator state when CUDA fails."""
import argparse
import json
import traceback
import ctypes

import torch

from src.urbanchange.config import load_config, resolve_path, write_json
from src.urbanchange.data import ChangeDataset, discover_pairs
from src.urbanchange.models import build_model
from src.urbanchange.train import seed_everything
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--deterministic', choices=['yes', 'no'], default='yes')
    parser.add_argument('--amp', choices=['yes', 'no'], default='yes')
    args = parser.parse_args()
    torch.set_num_threads(2)
    seed_everything(2026)
    torch.backends.cudnn.deterministic = args.deterministic == 'yes'
    config = load_config('configs/smoke.json')
    model = build_model(config['model']).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    pairs = discover_pairs(resolve_path(config['data']['root']), folders=config['data']['folders'])['train']
    batch = next(iter(DataLoader(ChangeDataset(pairs[:1], training=True), batch_size=1, num_workers=0)))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp == 'yes')
    result = {'deterministic': torch.backends.cudnn.deterministic,
              'amp': args.amp, 'cudnn_version': torch.backends.cudnn.version()}

    def memory():
        fields = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total_physical', 'available_physical',
            'total_pagefile', 'available_pagefile', 'total_virtual', 'available_virtual', 'available_extended')]
        status = type('MemoryStatus', (ctypes.Structure,), {'_fields_': fields})()
        status.length = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved(),
                'peak': torch.cuda.max_memory_allocated(), 'free_total': list(torch.cuda.mem_get_info()),
                'host': {key: getattr(status, key) for key, _ in fields}}
    result['before_forward'] = memory()
    try:
        with torch.cuda.amp.autocast(enabled=args.amp == 'yes'):
            logits = model(batch['A'].cuda(), batch['B'].cuda())
            loss = torch.nn.functional.cross_entropy(logits, batch['M'].cuda())
        result['after_forward'] = memory()
        scaler.scale(loss).backward()
        result['after_backward'] = memory()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        result['after_step'] = memory()
        result['loss'] = float(loss)
        result['status'] = 'passed'
    except Exception:
        result['status'] = 'failed'
        result['traceback'] = traceback.format_exc()
        result['on_error'] = memory()
    write_json(resolve_path(args.output), result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
