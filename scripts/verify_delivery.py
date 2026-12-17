"""Bounded delivery checks against actual smoke artifacts and localhost demo."""
import base64
import gc
import http.client
from io import BytesIO
import json
import threading

import numpy as np
from PIL import Image
import torch

from src.urbanchange.config import load_config, resolve_path, write_json
from src.urbanchange.demo import make_server
from src.urbanchange.models import build_model
from src.urbanchange.train import seed_everything


def main():
    cfg = load_config('configs/smoke.json')
    torch.set_num_threads(2)
    best = resolve_path('results/smoke_changeformer_cpu/best.pt')
    last = best.parent / 'last.pt'
    checkpoint = torch.load(best, map_location='cpu')
    assert checkpoint['global_step'] == 10
    seed_everything(cfg['seed'])
    initialized = build_model(cfg['model'])
    differences = [float((value.detach() - checkpoint['model_state_dict'][key]).abs().max())
                   for key, value in initialized.named_parameters()]
    assert max(differences) > 0
    result = {'real_model': type(initialized.model).__name__, 'patch_size': 256,
              'data_kind': 'S2Looking', 'initial_smoke_updates': checkpoint['global_step'],
              'changed_parameter_tensors': sum(difference > 0 for difference in differences),
              'maximum_absolute_weight_change': max(differences)}
    del checkpoint, initialized
    gc.collect()
    checkpoint = torch.load(last, map_location='cpu')
    assert checkpoint['global_step'] == 11 and checkpoint['next_batch'] == 1
    result['resumed_checkpoint'] = {key: checkpoint[key] for key in (
        'global_step', 'epoch', 'next_batch', 'updates_in_epoch', 'best_f1')}
    result['optimizer_parameter_states'] = len(checkpoint['optimizer']['state'])
    del checkpoint
    gc.collect()
    with Image.open(resolve_path('results/smoke_evaluation/predictions/1001.png')) as mask:
        assert mask.size == (1024, 1024) and set(np.unique(mask)).issubset({0, 255})
    with Image.open(resolve_path('results/smoke_prediction/predictions/pair.png')) as mask:
        assert mask.size == (1024, 1024) and set(np.unique(mask)).issubset({0, 255})
    result['full_resolution_export_checks'] = 'passed'
    server = make_server(cfg, str(best), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection('127.0.0.1', server.server_address[1], timeout=180)
    try:
        connection.request('GET', '/health')
        response = connection.getresponse()
        assert response.status == 200
        result['demo_health'] = json.loads(response.read())
        connection.request('GET', '/')
        response = connection.getresponse()
        assert response.status == 200 and 'type="file"' in response.read().decode('utf-8')
        encoded = {}
        for key, folder in (('before', 'Image1'), ('after', 'Image2')):
            with Image.open(resolve_path('data/S2Looking/train/{}/1.png'.format(folder))) as image:
                stream = BytesIO()
                image.crop((0, 0, 256, 256)).save(stream, format='PNG')
                encoded[key] = base64.b64encode(stream.getvalue()).decode('ascii')
        connection.request('POST', '/api/predict', json.dumps(dict(checkpoint=str(best), **encoded)),
                           {'Content-Type': 'application/json'})
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200, payload
        for key in ('mask', 'overlay'):
            binary = base64.b64decode(payload[key].split(',', 1)[1])
            target = resolve_path('results/demo_{}.png'.format(key))
            target.write_bytes(binary)
        with Image.open(BytesIO(base64.b64decode(payload['mask'].split(',', 1)[1]))) as mask:
            assert mask.size == (256, 256) and set(np.unique(mask)).issubset({0, 255})
            assert float((np.array(mask) == 255).mean()) == payload['change_ratio']
        result['demo_real_model_http_prediction'] = {
            key: payload[key] for key in ('model', 'patch_size', 'width', 'height',
                                         'change_ratio', 'changed_pixels', 'total_pixels', 'checkpoint_sha256')}
        result['demo_input_scope'] = 'Top-left 256x256 crop of real train pair 1; no accuracy evaluation'
    finally:
        connection.close()
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
    result['status'] = 'passed'
    write_json(resolve_path('results/delivery_verification.json'), result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
