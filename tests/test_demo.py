"""In-memory web demo contracts, using real tiled prediction on a CPU toy model."""
import base64
import copy
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urbanchange.config import DEFAULTS
from urbanchange.demo import infer_request, make_server


class PixelChangeModel(nn.Module):
    def forward(self, before, after):
        score = after[:, :1]
        return torch.cat([-score, score], dim=1)


def image_bytes(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


class DemoTests(unittest.TestCase):
    def test_request_envelope_can_hold_maximum_base64_upload_and_metadata(self):
        from urbanchange.demo import MAX_REQUEST_BYTES, MAX_UPLOAD_BYTES
        base64_bytes = 4 * ((MAX_UPLOAD_BYTES + 2) // 3)
        self.assertGreaterEqual(MAX_REQUEST_BYTES, base64_bytes + 4096)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.checkpoint = Path(self.temp.name) / "toy.pt"
        self.checkpoint.write_bytes(b"loader fixture")
        self.config = copy.deepcopy(DEFAULTS)
        self.config["device"] = "cpu"
        self.config["data"]["patch_size"] = 32
        self.actual = copy.deepcopy(self.config)
        # Loader-authoritative normalization differs from the request config.
        self.actual["data"]["mean"] = [.5, .5, .5]
        self.config["data"]["mean"] = [0., 0., 0.]
        self.loader = patch("urbanchange.cli.load_inference_model", return_value=(
            PixelChangeModel(), self.actual, "cpu", {"sha256": "toy-hash"}))
        self.loader_mock = self.loader.start()
        self.addCleanup(self.loader.stop)

    def test_mask_download_is_original_size_binary_255_and_ratio_uses_real_pixels(self):
        before = np.zeros((3, 5, 3), dtype=np.uint8)
        after = before.copy()
        after[:2, :3, 0] = 255
        result = infer_request(self.config, self.checkpoint,
                               image_bytes(before), image_bytes(after))
        binary = base64.b64decode(result["mask"].split(",", 1)[1])
        with Image.open(BytesIO(binary)) as image:
            downloaded = np.array(image)
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.size, (5, 3))
        self.assertEqual(set(np.unique(downloaded)), {0, 255})
        self.assertEqual(int((downloaded == 255).sum()), 6)
        self.assertEqual(result["changed_pixels"], 6)
        self.assertEqual(result["total_pixels"], 15)
        self.assertEqual(result["change_ratio"], .4)
        self.assertEqual(result["checkpoint_sha256"], "toy-hash")

    def test_size_mismatch_and_invalid_image_fail_before_loading_checkpoint(self):
        before = image_bytes(np.zeros((3, 5, 3), dtype=np.uint8))
        after = image_bytes(np.zeros((4, 5, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            infer_request(self.config, self.checkpoint, before, after)
        with self.assertRaisesRegex(ValueError, "image"):
            infer_request(self.config, self.checkpoint, b"not an image", before)
        self.loader_mock.assert_not_called()

    def test_cache_reuses_checkpoint_model_and_authoritative_preprocessing(self):
        payload = image_bytes(np.zeros((2, 2, 3), dtype=np.uint8))
        cache = {}
        first = infer_request(self.config, self.checkpoint, payload, payload, cache)
        second = infer_request(self.config, self.checkpoint, payload, payload, cache)
        self.assertEqual(first["changed_pixels"], 0)
        self.assertEqual(second["changed_pixels"], 0)
        self.assertEqual(self.loader_mock.call_count, 1)

    def test_demo_uses_bound_threshold_artifact(self):
        artifact = Path(self.temp.name) / 'threshold.json'
        artifact.write_text(json.dumps({'schema_version':1, 'threshold':.95,
            'decision_rule':'p_change > threshold', 'checkpoint_sha256':'toy-hash',
            'preprocessing':{k:self.actual['data'][k] for k in ('patch_size','mean','std')},
            'selection_split':'val','selection_scope':'full_val', 'finalized':True,
            'evaluated_pair_count':1,'total_val_pairs':1,'pair_ids':['val_fixture'],
            'inference_precision':'fp32'}))
        self.config['eval']['threshold_file'] = str(artifact)
        payload = image_bytes(np.full((3,5,3),255,dtype=np.uint8))
        result = infer_request(self.config,self.checkpoint,payload,payload)
        self.assertEqual(result['decision_threshold'],.95)
        self.assertEqual(result['changed_pixels'],0)

    def test_pixel_and_byte_limits_fail_before_model_load(self):
        payload = image_bytes(np.zeros((2, 2, 3), dtype=np.uint8))
        with patch("urbanchange.demo.MAX_IMAGE_PIXELS", 3):
            with self.assertRaisesRegex(ValueError, "pixels"):
                infer_request(self.config, self.checkpoint, payload, payload)
        with patch("urbanchange.demo.MAX_UPLOAD_BYTES", 2):
            with self.assertRaisesRegex(ValueError, "upload"):
                infer_request(self.config, self.checkpoint, payload, payload)
        self.loader_mock.assert_not_called()

    def test_server_binds_loopback_and_health_without_loading_model(self):
        import http.client
        import threading
        server = make_server(self.config, self.checkpoint, port=0)
        self.addCleanup(server.server_close)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            connection.request("GET", "/health")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["status"], "ok")
            connection.request("GET", "/")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            page = response.read().decode("utf-8")
            self.assertIn('type="file"', page)
            self.assertIn("0/255", page)
            connection.request("POST", "/api/predict", json.dumps({"before": "broken", "after": "broken"}),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn("encoding", json.loads(response.read())["error"])
            connection.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)
        self.loader_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
