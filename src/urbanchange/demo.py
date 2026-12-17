"""Serial localhost upload demo; images and predictions remain in memory."""
import base64
import binascii
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import WORKSPACE, resolve_path
from .inference import predict_pair


MAX_UPLOAD_BYTES = 24 * 1024 * 1024
MAX_REQUEST_BYTES = 33 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


def _decode_image(payload, label):
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("%s image upload is empty" % label)
    try:
        with Image.open(BytesIO(payload)) as image:
            width, height = image.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("%s image exceeds the limit of %d pixels" % (label, MAX_IMAGE_PIXELS))
            image.load()
            return np.array(image.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Cannot decode %s image: %s" % (label, error)) from error


def _png_url(image, preview=False, mask=False):
    image = image.copy()
    if preview:
        sampling = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
        image.thumbnail((1000, 1000), sampling)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def infer_request(config, checkpoint, before_bytes, after_bytes, model_cache=None):
    """Decode a registered pair, run shared tiled inference, and encode PNGs.

    The optional caller-owned dictionary caches a single loaded model. A changed
    checkpoint (path/size/mtime) or config invalidates it. Project checkpoint
    model and normalization settings are authoritative through the CLI loader.
    """
    if not isinstance(before_bytes, bytes) or not isinstance(after_bytes, bytes):
        raise ValueError("Both image uploads must contain bytes")
    if len(before_bytes) + len(after_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Combined image upload exceeds the %d MB limit" % (MAX_UPLOAD_BYTES // (1024 * 1024)))
    before = _decode_image(before_bytes, "before")
    after = _decode_image(after_bytes, "after")
    if before.shape != after.shape:
        raise ValueError("Before and after image dimensions must match; upload a registered pair")
    if not checkpoint or not str(checkpoint).strip():
        raise ValueError("Choose a trusted local .pt checkpoint before running prediction")
    checkpoint_path = resolve_path(checkpoint)
    if checkpoint_path.suffix.lower() != ".pt" or not checkpoint_path.is_file():
        raise ValueError("Checkpoint must be an existing trusted local .pt file: %s" % checkpoint_path)
    stat = checkpoint_path.stat()
    signature = (str(checkpoint_path), stat.st_size, stat.st_mtime_ns,
                 json.dumps(config, sort_keys=True, default=str))
    if model_cache is None:
        model_cache = {}
    if model_cache.get("signature") != signature:
        # Release the previous model before constructing a different one.
        model_cache.clear()
        from .cli import load_inference_model
        model_cache["entry"] = load_inference_model(config, checkpoint_path)
        model_cache["signature"] = signature
    model, actual, device, report = model_cache["entry"]
    prep = actual["data"]
    from .thresholds import decision_settings
    threshold, amp = decision_settings(config, prep, report)
    prediction = predict_pair(model, before, after, prep["patch_size"], device,
                              prep["mean"], prep["std"], amp, threshold)
    changed = prediction.astype(bool)
    # Same red overlay convention as visualize.save_prediction, kept in memory.
    overlay = after.copy()
    overlay[changed] = (0.55 * after[changed] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    mask = Image.fromarray(prediction.astype(np.uint8) * 255, mode="L")
    changed_pixels = int(changed.sum())
    total_pixels = int(changed.size)
    return {"before": _png_url(Image.fromarray(before), preview=True),
            "after": _png_url(Image.fromarray(after), preview=True),
            "mask": _png_url(mask), "mask_preview": _png_url(mask, preview=True, mask=True),
            "overlay": _png_url(Image.fromarray(overlay), preview=True),
            "width": before.shape[1], "height": before.shape[0],
            "changed_pixels": changed_pixels, "total_pixels": total_pixels,
            "change_ratio": changed_pixels / total_pixels,
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": report.get("sha256"),
            "decision_threshold": threshold, "decision_rule": "p_change > threshold",
            "model": actual["model"]["name"], "patch_size": prep["patch_size"],
            "meaning": "Predicted change pixels / original image pixels; not physical area"}


def available_checkpoints():
    """Suggest local .pt files only from the two project checkpoint roots."""
    paths = []
    for relative in ("results", "ChangeFormer/checkpoints"):
        root = (WORKSPACE / relative).resolve()
        if root.is_dir():
            for path in root.rglob("*.pt"):
                resolved = path.resolve()
                if path.is_file() and root in resolved.parents:
                    paths.append(str(resolved))
    return sorted(set(paths))


_INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Building change detection</title>
<style>
:root{font-family:system-ui,sans-serif;color:#152937;background:#f0f4f6}*{box-sizing:border-box}
body{max-width:1160px;margin:0 auto;padding:32px 20px}h1{margin:0 0 8px;font-size:30px}
p{line-height:1.6;color:#48606e}form,.result{background:white;padding:24px;border-radius:14px;margin-top:24px;border:1px solid #dce5ea}
label{display:block;font-weight:600;margin-bottom:8px}input{width:100%;font:inherit;padding:10px;border:1px solid #aabdc7;border-radius:7px}
.files,.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.field{margin-bottom:18px}
button,.download{display:inline-block;border:0;border-radius:8px;padding:12px 20px;background:#116b60;color:white;font:inherit;cursor:pointer;text-decoration:none}
button:disabled{opacity:.55;cursor:wait}.muted{font-size:13px;color:#5d717c}.grid img{max-width:100%;max-height:540px;object-fit:contain;background:#111e28;border-radius:6px;width:100%}
figure{margin:0}figcaption{font-weight:600;margin-bottom:8px}#status{white-space:pre-wrap;min-height:24px;margin-top:14px}.error{color:#ad2424}#summary{font-weight:600;font-size:18px}
@media(max-width:650px){.files,.grid{grid-template-columns:1fr}body{padding:20px 12px}}
</style></head><body>
<h1>Building change detection</h1>
<p>Upload two registered images of the same place. Compare the predicted change mask and its red overlay at the original image resolution.</p>
<form id="form"><div class="field"><label for="checkpoint">Trusted local checkpoint (.pt)</label>
<input id="checkpoint" name="checkpoint" list="checkpoints" value="%%CHECKPOINT%%" placeholder="results/my_run/best.pt" required>
<datalist id="checkpoints">%%OPTIONS%%</datalist>
<p class="muted">Suggestions come from results and ChangeFormer/checkpoints. Select a checkpoint you trust. Its saved model and preprocessing settings are used automatically.</p></div>
<div class="files"><div class="field"><label for="before">Before image</label><input id="before" type="file" accept="image/*" required></div>
<div class="field"><label for="after">After image</label><input id="after" type="file" accept="image/*" required></div></div>
<p class="muted">Both images must have equal dimensions and already be registered. Maximum 24 MB combined upload and 16 million pixels per image. Uploaded originals stay in memory.</p>
<button id="run" type="submit">Predict change</button><div id="status" role="status" aria-live="polite"></div></form>
<section id="result" class="result" hidden><p id="summary"></p><p class="muted">The ratio counts predicted change pixels. It is not physical area or a measured accuracy score.</p>
<div class="grid"><figure><figcaption>Before</figcaption><img id="before-view" alt="Before image"></figure>
<figure><figcaption>After</figcaption><img id="after-view" alt="After image"></figure>
<figure><figcaption>Prediction: white means change</figcaption><img id="mask-view" alt="Binary predicted change mask"></figure>
<figure><figcaption>Red overlay: predicted change</figcaption><img id="overlay-view" alt="Predicted change highlighted in red"></figure></div>
<p><a id="download" class="download" download="change_mask.png">Download original-resolution 0/255 PNG</a></p><p id="details" class="muted"></p></section>
<script>
const form=document.getElementById('form'),status=document.getElementById('status'),run=document.getElementById('run');
function readFile(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=()=>reject(new Error('Cannot read image file'));reader.readAsDataURL(file);});}
form.addEventListener('submit',async event=>{event.preventDefault();status.className='';document.getElementById('result').hidden=true;
const before=document.getElementById('before').files[0],after=document.getElementById('after').files[0];
if(!before||!after){status.textContent='Choose both images.';return;}
if(before.size+after.size>24*1024*1024){status.className='error';status.textContent='Combined upload exceeds 24 MB.';return;}
run.disabled=true;status.textContent='Loading checkpoint and predicting image tiles...';
try{const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({checkpoint:document.getElementById('checkpoint').value,before:await readFile(before),after:await readFile(after)})});
const data=await response.json();if(!response.ok)throw new Error(data.error||'Prediction failed');
for(const key of ['before','after','overlay'])document.getElementById(key+'-view').src=data[key];
document.getElementById('mask-view').src=data.mask_preview;document.getElementById('download').href=data.mask;
document.getElementById('summary').textContent=(100*data.change_ratio).toFixed(2)+'% predicted change ('+data.changed_pixels.toLocaleString()+' / '+data.total_pixels.toLocaleString()+' pixels)';
document.getElementById('details').textContent=data.width+' × '+data.height+' pixels · '+data.model+' · patch '+data.patch_size+' · threshold '+data.decision_threshold+' · '+data.checkpoint;
document.getElementById('result').hidden=false;status.textContent='Prediction complete. The downloaded mask preserves the original image dimensions.';
}catch(error){status.className='error';status.textContent=error.message;}finally{run.disabled=false;}});
</script></body></html>"""


def _index(checkpoint):
    options = "".join('<option value="%s"></option>' % escape(path, quote=True)
                      for path in available_checkpoints())
    return _INDEX.replace("%%CHECKPOINT%%", escape(str(checkpoint or ""), quote=True)).replace("%%OPTIONS%%", options)


def _decode_base64(value, label):
    if not isinstance(value, str):
        raise ValueError("Missing %s image upload" % label)
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Invalid %s image upload encoding" % label) from error


def make_server(config, checkpoint=None, port=8501):
    """Construct a localhost-only serial server, without preloading a model."""
    cache = {}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload, content_type="application/json; charset=utf-8"):
            data = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, _index(checkpoint), "text/html; charset=utf-8")
            elif self.path == "/health":
                self._send(200, {"status": "ok", "model_loaded": bool(cache)})
            else:
                self._send(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if self.path != "/api/predict":
                self._send(404, {"error": "Unknown endpoint"})
                return
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Send an application/json image upload")
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > MAX_REQUEST_BYTES:
                    self._send(413, {"error": "Upload request must be nonempty and at most 33 MB"})
                    return
                self.connection.settimeout(60)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Incomplete image upload")
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Upload request must be a JSON object")
                result = infer_request(config, payload.get("checkpoint") or checkpoint,
                                       _decode_base64(payload.get("before"), "before"),
                                       _decode_base64(payload.get("after"), "after"), cache)
                self._send(200, result)
            except (ValueError, TypeError, OSError) as error:
                self._send(400, {"error": str(error)})
            except Exception as error:
                self._send(500, {"error": "Prediction failed: %s" % error})

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(config, checkpoint=None, port=8501):
    server = make_server(config, checkpoint, port)
    print("Building change demo: http://127.0.0.1:%d (Ctrl+C to stop)" % server.server_address[1], flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
