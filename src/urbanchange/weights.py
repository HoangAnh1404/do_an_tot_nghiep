"""CPU checkpoint loading with explicit key matching and auditable reports."""
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import torch


class WeightLoadError(ValueError):
    """Checkpoint incompatibility; `report` contains the full diagnostic."""
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _strip_wrappers(key):
    prefixes = ("module.", "model.", "net_G.")
    while True:
        prefix = next((prefix for prefix in prefixes if key.startswith(prefix)), None)
        if prefix is None:
            return key
        key = key[len(prefix):]


def _unwrap(checkpoint):
    wrapper = []
    while isinstance(checkpoint, Mapping):
        key = next((key for key in ("state_dict", "model_state_dict", "model_G_state_dict", "model", "net_G")
                    if key in checkpoint and isinstance(checkpoint[key], Mapping)), None)
        if key is None:
            break
        wrapper.append(key)
        checkpoint = checkpoint[key]
    return checkpoint, ".".join(wrapper) or "raw"


def _source_candidates(key):
    canonical = _strip_wrappers(key)
    candidates = [canonical]
    for prefix in ("backbone.", "encoder."):
        if canonical.startswith(prefix):
            candidates.append("Tenc_x2." + canonical[len(prefix):])
    if canonical.startswith(("patch_embed", "block", "norm")):
        candidates.append("Tenc_x2." + canonical)
    return candidates


def _write_report(report, report_path):
    if report_path is not None:
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def load_weights(model, path, report_path=None, allow_partial=False):
    """Load CPU weights, accepting known wrappers/prefixes but never shape mismatch.

    Complete matching is required by default. `allow_partial=True` permits
    missing/unexpected tensors (e.g. an explicitly mapped encoder checkpoint),
    but zero matches, ambiguous mappings, and shape mismatches always fail.
    A failed validation leaves the model unchanged and still writes the report.
    Only load trusted pickle checkpoints when using the pinned PyTorch 1.10 API.
    """
    checkpoint_path = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state, wrapper = _unwrap(checkpoint)
    report = {"checkpoint": str(checkpoint_path), "sha256": digest.hexdigest(),
              "wrapper": wrapper, "allow_partial": bool(allow_partial),
              "loaded": [], "missing": [], "unexpected": [], "mismatched": [],
              "ambiguous": [], "mapping": {}, "status": "pending"}
    if not isinstance(state, Mapping):
        report["status"] = "error"
        report["error"] = "Checkpoint does not contain a state dictionary"
        report["counts"] = {"loaded": 0, "missing": len(model.state_dict()), "unexpected": 0, "mismatched": 0}
        _write_report(report, report_path)
        raise WeightLoadError(report["error"], report)

    target = model.state_dict()
    canonical_targets = {}
    for key in target:
        canonical_targets.setdefault(_strip_wrappers(key), []).append(key)
    selected = {}
    seen_targets = set()
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            report["unexpected"].append(str(key))
            continue
        matches = set()
        for candidate in _source_candidates(key):
            matches.update(canonical_targets.get(candidate, []))
        if not matches:
            report["unexpected"].append(key)
            continue
        if len(matches) != 1:
            report["ambiguous"].append({"checkpoint_key": key, "model_keys": sorted(matches)})
            continue
        target_key = next(iter(matches))
        if target_key in seen_targets:
            report["ambiguous"].append({"checkpoint_key": key, "model_keys": [target_key]})
            continue
        seen_targets.add(target_key)
        if tuple(value.shape) != tuple(target[target_key].shape):
            report["mismatched"].append({"checkpoint_key": key, "model_key": target_key,
                                         "checkpoint_shape": list(value.shape),
                                         "model_shape": list(target[target_key].shape)})
            continue
        selected[target_key] = value
        report["mapping"][key] = target_key
    report["loaded"] = sorted(selected)
    report["missing"] = sorted(set(target) - set(selected))
    report["unexpected"].sort()
    report["counts"] = {name: len(report[name]) for name in ("loaded", "missing", "unexpected", "mismatched")}
    invalid = (not selected or report["mismatched"] or report["ambiguous"] or
               (not allow_partial and (report["missing"] or report["unexpected"])))
    if invalid:
        report["status"] = "error"
        report["error"] = "Checkpoint incompatible: loaded=%d, missing=%d, unexpected=%d, mismatched=%d, ambiguous=%d" % (
            report["counts"]["loaded"], report["counts"]["missing"], report["counts"]["unexpected"],
            report["counts"]["mismatched"], len(report["ambiguous"]))
        _write_report(report, report_path)
        raise WeightLoadError(report["error"], report)
    model.load_state_dict(selected, strict=not allow_partial)
    report["status"] = "loaded"
    _write_report(report, report_path)
    return report
