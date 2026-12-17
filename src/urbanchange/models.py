"""Pair-in/logits-out models, including the unmodified official ChangeFormerV6."""
import importlib
from pathlib import Path
import sys
from typing import Mapping

import torch
from torch import nn


def validate_pair(image_a, image_b, multiple=32):
    """Validate co-registered RGB batches without resizing or changing values."""
    if not isinstance(image_a, torch.Tensor) or not isinstance(image_b, torch.Tensor):
        raise TypeError("Both inputs must be torch tensors in [B, 3, H, W] format")
    if image_a.ndim != 4 or image_b.ndim != 4 or image_a.shape != image_b.shape:
        raise ValueError("Input pairs must have identical [B, 3, H, W] shapes")
    if image_a.shape[0] < 1 or image_a.shape[1] != 3:
        raise ValueError("Input pairs require a positive batch size and three RGB channels")
    if any(size < multiple or size % multiple for size in image_a.shape[-2:]):
        raise ValueError("Input height and width must be multiples of %d and at least %d" % (multiple, multiple))
    if not image_a.is_floating_point() or not image_b.is_floating_point():
        raise TypeError("Model inputs must be floating point tensors")
    if image_a.device != image_b.device or image_a.dtype != image_b.dtype:
        raise ValueError("Input pairs must share dtype and device")


def _official_class(repo):
    repo_path = Path(repo).expanduser()
    if not repo_path.is_absolute():
        repo_path = Path(__file__).resolve().parents[2] / repo_path
    repo_path = repo_path.resolve()
    source = repo_path / "models" / "ChangeFormer.py"
    if not source.is_file():
        raise FileNotFoundError("Official ChangeFormer source not found: %s" % source)

    # Upstream uses absolute imports from a package named `models`. Fail clearly
    # if another project already owns that namespace; never replace its modules.
    existing = sys.modules.get("models")
    if existing is not None:
        locations = getattr(existing, "__path__", [])
        if not any(Path(location).resolve() == source.parent for location in locations):
            raise ImportError("The 'models' package is already imported from another repository; "
                              "start a clean process before building ChangeFormerV6")
    repo_string = str(repo_path)
    if repo_string not in sys.path:
        sys.path.insert(0, repo_string)
    module = importlib.import_module("models.ChangeFormer")
    if Path(module.__file__).resolve() != source:
        raise ImportError("Refusing to use ChangeFormer imported from a different repository")
    return module.ChangeFormerV6


class ChangeFormerAdapter(nn.Module):
    """Official V6 with the final multiscale output exposed as raw class logits."""
    def __init__(self, repo="ChangeFormer", embed_dim=256, n_class=2):
        super().__init__()
        if n_class != 2:
            raise ValueError("This binary change detection pipeline requires n_class=2")
        if not isinstance(embed_dim, int) or embed_dim < 1:
            raise ValueError("embed_dim must be a positive integer")
        official = _official_class(repo)
        self.model = official(input_nc=3, output_nc=n_class,
                              decoder_softmax=False, embed_dim=embed_dim)

    def forward(self, image_a, image_b):
        validate_pair(image_a, image_b)
        outputs = self.model(image_a, image_b)
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise RuntimeError("Official ChangeFormerV6 must return a non-empty multiscale sequence")
        logits = outputs[-1]
        expected = (image_a.shape[0], 2, image_a.shape[2], image_a.shape[3])
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
            raise RuntimeError("ChangeFormer final logits must have shape %s" % (expected,))
        return logits


def build_model(config):
    """Build a binary pair-in/logits-out model from a model mapping."""
    if not isinstance(config, Mapping):
        raise TypeError("Model config must be a mapping")
    name = config.get("name", "changeformer_v6").lower()
    if name == "changeformer_v6":
        return ChangeFormerAdapter(repo=config.get("repo", "ChangeFormer"),
                                   embed_dim=config.get("embed_dim", 256),
                                   n_class=config.get("n_class", 2))
    if name == "unet_ef":
        from .unet import UNetEarlyFusion
        return UNetEarlyFusion(base_channels=config.get("base_channels", 32),
                               n_class=config.get("n_class", 2))
    if name == "fcn_resnet50_ef":
        from .fcn import FCNResNet50EarlyFusion
        return FCNResNet50EarlyFusion(n_class=config.get("n_class", 2))
    raise ValueError("Unknown model name: %s" % name)
