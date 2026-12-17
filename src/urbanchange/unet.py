"""Optional six-channel early-fusion U-Net baseline, initialized from scratch."""
import torch
from torch import nn
from torch.nn import functional as F

from .models import validate_pair


def _block(in_channels, out_channels):
    groups = min(8, out_channels)
    while out_channels % groups:
        groups -= 1
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
    )


class UNetEarlyFusion(nn.Module):
    """Concatenate A/B RGB images and return two full-resolution logits."""
    def __init__(self, base_channels=32, n_class=2):
        super().__init__()
        if not isinstance(base_channels, int) or base_channels < 1:
            raise ValueError("base_channels must be a positive integer")
        if n_class != 2:
            raise ValueError("This binary change detection pipeline requires n_class=2")
        widths = [base_channels * factor for factor in (1, 2, 4, 8, 16)]
        self.encoders = nn.ModuleList([_block(6, widths[0])] + [
            _block(widths[index - 1], widths[index]) for index in range(1, 5)])
        self.decoders = nn.ModuleList([
            _block(widths[index + 1] + widths[index], widths[index])
            for index in range(3, -1, -1)])
        self.classifier = nn.Conv2d(widths[0], n_class, 1)

    def forward(self, image_a, image_b):
        validate_pair(image_a, image_b)
        features = []
        x = torch.cat([image_a, image_b], dim=1)
        for index, encoder in enumerate(self.encoders):
            if index:
                x = F.max_pool2d(x, 2)
            x = encoder(x)
            features.append(x)
        for decoder, skip in zip(self.decoders, reversed(features[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.classifier(x)
