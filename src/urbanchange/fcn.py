"""FCN-ResNet50 Early Fusion using the installed torchvision implementation.

This is a ResNet-based FCN variant, not the original VGG FCN-8s. Both the
backbone and segmentation head start randomly; construction never downloads
weights. Project checkpoints are handled by the shared weight loader/trainer.
"""
import torch
from torch import nn

from .models import validate_pair


class FCNResNet50EarlyFusion(nn.Module):
    """Fuse two RGB images into six channels and return two raw logits."""

    def __init__(self, n_class=2):
        super().__init__()
        if n_class != 2:
            raise ValueError('This binary change detection pipeline requires n_class=2')
        from torchvision.models.segmentation import fcn_resnet50

        # torchvision 0.11 defaults pretrained_backbone=True independently of
        # pretrained=False. Explicitly disable BOTH sources of pretrained data.
        self.model = fcn_resnet50(pretrained=False, pretrained_backbone=False,
                                  progress=False, num_classes=n_class, aux_loss=False)
        stem = self.model.backbone.conv1
        self.model.backbone.conv1 = nn.Conv2d(
            6, stem.out_channels, kernel_size=stem.kernel_size,
            stride=stem.stride, padding=stem.padding, bias=False)
        # Match ResNet's convolution initialization for the replacement stem.
        nn.init.kaiming_normal_(self.model.backbone.conv1.weight,
                               mode='fan_out', nonlinearity='relu')

    def forward(self, image_a, image_b):
        validate_pair(image_a, image_b)
        logits = self.model(torch.cat((image_a, image_b), dim=1))['out']
        expected = (image_a.shape[0], 2, image_a.shape[2], image_a.shape[3])
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
            raise RuntimeError('FCN final logits must have shape {}'.format(expected))
        return logits
