"""Stage 4: MobileNetV3-Small adapted to 32 x 32 CIFAR-10 images."""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small


def build_mobilenet_v3_small(num_classes=10):
    # weights=None: trained from scratch on CIFAR-10, no ImageNet weights.
    model = mobilenet_v3_small(weights=None, num_classes=num_classes)

    # The original network shrinks its input 32x, which would turn a 32 x 32
    # image into a single 1 x 1 feature. Removing the first two strides
    # keeps a 4 x 4 feature map before global pooling.
    model.features[0][0].stride = (1, 1)

    for module in model.features[1].modules():
        if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
            module.stride = (1, 1)

    return model


if __name__ == "__main__":
    model = build_mobilenet_v3_small().eval()
    x = torch.randn(8, 3, 32, 32)
    print("Feature map:", tuple(model.features(x).shape))
    print("Output shape:", tuple(model(x).shape))
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
