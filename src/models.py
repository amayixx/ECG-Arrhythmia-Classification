"""Transfer-learning model builders (torchvision backbones, AAMI head)."""

import torch.nn as nn
from torchvision import models


def build_model(arch: str = "resnet18", num_classes: int = 5,
                pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    """Build a torchvision backbone with its classification head replaced.

    arch: "resnet18" (default, CPU-friendly), "resnet50" or "alexnet".
    freeze_backbone=False fine-tunes the whole network (paper 2 style).
    freeze_backbone=True only trains the new head (paper 1 style feature extraction).
    """
    builders = {
        "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        "alexnet": (models.alexnet, models.AlexNet_Weights.DEFAULT),
    }
    if arch not in builders:
        raise ValueError(f"Unknown arch '{arch}', expected one of {list(builders)}")

    builder_fn, weights = builders[arch]
    model = builder_fn(weights=weights if pretrained else None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if arch == "alexnet":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:  # resnet18 / resnet50
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    return model
