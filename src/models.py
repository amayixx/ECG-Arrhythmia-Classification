"""Transfer-learning model builders (torchvision backbones, AAMI head).

Two model families are provided:

* ``build_model`` — standard ResNet fine-tuned for image-only classification.
  Returns a thin ``_PlainModel`` wrapper so its ``forward(image, rr=None)``
  signature is compatible with the dual-input training loop (rr is ignored).

* ``build_model_with_rr`` — dual-input ``ResNetWithRR`` that concatenates the
  ResNet image embedding with a small MLP over the 4 normalised RR-interval
  features before the final linear classifier.  This is the primary model for
  the two-stage AAMI pipeline; RR features are the key discriminator for the S
  (supraventricular ectopic) class, whose QRS morphology is near-identical to N
  in scalogram images.
"""

import torch
import torch.nn as nn
from torchvision import models

_BUILDERS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "alexnet":  (models.alexnet,  models.AlexNet_Weights.DEFAULT),
}


def _load_backbone(arch: str, pretrained: bool, freeze: bool) -> nn.Module:
    if arch not in _BUILDERS:
        raise ValueError(f"Unknown arch '{arch}', expected one of {list(_BUILDERS)}")
    builder_fn, weights = _BUILDERS[arch]
    model = builder_fn(weights=weights if pretrained else None)
    if freeze:
        for param in model.parameters():
            param.requires_grad = False
    return model


class _PlainModel(nn.Module):
    """Standard torchvision ResNet with a uniform forward(image, rr=None) signature.

    The ``rr`` argument is accepted but silently ignored, making this model
    drop-in compatible with the dual-input training loop.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, image: torch.Tensor, rr: torch.Tensor | None = None) -> torch.Tensor:
        return self.backbone(image)


class ResNetWithRR(nn.Module):
    """Dual-input model: ResNet image branch + RR-interval MLP branch.

    Architecture (Wang et al. 2021, adapted):
      image → ResNet18 feature extractor → 512-d embedding
      rr    → Linear(4→32) → ReLU → Dropout → Linear(32→32) → ReLU → 32-d embedding
      [512 + 32] → Linear → num_classes

    The RR branch weight is initialised with small values so the model starts
    close to the image-only baseline and gradually learns to exploit RR context.
    """

    def __init__(self, backbone: nn.Module, rr_dim: int = 4, num_classes: int = 2):
        super().__init__()

        # Image branch: strip the final FC from the backbone
        if hasattr(backbone, 'fc'):
            img_features = backbone.fc.in_features
            # Replace fc with Identity so backbone.forward still works end-to-end,
            # then use children()[:-1] to drop it for explicit feature extraction.
            self._img_branch = nn.Sequential(*list(backbone.children())[:-1])
        else:  # AlexNet-style
            raise NotImplementedError("ResNetWithRR only supports resnet18/50")

        # RR branch
        self._rr_branch = nn.Sequential(
            nn.Linear(rr_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        nn.init.xavier_uniform_(self._rr_branch[0].weight, gain=0.1)
        nn.init.xavier_uniform_(self._rr_branch[3].weight, gain=0.1)

        self._classifier = nn.Linear(img_features + 32, num_classes)

    def forward(self, image: torch.Tensor,
                rr: torch.Tensor | None = None) -> torch.Tensor:
        img_feat = self._img_branch(image).flatten(1)          # (B, 512)

        if rr is not None:
            rr_feat = self._rr_branch(rr)                      # (B, 32)
        else:
            rr_feat = torch.zeros(img_feat.size(0), 32, device=img_feat.device)

        return self._classifier(torch.cat([img_feat, rr_feat], dim=1))


def build_model(arch: str = "resnet18", num_classes: int = 5,
                pretrained: bool = True, freeze_backbone: bool = False) -> _PlainModel:
    """Image-only model with a uniform forward(image, rr=None) signature."""
    backbone = _load_backbone(arch, pretrained, freeze_backbone)

    if arch == "alexnet":
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)

    return _PlainModel(backbone)


def build_model_with_rr(arch: str = "resnet18", num_classes: int = 2,
                        rr_dim: int = 4,
                        pretrained: bool = True,
                        freeze_backbone: bool = False) -> ResNetWithRR:
    """Dual-input model: ResNet image branch + RR-interval MLP branch."""
    backbone = _load_backbone(arch, pretrained, freeze_backbone)
    return ResNetWithRR(backbone, rr_dim=rr_dim, num_classes=num_classes)
