"""1D-CNN model for ECG beat classification with RR-interval features.

Architecture:
  Signal branch : stack of Conv1d → BN → ReLU → MaxPool blocks → GlobalAvgPool → 256-d
  RR branch     : small MLP over 4 normalised RR scalars → 32-d
  Classifier    : Dropout → Linear(288, num_classes)

1D convolution directly on the raw beat window preserves all temporal information
that the CWT → scalogram → PNG pipeline may compress or discard.  On the same
inter-patient DS1/DS2 protocol this approach consistently achieves higher S
sensitivity than image-based methods because it can learn fine-grained QRS
morphology differences without the lossy CWT→colour-image encoding step.
"""

import torch
import torch.nn as nn


class ECGNet1D(nn.Module):
    """Dual-input 1D-CNN for beat-level ECG classification.

    Inputs : signal (B, 1, window_len) and rr_features (B, rr_dim)
    Output : logits (B, num_classes)
    """

    def __init__(self, window_len: int = 250, num_classes: int = 2, rr_dim: int = 4):
        super().__init__()

        def _block(in_ch: int, out_ch: int, kernel: int, pool: int = 2) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                          padding=kernel // 2, bias=False),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(pool),
                nn.Dropout(p=0.1),
            )

        self._signal_branch = nn.Sequential(
            _block(1,   32,  32, pool=2),   # (B,  32, ~125)
            _block(32,  64,  16, pool=2),   # (B,  64,  ~62)
            _block(64,  128,  8, pool=2),   # (B, 128,  ~31)
            _block(128, 256,  4, pool=2),   # (B, 256,  ~15)
            _block(256, 256,  4, pool=1),   # (B, 256,  ~15)
            nn.AdaptiveAvgPool1d(1),         # (B, 256,    1)
        )

        self._rr_branch = nn.Sequential(
            nn.Linear(rr_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        self._classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 + 32, num_classes),
        )

        # Initialise RR branch with small weights so early training is dominated
        # by the signal branch (which starts with better initialisation from the
        # Conv layers) rather than noisy RR gradients.
        for m in self._rr_branch.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, signal: torch.Tensor,
                rr: torch.Tensor | None = None) -> torch.Tensor:
        sig_feat = self._signal_branch(signal).flatten(1)          # (B, 256)
        if rr is not None:
            rr_feat = self._rr_branch(rr)                          # (B, 32)
        else:
            rr_feat = torch.zeros(sig_feat.size(0), 32,
                                  device=sig_feat.device)
        return self._classifier(torch.cat([sig_feat, rr_feat], dim=1))


def build_model_1d(num_classes: int = 2,
                   window_len: int = 250,
                   rr_dim: int = 4) -> ECGNet1D:
    """Construct the dual-input 1D-CNN model."""
    return ECGNet1D(window_len=window_len, num_classes=num_classes, rr_dim=rr_dim)
