"""1D ResNet (18/34) with Squeeze-and-Excitation blocks and Monte-Carlo dropout.

Input : x         (B, 12, L)   z-scored ECG, absent leads already zeroed
        lead_mask (B, 12)      1 = lead present, 0 = absent  (inferred from x if omitted)
The mask is concatenated as 12 extra input channels, so the first conv sees 24 channels and can tell a
*missing* lead (mask 0) from a *flat* lead (mask 1, signal 0).
Output: raw logits (B, num_classes).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


class SEBlock1d(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        hidden = max(ch // reduction, 4)
        self.fc1 = nn.Linear(ch, hidden)
        self.fc2 = nn.Linear(hidden, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.unsqueeze(-1)


class BasicBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, kernel: int, dropout: float, se_reduction: int):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(cin, cout, kernel, stride, pad, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(dropout)                      # MC-dropout site
        self.conv2 = nn.Conv1d(cout, cout, kernel, 1, pad, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.se = SEBlock1d(cout, se_reduction)
        self.short: Optional[nn.Module] = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(F.relu(self.bn1(self.conv1(x))))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + (x if self.short is None else self.short(x)))


@dataclass
class ModelConfig:
    arch: str = "resnet18"
    base_width: int = 64
    dropout: float = 0.2
    se_reduction: int = 8
    num_classes: int = 23
    kernel: int = 7


_LAYERS = {"resnet18": [2, 2, 2, 2], "resnet34": [3, 4, 6, 3]}


class ECGResNet1D(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.base_width
        self.stem = nn.Sequential(
            nn.Conv1d(2 * C.NUM_LEADS, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, 2, 1),
        )
        blocks: List[nn.Module] = []
        cin = w
        for stage, n_blocks in enumerate(_LAYERS[cfg.arch]):
            cout = w * 2 ** stage
            for b in range(n_blocks):
                stride = 2 if (b == 0 and stage > 0) else 1
                blocks.append(BasicBlock1d(cin, cout, stride, cfg.kernel, cfg.dropout, cfg.se_reduction))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(2 * cin, cfg.num_classes)

    # --- split in two so Grad-CAM can grab the last feature map ---------------------------------
    def forward_features(self, x: torch.Tensor, lead_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if lead_mask is None:
            lead_mask = (x.abs().sum(dim=-1) > 0).to(x.dtype)
        lead_mask = lead_mask.to(x.dtype)
        x = x * lead_mask.unsqueeze(-1)
        m = lead_mask.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return self.blocks(self.stem(torch.cat([x, m], dim=1)))

    def classify(self, feats: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([feats.mean(dim=-1), feats.amax(dim=-1)], dim=1)
        return self.fc(self.head_drop(pooled))

    def forward(self, x: torch.Tensor, lead_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.classify(self.forward_features(x, lead_mask))


def build_model(cfg: ModelConfig) -> ECGResNet1D:
    return ECGResNet1D(cfg)


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode (BatchNorm uses running stats) but keep Dropout layers stochastic."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def save_checkpoint(path: Path, model: ECGResNet1D, classes: List[str], extra: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), model_cfg=asdict(model.cfg), classes=classes, **extra), path)


def load_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ModelConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
