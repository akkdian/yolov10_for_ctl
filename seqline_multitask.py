from __future__ import annotations

import torch
import torch.nn as nn


class AngularZHead(nn.Module):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        channels = max(8, int(hidden_dim))
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.SiLU(inplace=True),
            nn.Linear(channels, 1),
        )

    def forward(self, line_logits: torch.Tensor) -> torch.Tensor:
        features = self.encoder(line_logits)
        return self.regressor(features).squeeze(1)


class SeqLineAngularWrapper(nn.Module):
    def __init__(self, line_model: nn.Module, angular_head_dim: int = 32) -> None:
        super().__init__()
        self.line_model = line_model
        self.angular_head = AngularZHead(hidden_dim=angular_head_dim)

    def forward(self, images: torch.Tensor):
        line_logits = self.line_model(images)
        angular_z = self.angular_head(line_logits)
        return line_logits, angular_z
