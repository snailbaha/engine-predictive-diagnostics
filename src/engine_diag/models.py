"""Архитектуры: 1D-свёрточный классификатор и свёрточный автоэнкодер."""
from __future__ import annotations

import torch
from torch import nn

from .config import N_CLASSES, N_SENSORS, WINDOW


def _block(c_in: int, c_out: int, k: int, pool: bool) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv1d(c_in, c_out, k, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class FaultCNN(nn.Module):
    """Классификатор неисправностей. Вход (B, 8, 128) — нормализованные окна.

    Состоит только из Conv/BN/ReLU/Pool/Linear: эти операции сливаются при
    оптимизации графа и поддерживаются статическим квантованием INT8.
    """

    def __init__(self, channels: tuple[int, int, int] = (64, 128, 192), n_classes: int = N_CLASSES):
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            _block(N_SENSORS, c1, 5, pool=True),
            _block(c1, c2, 5, pool=True),
            _block(c2, c3, 3, pool=False),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(c3, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)).flatten(1))


BASELINE_CHANNELS = (64, 128, 192)
STUDENT_CHANNELS = (16, 32, 48)


class ConvAutoencoder(nn.Module):
    """Автоэнкодер для обнаружения аномалий: обучается только на исправных окнах."""

    def __init__(self, latent: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(N_SENSORS, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),   # 64
            nn.Conv1d(32, 48, 5, stride=2, padding=2), nn.ReLU(inplace=True),          # 32
            nn.Conv1d(48, 64, 5, stride=2, padding=2), nn.ReLU(inplace=True),          # 16
            nn.Flatten(),
            nn.Linear(64 * (WINDOW // 8), latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 64 * (WINDOW // 8)),
            nn.Unflatten(1, (64, WINDOW // 8)),
            nn.ConvTranspose1d(64, 48, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose1d(48, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, N_SENSORS, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
