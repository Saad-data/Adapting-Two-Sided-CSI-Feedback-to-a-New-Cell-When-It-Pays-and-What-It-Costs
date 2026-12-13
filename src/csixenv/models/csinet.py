"""CsiNet-style nonlinear codec on beam–DCT inputs (Step 5.1)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RefineNet(nn.Module):
    def __init__(self, channels: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 8, 3, padding=1),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(16, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CsiNet(nn.Module):
    """Encoder: 3×3 convs + BN + LeakyReLU + dense to r; decoder: dense + 2 RefineNets."""

    def __init__(self, latent_dim: int = 128, in_shape: tuple[int, int, int] = (2, 32, 64)):
        super().__init__()
        c, nb, k = in_shape
        self.in_shape = in_shape
        self.latent_dim = latent_dim
        self.flat_dim = c * nb * k
        self.encoder = nn.Sequential(
            nn.Conv2d(c, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv2d(8, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Flatten(),
            nn.Linear(4 * nb * k, latent_dim),
        )
        self.decoder_fc = nn.Linear(latent_dim, self.flat_dim)
        self.refine1 = RefineNet(c)
        self.refine2 = RefineNet(c)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.decoder_fc(z).view(-1, *self.in_shape)
        x = self.refine1(x)
        x = self.refine2(x)
        return x

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decode(z), z
