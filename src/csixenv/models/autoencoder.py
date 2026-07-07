from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CSIAutoencoder(nn.Module):
    """Per-user CsiNet-style autoencoder with PCA-planted linear bottleneck.

    Encoder: x + conv(x) with zero-init on the last conv (residual path starts
    disabled), then Linear(4096, r).  Decoder: single Linear(r, 4096).
    No dropout on the compression path.  At t=0 with PCA init the model equals
    rank-r PCA exactly; conv layers are the only nonlinearity.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        in_shape: tuple[int, int, int] = (2, 32, 64),
    ):
        super().__init__()
        c_in, nb, k = in_shape
        self.in_shape = in_shape
        self.latent_dim = latent_dim
        self.flat_dim = c_in * nb * k

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(c_in, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, c_in, kernel_size=3, padding=1),
        )
        self.encoder_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, latent_dim),
        )
        self.decoder = nn.Linear(latent_dim, self.flat_dim)
        self.zero_init_residual_conv()

    def zero_init_residual_conv(self) -> None:
        last = self.encoder_conv[-1]
        assert isinstance(last, nn.Conv2d)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def init_from_pca(self, mu: np.ndarray, components: np.ndarray) -> None:
        """Plant encoder/decoder weights so the model equals PCA at conv=0."""
        p = torch.from_numpy(components.astype(np.float32))  # [r, D]
        mu_t = torch.from_numpy(mu.astype(np.float32))  # [D]
        enc = self.encoder_fc[1]
        assert isinstance(enc, nn.Linear)
        with torch.no_grad():
            enc.weight.copy_(p)
            enc.bias.copy_(-p @ mu_t)
            self.decoder.weight.copy_(p.T)
            self.decoder.bias.copy_(mu_t)
        self.zero_init_residual_conv()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder_fc(x + self.encoder_conv(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).view(-1, *self.in_shape)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decode(z), z

    def encoder_feature_std(self, x: torch.Tensor) -> float:
        with torch.no_grad():
            feats = x + self.encoder_conv(x)
        return float(feats.std().cpu())

    @property
    def linear_parameters(self):
        return list(self.encoder_fc.parameters()) + list(self.decoder.parameters())

    @property
    def conv_parameters(self):
        return list(self.encoder_conv.parameters())
