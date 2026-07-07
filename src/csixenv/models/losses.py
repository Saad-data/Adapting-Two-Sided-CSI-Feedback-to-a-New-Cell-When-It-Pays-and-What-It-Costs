from __future__ import annotations

from dataclasses import dataclass

import torch

from csixenv.precoding import t_se_mismatched
from csixenv.torch_transforms import t_inverse_to_antenna


def nmse_loss(x_hat: torch.Tensor, x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-user NMSE in the beam-DCT domain, averaged over the batch."""
    num = torch.sum((x_hat - x) ** 2, dim=(1, 2, 3))
    den = torch.sum(x ** 2, dim=(1, 2, 3)) + eps
    return torch.mean(num / den)


@dataclass
class PrecodingLossConfig:
    sigma2: float = 1e-3
    precoder: str = "zf"
    alpha_nmse: float = 0.3
    nsc: int = 256
    nt: int = 64
    panel: tuple[int, int] = (8, 8)
    k_dct: int = 64
    subcarrier_subsample: int = 16
    train_rms: float = 1.0


def precoding_aware_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    H_true: torch.Tensor,
    beam_indices: torch.Tensor,
    user_scale: torch.Tensor,
    cfg: PrecodingLossConfig,
    sc_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Blended objective: alpha * NMSE - (1 - alpha) * mean SE surrogate.

    Reconstructs antenna-domain CSI from x_hat via the differentiable inverse
    chain, builds the precoder from the reconstruction, and scores SE on the
    true channel.  Pass fixed ``sc_indices`` for a full-band aligned run;
    otherwise a random subset of size ``subcarrier_subsample`` is drawn each step.
    """
    nmse = nmse_loss(x_hat, x)

    x_hat_phys = x_hat * cfg.train_rms
    h_hat = t_inverse_to_antenna(
        x_hat_phys,
        beam_indices,
        nsc=cfg.nsc,
        nt=cfg.nt,
        panel=cfg.panel,
        k_dct=cfg.k_dct,
        user_scale=user_scale,
    )

    if sc_indices is None:
        k = min(int(cfg.subcarrier_subsample), int(cfg.nsc))
        if k >= cfg.nsc:
            sc_indices = torch.arange(cfg.nsc, device=x.device)
        else:
            sc_indices = torch.randperm(cfg.nsc, device=x.device)[:k]
    h_hat_sub = h_hat[:, :, sc_indices]
    h_true_sub = H_true[:, :, sc_indices]

    se = t_se_mismatched(h_true_sub, h_hat_sub, cfg.sigma2, cfg.precoder).mean()
    loss = cfg.alpha_nmse * nmse - (1.0 - cfg.alpha_nmse) * se
    return loss, {"nmse": nmse.detach(), "se": se.detach(), "loss": loss.detach()}
