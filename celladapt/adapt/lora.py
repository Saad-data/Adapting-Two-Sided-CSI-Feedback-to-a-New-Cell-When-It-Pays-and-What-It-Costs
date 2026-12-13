"""Rank-q LoRA updates on linear AE encoder/decoder (frozen base weights)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from csixenv.models.losses import nmse_loss


class LoRALinear(nn.Module):
    """y = x @ (W + B @ A).T + b  with W frozen; A,B trainable (rank q)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, q: int):
        super().__init__()
        out_f, in_f = weight.shape
        self.register_buffer("weight", weight.detach().clone())
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.detach().clone())
        # ΔW = B @ A, B: (out, q), A: (q, in)
        self.A = nn.Parameter(torch.zeros(q, in_f))
        self.B = nn.Parameter(torch.zeros(out_f, q))
        nn.init.kaiming_uniform_(self.A, a=np.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.weight + self.B @ self.A
        y = x @ W.T
        if self.bias is not None:
            y = y + self.bias
        return y

    def n_trainable(self) -> int:
        return int(self.A.numel() + self.B.numel())


class LoRACodec(nn.Module):
    """AE with frozen conv residual path + LoRA on linear encoder/decoder."""

    def __init__(self, base_model: nn.Module, q: int):
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False
        enc = self.base.encoder_fc[1]
        dec = self.base.decoder
        self.lora_enc = LoRALinear(enc.weight, enc.bias, q)
        self.lora_dec = LoRALinear(dec.weight, dec.bias, q)
        self.in_shape = self.base.in_shape

    def forward(self, x: torch.Tensor):
        h = x + self.base.encoder_conv(x)
        flat = h.reshape(len(x), -1)
        z = self.lora_enc(flat)
        xhat = self.lora_dec(z).view(-1, *self.in_shape)
        return xhat, z

    def n_trainable(self) -> int:
        return self.lora_enc.n_trainable() + self.lora_dec.n_trainable()


def train_lora_q(
    base_model: nn.Module,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    q: int,
    *,
    device: str = "cpu",
    max_epochs: int = 100,
    seed: int = 0,
    lr: float = 1e-3,
) -> tuple[LoRACodec, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LoRACodec(base_model, q).to(device)
    # epoch-0
    model.eval()
    best_state = copy.deepcopy(model.state_dict())
    if len(x_va):
        with torch.no_grad():
            xb = torch.from_numpy(x_va.astype(np.float32)).to(device)
            best_val = float(nmse_loss(model(xb)[0], xb).item())
    else:
        best_val = float("inf")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(x_tr.astype(np.float32))),
        batch_size=min(64, len(x_tr)),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    bad = 0
    history = [{"epoch": 0, "val": best_val}]
    for ep in range(1, max_epochs + 1):
        model.train()
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            nmse_loss(model(xb)[0], xb).backward()
            opt.step()
        model.eval()
        if len(x_va):
            with torch.no_grad():
                xb = torch.from_numpy(x_va.astype(np.float32)).to(device)
                val = float(nmse_loss(model(xb)[0], xb).item())
        else:
            val = float("nan")
        history.append({"epoch": ep, "val": val})
        if val < best_val - 1e-8:
            best_val = val
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 15:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_val": best_val,
        "epochs_run": len(history) - 1,
        "n_trainable": model.n_trainable(),
        "q": int(q),
    }
