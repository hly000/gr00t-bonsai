#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal standalone example of LowMemAdamW (7.06 B/param) + Zero-VRAM CpuShadowEMA.

Requires only PyTorch (plus Triton automatically on CUDA GPUs) — zero LanceDB or
Isaac-GR00T dependencies.

Usage:
    python examples/standalone_lowmem_adamw.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gr00t_bonsai import CpuShadowEMA, LowMemAdamW, triton_available


def build_toy_model(dim: int = 512, depth: int = 4) -> nn.Module:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend([nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU()])
    layers.append(nn.Linear(dim, dim))
    return nn.Sequential(*layers)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    model = build_toy_model().to(device)
    # Parameter-only bf16 casting: keep 1D/Norm weights in fp32 for numerical stability.
    for p in model.parameters():
        if p.ndim >= 2:
            p.data = p.data.to(torch.bfloat16)

    # comp_dtype="int8" stores sub-ULP bf16 rounding error in int8 with zero extra scales:
    # 2 B (bf16 weight) + 2 B (bf16 grad) + 1 B (int8 carry) + 2.06 B (8-bit SR moments) = 7.06 B/p.
    optimizer = LowMemAdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.95, 0.999),
        weight_decay=1e-5,
        comp_dtype="int8",
    )
    ema = CpuShadowEMA(model, decay=0.99, update_every=5, target_submodule=None)

    x = torch.randn(32, 512, device=device)
    target = torch.randn(32, 512, device=device)

    print(f"Device: {device} | Triton kernel active: {device.type == 'cuda' and triton_available()}")
    for step in range(1, 21):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            pred = model(x)
            loss = F.mse_loss(pred.float(), target.float())
        loss.backward()

        grad_norm, clip_scale = optimizer.clip_scale(max_norm=1.0)
        optimizer.step(grad_scale=clip_scale)
        optimizer.zero_grad(set_to_none=True)
        ema.update(step, optimizer=optimizer)

        if step in (1, 10, 20):
            n_params = sum(p.numel() for p in model.parameters())
            state_bpp = optimizer.state_bytes() / n_params
            print(
                f"step={step:2d}  loss={loss.item():.4f}  grad_norm={grad_norm:.3f}  "
                f"opt_state={state_bpp:.2f} B/param"
            )

    # Evaluate EMA shadow weights cleanly without disturbing live training weights.
    with ema.swap_into_model(), torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            ema_loss = F.mse_loss(model(x).float(), target.float())
    print(f"EMA eval loss: {ema_loss.item():.4f} (EMA updates={ema.num_updates})")


if __name__ == "__main__":
    main()
