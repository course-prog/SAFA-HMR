# -*- coding: utf-8 -*-
"""Standalone unit tests for SAFA-HMR modules (safa.py)."""

import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from safa import (  # noqa: E402
    ForegroundMaskedChannelLayerNorm,
    HomoscedasticUncertaintyWeighting,
    SAFALoss,
    SAFAModule,
    SAFASmallTokenRefiner,
)


def test_safa_module_forward_backward_and_params():
    torch.manual_seed(0)
    dim = 768
    safa = SAFAModule(dim=dim, attn_dim=dim, window_size=8)
    n_params = sum(p.numel() for p in safa.parameters())
    # Analytic count at C=768:
    # qkv_pw: 768*2304 + 2304 = 1,771,776
    # qkv_dw: 2304*9 + 2304 = 23,040
    # norm: 768*2 = 1,536
    # proj_out: 768*768 + 768 = 590,592
    # Total = 2,386,944 (~2.39M)
    assert n_params == 2386944, f"Unexpected SAFAModule param count: {n_params}"

    x = torch.randn(2, dim, 16, 16, requires_grad=True)
    fg_mask = torch.zeros(2, 1, 16, 16)
    fg_mask[:, :, 2:10, 3:11] = 1.0

    out = safa(x, fg_mask)
    assert out.shape == x.shape

    # Background sites (fg_mask == 0) must remain strictly untouched (residual = 0)
    bg_diff = ((out - x) * (1.0 - fg_mask)).abs().max().item()
    assert bg_diff == 0.0, f"Background leaked into output: max diff={bg_diff}"

    loss = out.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print(f"[PASS] SAFAModule forward/backward & fg-masking (params={n_params:,})")


def test_safa_small_token_refiner_and_safa_loss():
    torch.manual_seed(1)
    dim = 64
    refiner = SAFASmallTokenRefiner(dim=dim, attn_dim=dim, window_size=8)
    safa_loss_fn = SAFALoss()

    # Batch of 3 images: 12 tokens, 0 tokens (empty edge case), 5 tokens
    lens = [12, 0, 5]
    total_toks = sum(lens)
    tokens = torch.randn(total_toks, dim, requires_grad=True)
    pos_y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 10, 10, 11, 11, 12])
    pos_x = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8])

    enhanced, safa_aux = refiner(tokens, pos_y, pos_x, lens)
    assert enhanced.shape == tokens.shape
    assert len(safa_aux["pre"]) == 2  # image 1 had 0 tokens

    l_safa = safa_loss_fn(safa_aux)
    assert l_safa.ndim == 0 and torch.isfinite(l_safa) and l_safa.item() >= 0.0

    total = enhanced.pow(2).mean() + l_safa
    total.backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()

    # Empty batch edge case
    empty_toks = torch.empty((0, dim))
    empty_pos = torch.empty((0,), dtype=torch.long)
    out_empty, aux_empty = refiner(empty_toks, empty_pos, empty_pos, [0, 0])
    assert out_empty.shape == (0, dim)
    assert safa_loss_fn(aux_empty).item() == 0.0
    print(f"[PASS] SAFASmallTokenRefiner & SAFALoss (L_SAFA={l_safa.item():.4f})")


def test_homoscedastic_uncertainty_weighting():
    torch.manual_seed(2)
    weighter = HomoscedasticUncertaintyWeighting()
    task_losses = {
        "map": torch.tensor(1.2, requires_grad=True),
        "reg": torch.tensor(0.5, requires_grad=True),
        "det": torch.tensor(0.8, requires_grad=True),
        "safa": torch.tensor(0.05, requires_grad=True),
    }
    total_loss, weights_info = weighter(task_losses)
    assert total_loss.ndim == 0 and torch.isfinite(total_loss)
    assert set(weights_info.keys()) == {"lambda_map", "lambda_reg", "lambda_det", "lambda_safa"}

    total_loss.backward()
    assert weighter.log_vars.grad is not None and torch.isfinite(weighter.log_vars.grad).all()
    print(f"[PASS] HomoscedasticUncertaintyWeighting (total={total_loss.item():.4f}, weights={weights_info})")


if __name__ == "__main__":
    test_safa_module_forward_backward_and_params()
    test_safa_small_token_refiner_and_safa_loss()
    test_homoscedastic_uncertainty_weighting()
    print("All SAFA-HMR unit tests passed.")
