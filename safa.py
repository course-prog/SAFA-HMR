# -*- coding: utf-8 -*-
"""
SAFA: Scale-Aware Frequency Attention module, SAFA 2D FFT magnitude-spectrum
regularizer (L_SAFA), and homoscedastic task-uncertainty loss weighting for
SAFA-HMR.

References:
- Frequency-domain windowed conjugate correlation adapted from FFTformer (CVPR 2023).
- Homoscedastic task-uncertainty loss weighting from Kendall et al. (CVPR 2018).
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundMaskedChannelLayerNorm(nn.Module):
    """Channel-wise LayerNorm applied strictly over valid foreground sites (M_fg == 1)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor, fg_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B_r, C, H_s, W_s), fg_mask: (B_r, 1, H_s, W_s)
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        out = (x - mean) / torch.sqrt(var + self.eps)
        out = out * self.weight + self.bias
        if fg_mask is not None:
            out = out * fg_mask
        return out


class SAFAModule(nn.Module):
    """Scale-Aware Frequency Attention (SAFA) for grouped small-person HR ROI crops.

    Implements Eqs. (6)-(8) of SAFA-HMR:
      1) Pre-mask ROI features by binary valid-foreground mask M_fg.
      2) Project to Q, K, V via 1x1 pointwise + 3x3 depthwise convolutions.
      3) Compute intra-window 2D FFT conjugate cross-correlation R over w x w windows.
      4) Apply foreground-masked channel-wise LayerNorm and modulate V.
      5) Project with 1x1 convolution and add residual connection.
    """

    def __init__(self, dim: int, attn_dim: Optional[int] = None, window_size: int = 8):
        super().__init__()
        self.dim = dim
        self.attn_dim = attn_dim if attn_dim is not None else dim
        self.window_size = window_size

        # 1x1 pointwise + 3x3 depthwise projections for Q, K, V
        self.qkv_pw = nn.Conv2d(dim, 3 * self.attn_dim, kernel_size=1, bias=True)
        self.qkv_dw = nn.Conv2d(
            3 * self.attn_dim,
            3 * self.attn_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=3 * self.attn_dim,
            bias=True,
        )
        self.norm = ForegroundMaskedChannelLayerNorm(self.attn_dim)
        self.proj_out = nn.Conv2d(self.attn_dim, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor, fg_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: ROI feature crops of shape (B_r, C, H_s, W_s), where H_s and W_s are
               multiples of self.window_size.
            fg_mask: Optional binary valid-foreground mask of shape (B_r, 1, H_s, W_s).
        Returns:
            Enhanced ROI feature crops of shape (B_r, C, H_s, W_s).
        """
        B_r, C, H_s, W_s = x.shape
        w = self.window_size
        assert H_s % w == 0 and W_s % w == 0, (
            f"ROI spatial size ({H_s}, {W_s}) must be divisible by window_size={w}"
        )

        if fg_mask is None:
            fg_mask = torch.ones((B_r, 1, H_s, W_s), dtype=x.dtype, device=x.device)
        else:
            fg_mask = fg_mask.to(dtype=x.dtype, device=x.device)

        # Pre-mask input ROI so background/padding does not leak into window spectra
        x_masked = x * fg_mask
        qkv = self.qkv_dw(self.qkv_pw(x_masked))
        q, k, v = torch.chunk(qkv, 3, dim=1)  # each: (B_r, C_a, H_s, W_s)

        # Partition Q and K into non-overlapping w x w windows
        nh, nw = H_s // w, W_s // w
        q_win = q.view(B_r, self.attn_dim, nh, w, nw, w).permute(0, 1, 2, 4, 3, 5).contiguous()
        k_win = k.view(B_r, self.attn_dim, nh, w, nw, w).permute(0, 1, 2, 4, 3, 5).contiguous()

        # Eq. (6): Intra-window 2D FFT conjugate cross-correlation (fp32 for FFT stability)
        orig_dtype = q_win.dtype
        q_fft = torch.fft.fft2(q_win.float(), dim=(-2, -1))
        k_fft = torch.fft.fft2(k_win.float(), dim=(-2, -1))
        r_win = torch.fft.ifft2(q_fft * torch.conj(k_fft), dim=(-2, -1)).real.to(orig_dtype)

        # Assemble windows back to (B_r, C_a, H_s, W_s)
        r = r_win.permute(0, 1, 2, 4, 3, 5).contiguous().view(B_r, self.attn_dim, H_s, W_s)

        # Eq. (7): Foreground-masked channel-wise LayerNorm and value modulation
        v_att = self.norm(r, fg_mask) * v * fg_mask

        # Eq. (8): 1x1 output projection and residual connection
        out = x + self.proj_out(v_att) * fg_mask
        return out


class SAFASmallTokenRefiner(nn.Module):
    """Groups variable-length small-person HR tokens (lvl0) into padded w x w-aligned
    2D ROI crops, refines them via SAFAModule, and scatters valid foreground cells back.
    """

    def __init__(self, dim: int, attn_dim: Optional[int] = None, window_size: int = 8):
        super().__init__()
        self.window_size = window_size
        self.safa = SAFAModule(dim=dim, attn_dim=attn_dim, window_size=window_size)

    def forward(
        self,
        lvl0_tokens: torch.Tensor,
        lvl0_pos_y: torch.Tensor,
        lvl0_pos_x: torch.Tensor,
        lvl0_token_lens: List[int],
    ) -> Tuple[torch.Tensor, Dict[str, List[torch.Tensor]]]:
        """
        Args:
            lvl0_tokens: Flattened HR small-person tokens across batch, shape (sum(L0), C).
            lvl0_pos_y: Integer HR grid y-coordinates, shape (sum(L0),).
            lvl0_pos_x: Integer HR grid x-coordinates, shape (sum(L0),).
            lvl0_token_lens: Number of HR small-person tokens per image in batch.
        Returns:
            enhanced_tokens: Refined tokens of shape (sum(L0), C).
            safa_aux: Dict with lists of 'pre', 'post', 'mask' tensors for L_SAFA.
        """
        if lvl0_tokens.numel() == 0:
            return lvl0_tokens, {"pre": [], "post": [], "mask": []}

        w = self.window_size
        C = lvl0_tokens.shape[-1]
        token_splits = lvl0_tokens.split(lvl0_token_lens)
        y_splits = lvl0_pos_y.split(lvl0_token_lens)
        x_splits = lvl0_pos_x.split(lvl0_token_lens)

        enhanced_splits: List[torch.Tensor] = []
        pre_crops: List[torch.Tensor] = []
        post_crops: List[torch.Tensor] = []
        fg_masks: List[torch.Tensor] = []

        for toks, ys, xs in zip(token_splits, y_splits, x_splits):
            if toks.shape[0] == 0:
                enhanced_splits.append(toks)
                continue

            y_min = int(ys.min().item())
            x_min = int(xs.min().item())
            rel_y = (ys - y_min).long()
            rel_x = (xs - x_min).long()

            raw_h = int(rel_y.max().item()) + 1
            raw_w = int(rel_x.max().item()) + 1
            H_s = int(math.ceil(raw_h / w) * w)
            W_s = int(math.ceil(raw_w / w) * w)

            grid = toks.new_zeros((1, C, H_s, W_s))
            mask = toks.new_zeros((1, 1, H_s, W_s))
            grid[0, :, rel_y, rel_x] = toks.transpose(0, 1)
            mask[0, 0, rel_y, rel_x] = 1.0

            enhanced_grid = self.safa(grid, mask)
            scattered = enhanced_grid[0, :, rel_y, rel_x].transpose(0, 1).contiguous()
            enhanced_splits.append(scattered)

            pre_crops.append(grid)
            post_crops.append(enhanced_grid)
            fg_masks.append(mask)

        enhanced_tokens = torch.cat(enhanced_splits, dim=0)
        safa_aux = {"pre": pre_crops, "post": post_crops, "mask": fg_masks}
        return enhanced_tokens, safa_aux


class SAFALoss(nn.Module):
    """Auxiliary SAFA 2D FFT magnitude-spectrum regularizer (Eq. 9).

    Penalizes drift in the magnitude spectrum |F(X_hat)| relative to the stop-gradient
    pre-SAFA HR reference |F(sg(X_hr))| while leaving the phase spectrum unconstrained.
    """

    def __init__(self):
        super().__init__()

    def forward(self, safa_aux: Dict[str, List[torch.Tensor]]) -> torch.Tensor:
        pre_list = safa_aux.get("pre", [])
        post_list = safa_aux.get("post", [])
        mask_list = safa_aux.get("mask", [])

        if len(post_list) == 0:
            return torch.tensor(0.0)

        total_loss = post_list[0].new_tensor(0.0)
        for pre, post, msk in zip(pre_list, post_list, mask_list):
            ref = (pre * msk).detach().float()
            est = (post * msk).float()
            mag_ref = torch.abs(torch.fft.fft2(ref, dim=(-2, -1)))
            mag_est = torch.abs(torch.fft.fft2(est, dim=(-2, -1)))
            total_loss = total_loss + F.l1_loss(mag_est, mag_ref, reduction="mean")

        return total_loss / len(post_list)


class HomoscedasticUncertaintyWeighting(nn.Module):
    """Homoscedastic task-uncertainty loss weighting (Eq. 11, Kendall et al., CVPR 2018).

    Balances heterogeneous multi-task objectives {map, reg, det, safa} via learnable
    log-variances eta_k = log(s_k^2):
        L = sum_k [ 0.5 * exp(-eta_k) * L_k + 0.5 * eta_k ].
    The additive barrier 0.5 * eta_k prevents weight collapse onto the smallest loss term.
    """

    def __init__(self, task_names: Tuple[str, ...] = ("map", "reg", "det", "safa")):
        super().__init__()
        self.task_names = task_names
        self.log_vars = nn.Parameter(torch.zeros(len(task_names)))

    def forward(self, task_losses: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = None
        weights_info: Dict[str, float] = {}
        for idx, name in enumerate(self.task_names):
            if name not in task_losses:
                continue
            eta = self.log_vars[idx]
            precision = 0.5 * torch.exp(-eta)
            term = precision * task_losses[name] + 0.5 * eta
            total = term if total is None else total + term
            weights_info[f"lambda_{name}"] = float(precision.detach().item())
        if total is None:
            total = self.log_vars.new_tensor(0.0)
        return total, weights_info
