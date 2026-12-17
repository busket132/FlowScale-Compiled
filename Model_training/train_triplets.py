#!/usr/bin/env python3
"""Lightweight Flow+Occlusion Mask interpolator training for FlowScale (triplet dataset).

Optimized for RTX 3070:
  - F.grid_sample during training (zero GatherElements overhead) + GatherElements on ONNX export
  - uint8 -> GPU transfer (4x less PCIe/pin_memory traffic, BGR->RGB & /255 on GPU)
  - Zero per-step CPU-GPU sync (GPU loss accumulation)
  - Optional --cache-ssd: one-time pack of PNG triplets into a single uint8 memmap (~10.4 GB for 5k clips)
  - cudnn.benchmark = True

Supports:
  --scales 4 (default): 1/8 (dilated DWConv) -> 1/4 -> 1/2 -> 1/1 (~60-80 px receptive field)
  --scales 3:           1/4 -> 1/2 -> 1/1 (~20 px receptive field)

Usage:
    python train_triplets.py --data ".\\dataset_triplets" --epochs 40 --bs 32 --lr 6e-4 --crop 256 --cache-ssd
    python train_triplets.py --export-only --ckpt runs/flowmask/best.pt --onnx runs/flowmask/neural_fg.onnx
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

# Limit BLAS/OMP thread pools on Windows before importing numpy/cv2/torch to prevent
# OpenBLAS 'Memory allocation still failed after 10 retries' under large SSD memmaps.
for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_GRID_CACHE: dict[tuple[int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (h, w, str(device), dtype)
    cached = _GRID_CACHE.get(key)
    if cached is None:
        gy, gx = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype),
            torch.arange(w, device=device, dtype=dtype),
            indexing="ij",
        )
        cached = (gx.unsqueeze(0), gy.unsqueeze(0))
        _GRID_CACHE[key] = cached
    return cached


def warp(x: torch.Tensor, flow: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
    """Fast native grid_sample during training; GatherElements for DirectML-safe ONNX export."""
    b, c, h, w = x.shape
    # Keep pixel centers in FP32 even under autocast at 864p and above.
    flow = flow.float()
    gx, gy = _get_grid(h, w, x.device, flow.dtype)

    if not onnx_safe:
        nx = (gx + flow[:, 0]) * (2.0 / max(1, w - 1)) - 1.0
        ny = (gy + flow[:, 1]) * (2.0 / max(1, h - 1)) - 1.0
        grid = torch.stack((nx, ny), dim=-1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

    px = (gx + flow[:, 0]).clamp(0.0, float(w - 1))
    py = (gy + flow[:, 1]).clamp(0.0, float(h - 1))

    x0 = px.floor().long()
    y0 = py.floor().long()
    x1 = (x0 + 1).clamp(max=w - 1)
    y1 = (y0 + 1).clamp(max=h - 1)

    wx = (px - x0.to(px.dtype)).unsqueeze(1)
    wy = (py - y0.to(py.dtype)).unsqueeze(1)

    x_flat = x.reshape(b, c, h * w)

    def sample(yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
        idx = (yy * w + xx).reshape(b, 1, h * w).expand(b, c, h * w)
        return torch.gather(x_flat, 2, idx).reshape(b, c, h, w)

    v00 = sample(y0, x0)
    v01 = sample(y0, x1)
    v10 = sample(y1, x0)
    v11 = sample(y1, x1)
    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cmid: int, cout: int, dw_dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cmid, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(cmid, cmid, 3, padding=dw_dilation, dilation=dw_dilation, groups=cmid),
            nn.Conv2d(cmid, cmid, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(cmid, cout, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlowMaskLite(nn.Module):
    """Fast multi-scale bidirectional flow + occlusion mask network for iGPU/HLSL & ONNX."""

    def __init__(self, base_ch: int = 16, scales: int = 5, b2_mid: int = 16):
        super().__init__()
        self.scales = scales
        self.onnx_export = False
        if scales == 5:
            self.b16 = ConvBlock(10, base_ch, 5, dw_dilation=2)
            self.b8 = ConvBlock(18, base_ch, 5, dw_dilation=2)
            self.b4 = ConvBlock(18, base_ch, 5)
        elif scales == 4:
            self.b8 = ConvBlock(10, base_ch, 5, dw_dilation=2)
            self.b4 = ConvBlock(18, base_ch, 5)
        else:
            self.b4 = ConvBlock(10, base_ch, 5)
        self.b2 = ConvBlock(18, b2_mid, 5)
        self.refine = ConvBlock(12, base_ch, 4)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False):
        b, _, h, w = prev.shape
        a4 = F.avg_pool2d(prev, 4)
        b4 = F.avg_pool2d(cur, 4)

        if self.scales == 5:
            a16 = F.avg_pool2d(prev, 16)
            b16 = F.avg_pool2d(cur, 16)
            t_map16 = t.view(b, 1, 1, 1).expand(b, 1, a16.shape[2], a16.shape[3])
            p16 = self.b16(torch.cat([a16, b16, (a16 - b16).abs(), t_map16], dim=1))

            a8 = F.avg_pool2d(prev, 8)
            b8 = F.avg_pool2d(cur, 8)
            p8_up = F.interpolate(p16, size=a8.shape[-2:], mode="bilinear", align_corners=False)
            f01_8 = p8_up[:, 0:2] * 2.0
            f10_8 = p8_up[:, 2:4] * 2.0
            w_a8 = warp(a8, f01_8, self.onnx_export)
            w_b8 = warp(b8, f10_8, self.onnx_export)
            t_map8 = t.view(b, 1, 1, 1).expand(b, 1, a8.shape[2], a8.shape[3])
            d8 = self.b8(torch.cat([a8, b8, w_a8, w_b8, f01_8, f10_8, p8_up[:, 4:5], t_map8], dim=1))
            p8 = torch.cat([f01_8 + d8[:, 0:2], f10_8 + d8[:, 2:4], p8_up[:, 4:5] + d8[:, 4:5]], dim=1)

            p4_up = F.interpolate(p8, size=a4.shape[-2:], mode="bilinear", align_corners=False)
            f01_4 = p4_up[:, 0:2] * 2.0
            f10_4 = p4_up[:, 2:4] * 2.0
            w_a4 = warp(a4, f01_4, self.onnx_export)
            w_b4 = warp(b4, f10_4, self.onnx_export)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            d4 = self.b4(torch.cat([a4, b4, w_a4, w_b4, f01_4, f10_4, p4_up[:, 4:5], t_map4], dim=1))
            p4 = torch.cat([f01_4 + d4[:, 0:2], f10_4 + d4[:, 2:4], p4_up[:, 4:5] + d4[:, 4:5]], dim=1)
        elif self.scales == 4:
            a8 = F.avg_pool2d(prev, 8)
            b8 = F.avg_pool2d(cur, 8)
            t_map8 = t.view(b, 1, 1, 1).expand(b, 1, a8.shape[2], a8.shape[3])
            p8 = self.b8(torch.cat([a8, b8, (a8 - b8).abs(), t_map8], dim=1))

            p4_up = F.interpolate(p8, size=a4.shape[-2:], mode="bilinear", align_corners=False)
            f01_4 = p4_up[:, 0:2] * 2.0
            f10_4 = p4_up[:, 2:4] * 2.0
            w_a4 = warp(a4, f01_4, self.onnx_export)
            w_b4 = warp(b4, f10_4, self.onnx_export)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            d4 = self.b4(torch.cat([a4, b4, w_a4, w_b4, f01_4, f10_4, p4_up[:, 4:5], t_map4], dim=1))
            p4 = torch.cat([f01_4 + d4[:, 0:2], f10_4 + d4[:, 2:4], p4_up[:, 4:5] + d4[:, 4:5]], dim=1)
        else:
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            p4 = self.b4(torch.cat([a4, b4, (a4 - b4).abs(), t_map4], dim=1))

        a2 = F.avg_pool2d(prev, 2)
        b2 = F.avg_pool2d(cur, 2)
        p2_up = F.interpolate(p4, size=a2.shape[-2:], mode="bilinear", align_corners=False)
        f01_2 = p2_up[:, 0:2] * 2.0
        f10_2 = p2_up[:, 2:4] * 2.0
        w_a2 = warp(a2, f01_2, self.onnx_export)
        w_b2 = warp(b2, f10_2, self.onnx_export)
        t_map2 = t.view(b, 1, 1, 1).expand(b, 1, a2.shape[2], a2.shape[3])
        d2 = self.b2(torch.cat([a2, b2, w_a2, w_b2, f01_2, f10_2, p2_up[:, 4:5], t_map2], dim=1))
        f01_2 = f01_2 + d2[:, 0:2]
        f10_2 = f10_2 + d2[:, 2:4]
        mask_2 = p2_up[:, 4:5] + d2[:, 4:5]

        f01 = F.interpolate(f01_2, size=(h, w), mode="bilinear", align_corners=False) * 2.0
        f10 = F.interpolate(f10_2, size=(h, w), mode="bilinear", align_corners=False) * 2.0
        mask_logit = F.interpolate(mask_2, size=(h, w), mode="bilinear", align_corners=False)

        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)
        t_map = t.view(b, 1, 1, 1).expand(b, 1, h, w)
        ref = self.refine(torch.cat([w_a, w_b, f01, f10, torch.sigmoid(mask_logit), t_map], dim=1))
        logit = mask_logit + ref[:, 0:1]
        out = torch.where(logit >= 0.0, w_a, w_b)
        if return_aux == "visibility":
            return out, f01, f10, w_a, w_b, logit
        if return_aux:
            return out, f01, f10
        return out



class FeatureEncoder(nn.Module):
    """Shared 2-layer L2-normalized Siamese encoder for local cost-volume correlation."""

    def __init__(self, out_ch: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, out_ch, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net(x)
        return f * torch.rsqrt((f * f).sum(dim=1, keepdim=True) + 1e-4)


def local_corr(fa: torch.Tensor, fb: torch.Tensor, dil: int = 1) -> torch.Tensor:
    """3x3 local dot-product correlation between normalized features fa and fb (9 channels)."""
    b, c, h, w = fa.shape
    fb_pad = F.pad(fb, (dil, dil, dil, dil), mode="replicate")
    out = []
    for dy in range(3):
        y0 = dy * dil
        for dx in range(3):
            x0 = dx * dil
            patch = fb_pad[:, :, y0:y0 + h, x0:x0 + w]
            out.append((fa * patch).sum(dim=1, keepdim=True))
    return torch.cat(out, dim=1)


def local_corr_warped(
    fa: torch.Tensor,
    fb: torch.Tensor,
    f01: torch.Tensor,
    f10: torch.Tensor,
    onnx_export: bool = False,
) -> torch.Tensor:
    """3x3 local correlation matching neural_flow.hlsl mode 10:
    samples fb at uv + (f10(p) + (dx, dy)) * dstTexel so every neighbor uses center flow f10(p)."""
    w_fa = warp(fa, f01, onnx_export)
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                w_fb = warp(fb, f10, onnx_export)
            else:
                off = f10.new_tensor([float(dx), float(dy)]).view(1, 2, 1, 1)
                w_fb = warp(fb, f10 + off, onnx_export)
            out.append((w_fa * w_fb).sum(dim=1, keepdim=True))
    return torch.cat(out, dim=1)


def flow_upsample_ratio(p: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Upsample prior [f01, f10, mask] to target_hw and scale flow by exact dst/src ratio."""
    sh, sw = p.shape[2], p.shape[3]
    th, tw = target_hw
    p_up = F.interpolate(p.float(), size=(th, tw), mode="bilinear", align_corners=False)
    rx = float(tw) / float(max(1, sw))
    ry = float(th) / float(max(1, sh))
    f01 = torch.stack([p_up[:, 0] * rx, p_up[:, 1] * ry], dim=1)
    f10 = torch.stack([p_up[:, 2] * rx, p_up[:, 3] * ry], dim=1)
    return torch.cat([f01, f10, p_up[:, 4:5]], dim=1)


class FlowCorrLite(nn.Module):
    """Siamese Feature + Local Cost-Volume Correlation + Multi-Scale Flow network (LSFG-inspired)."""

    def __init__(self, base_ch: int = 16, scales: int = 5, b2_mid: int = 16):
        super().__init__()
        self.scales = scales
        self.onnx_export = False
        self.enc = FeatureEncoder(8)
        if scales == 6:
            self.b32 = ConvBlock(28, base_ch, 5, dw_dilation=2)
            self.b16 = ConvBlock(27, base_ch, 5, dw_dilation=2)
            self.b8 = ConvBlock(27, base_ch, 5, dw_dilation=2)
            self.b4 = ConvBlock(27, base_ch, 5)
        elif scales == 5:
            self.b16 = ConvBlock(28, base_ch, 5, dw_dilation=2)
            self.b8 = ConvBlock(27, base_ch, 5, dw_dilation=2)
            self.b4 = ConvBlock(27, base_ch, 5)
        elif scales == 4:
            self.b8 = ConvBlock(28, base_ch, 5, dw_dilation=2)
            self.b4 = ConvBlock(27, base_ch, 5)
        else:
            self.b4 = ConvBlock(28, base_ch, 5)
        self.b2 = ConvBlock(18, b2_mid, 5)
        self.refine = ConvBlock(12, base_ch, 4)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False):
        b, _, h, w = prev.shape
        a4 = F.avg_pool2d(prev, 4)
        b4 = F.avg_pool2d(cur, 4)

        if self.scales >= 5:
            a16 = F.avg_pool2d(prev, 16)
            b16 = F.avg_pool2d(cur, 16)
            fa16, fb16 = self.enc(a16), self.enc(b16)
            t_map16 = t.view(b, 1, 1, 1).expand(b, 1, a16.shape[2], a16.shape[3])
            if self.scales == 6:
                a32 = F.avg_pool2d(prev, 32)
                b32 = F.avg_pool2d(cur, 32)
                fa32, fb32 = self.enc(a32), self.enc(b32)
                t_map32 = t.view(b, 1, 1, 1).expand(b, 1, a32.shape[2], a32.shape[3])
                p32 = self.b32(torch.cat([
                    a32, b32, (a32 - b32).abs(), t_map32,
                    local_corr(fa32, fb32, 1), local_corr(fa32, fb32, 2),
                ], dim=1))
                p16_up = F.interpolate(p32, size=a16.shape[-2:], mode="bilinear", align_corners=False)
                f01_16 = p16_up[:, 0:2] * 2.0
                f10_16 = p16_up[:, 2:4] * 2.0
                w_a16 = warp(a16, f01_16, self.onnx_export)
                w_b16 = warp(b16, f10_16, self.onnx_export)
                w_fa16 = warp(fa16, f01_16, self.onnx_export)
                w_fb16 = warp(fb16, f10_16, self.onnx_export)
                d16 = self.b16(torch.cat([
                    a16, b16, w_a16, w_b16, f01_16, f10_16, p16_up[:, 4:5], t_map16,
                    local_corr(w_fa16, w_fb16, 1),
                ], dim=1))
                p16 = torch.cat([f01_16 + d16[:, 0:2], f10_16 + d16[:, 2:4], p16_up[:, 4:5] + d16[:, 4:5]], dim=1)
            else:
                p16 = self.b16(torch.cat([
                    a16, b16, (a16 - b16).abs(), t_map16,
                    local_corr(fa16, fb16, 1), local_corr(fa16, fb16, 2),
                ], dim=1))

            a8 = F.avg_pool2d(prev, 8)
            b8 = F.avg_pool2d(cur, 8)
            fa8, fb8 = self.enc(a8), self.enc(b8)
            p8_up = F.interpolate(p16, size=a8.shape[-2:], mode="bilinear", align_corners=False)
            f01_8 = p8_up[:, 0:2] * 2.0
            f10_8 = p8_up[:, 2:4] * 2.0
            w_a8 = warp(a8, f01_8, self.onnx_export)
            w_b8 = warp(b8, f10_8, self.onnx_export)
            w_fa8 = warp(fa8, f01_8, self.onnx_export)
            w_fb8 = warp(fb8, f10_8, self.onnx_export)
            t_map8 = t.view(b, 1, 1, 1).expand(b, 1, a8.shape[2], a8.shape[3])
            d8 = self.b8(torch.cat([
                a8, b8, w_a8, w_b8, f01_8, f10_8, p8_up[:, 4:5], t_map8,
                local_corr(w_fa8, w_fb8, 1),
            ], dim=1))
            p8 = torch.cat([f01_8 + d8[:, 0:2], f10_8 + d8[:, 2:4], p8_up[:, 4:5] + d8[:, 4:5]], dim=1)

            fa4, fb4 = self.enc(a4), self.enc(b4)
            p4_up = F.interpolate(p8, size=a4.shape[-2:], mode="bilinear", align_corners=False)
            f01_4 = p4_up[:, 0:2] * 2.0
            f10_4 = p4_up[:, 2:4] * 2.0
            w_a4 = warp(a4, f01_4, self.onnx_export)
            w_b4 = warp(b4, f10_4, self.onnx_export)
            w_fa4 = warp(fa4, f01_4, self.onnx_export)
            w_fb4 = warp(fb4, f10_4, self.onnx_export)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            d4 = self.b4(torch.cat([
                a4, b4, w_a4, w_b4, f01_4, f10_4, p4_up[:, 4:5], t_map4,
                local_corr(w_fa4, w_fb4, 1),
            ], dim=1))
            p4 = torch.cat([f01_4 + d4[:, 0:2], f10_4 + d4[:, 2:4], p4_up[:, 4:5] + d4[:, 4:5]], dim=1)
        elif self.scales == 4:
            a8 = F.avg_pool2d(prev, 8)
            b8 = F.avg_pool2d(cur, 8)
            fa8, fb8 = self.enc(a8), self.enc(b8)
            t_map8 = t.view(b, 1, 1, 1).expand(b, 1, a8.shape[2], a8.shape[3])
            p8 = self.b8(torch.cat([
                a8, b8, (a8 - b8).abs(), t_map8,
                local_corr(fa8, fb8, 1), local_corr(fa8, fb8, 2),
            ], dim=1))

            fa4, fb4 = self.enc(a4), self.enc(b4)
            p4_up = F.interpolate(p8, size=a4.shape[-2:], mode="bilinear", align_corners=False)
            f01_4 = p4_up[:, 0:2] * 2.0
            f10_4 = p4_up[:, 2:4] * 2.0
            w_a4 = warp(a4, f01_4, self.onnx_export)
            w_b4 = warp(b4, f10_4, self.onnx_export)
            w_fa4 = warp(fa4, f01_4, self.onnx_export)
            w_fb4 = warp(fb4, f10_4, self.onnx_export)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            d4 = self.b4(torch.cat([
                a4, b4, w_a4, w_b4, f01_4, f10_4, p4_up[:, 4:5], t_map4,
                local_corr(w_fa4, w_fb4, 1),
            ], dim=1))
            p4 = torch.cat([f01_4 + d4[:, 0:2], f10_4 + d4[:, 2:4], p4_up[:, 4:5] + d4[:, 4:5]], dim=1)
        else:
            fa4, fb4 = self.enc(a4), self.enc(b4)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            p4 = self.b4(torch.cat([
                a4, b4, (a4 - b4).abs(), t_map4,
                local_corr(fa4, fb4, 1), local_corr(fa4, fb4, 2),
            ], dim=1))

        a2 = F.avg_pool2d(prev, 2)
        b2 = F.avg_pool2d(cur, 2)
        p2_up = F.interpolate(p4, size=a2.shape[-2:], mode="bilinear", align_corners=False)
        f01_2 = p2_up[:, 0:2] * 2.0
        f10_2 = p2_up[:, 2:4] * 2.0
        w_a2 = warp(a2, f01_2, self.onnx_export)
        w_b2 = warp(b2, f10_2, self.onnx_export)
        t_map2 = t.view(b, 1, 1, 1).expand(b, 1, a2.shape[2], a2.shape[3])
        d2 = self.b2(torch.cat([a2, b2, w_a2, w_b2, f01_2, f10_2, p2_up[:, 4:5], t_map2], dim=1))
        f01_2 = f01_2 + d2[:, 0:2]
        f10_2 = f10_2 + d2[:, 2:4]
        mask_2 = p2_up[:, 4:5] + d2[:, 4:5]

        f01 = F.interpolate(f01_2, size=(h, w), mode="bilinear", align_corners=False) * 2.0
        f10 = F.interpolate(f10_2, size=(h, w), mode="bilinear", align_corners=False) * 2.0
        mask_logit = F.interpolate(mask_2, size=(h, w), mode="bilinear", align_corners=False)

        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)
        t_map = t.view(b, 1, 1, 1).expand(b, 1, h, w)
        ref = self.refine(torch.cat([w_a, w_b, f01, f10, torch.sigmoid(mask_logit), t_map], dim=1))
        logit = mask_logit + ref[:, 0:1]
        out = torch.where(logit >= 0.0, w_a, w_b)
        if return_aux == "visibility":
            return out, f01, f10, w_a, w_b, logit
        if return_aux:
            return out, f01, f10
        return out




def smoothstep_t(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class FlowCorrSynth(FlowCorrLite):
    """FlowCorrLite + wide-search b32 (dil=1,2,4,8 -> 46ch, FSNW v6) + native 1/4-res SynthesisHead.
    Uses cascading 2x2 avg_pool2d RGB pyramid and warped local_corr matching neural_flow.hlsl 1:1.
    """

    def __init__(self, base_ch: int = 16, scales: int = 6, b2_mid: int = 8, b32_in_ch: int = 46):
        super().__init__(base_ch=base_ch, scales=scales, b2_mid=b2_mid)
        self.b32_in_ch = int(b32_in_ch if scales == 6 else 28)
        if scales == 6 and self.b32_in_ch != 28:
            self.b32 = ConvBlock(self.b32_in_ch, base_ch, 5, dw_dilation=2)
        self.synth = ConvBlock(24, base_ch, 4)
        nn.init.zeros_(self.synth.net[5].weight)
        nn.init.zeros_(self.synth.net[5].bias)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False, return_coarse: bool = False):
        b, _, h, w = prev.shape
        # Cascading 2x2 avg_pool2d RGB pyramid (matches HLSL cached RGB pyramid 1:1)
        p32 = None
        a2 = F.avg_pool2d(prev, 2)
        b2 = F.avg_pool2d(cur, 2)
        a4 = F.avg_pool2d(a2, 2)
        b4 = F.avg_pool2d(b2, 2)

        if self.scales >= 5:
            a8 = F.avg_pool2d(a4, 2)
            b8 = F.avg_pool2d(b4, 2)
            a16 = F.avg_pool2d(a8, 2)
            b16 = F.avg_pool2d(b8, 2)
            fa16, fb16 = self.enc(a16), self.enc(b16)
            t_map16 = t.view(b, 1, 1, 1).expand(b, 1, a16.shape[2], a16.shape[3])

            if self.scales == 6:
                a32 = F.avg_pool2d(a16, 2)
                b32 = F.avg_pool2d(b16, 2)
                fa32, fb32 = self.enc(a32), self.enc(b32)
                t_map32 = t.view(b, 1, 1, 1).expand(b, 1, a32.shape[2], a32.shape[3])
                b32_in = [
                    a32, b32, (a32 - b32).abs(), t_map32,
                    local_corr(fa32, fb32, 1), local_corr(fa32, fb32, 2),
                ]
                if self.b32_in_ch >= 37:
                    b32_in.append(local_corr(fa32, fb32, 4))
                if self.b32_in_ch >= 46:
                    b32_in.append(local_corr(fa32, fb32, 8))
                p32 = self.b32(torch.cat(b32_in, dim=1))

                p16_up = flow_upsample_ratio(p32, a16.shape[-2:])
                f01_16, f10_16 = p16_up[:, 0:2], p16_up[:, 2:4]
                w_a16 = warp(a16, f01_16, self.onnx_export)
                w_b16 = warp(b16, f10_16, self.onnx_export)
                d16 = self.b16(torch.cat([
                    a16, b16, w_a16, w_b16, f01_16, f10_16, p16_up[:, 4:5], t_map16,
                    local_corr_warped(fa16, fb16, f01_16, f10_16, self.onnx_export),
                ], dim=1))
                p16 = torch.cat([f01_16 + d16[:, 0:2], f10_16 + d16[:, 2:4], p16_up[:, 4:5] + d16[:, 4:5]], dim=1)
            else:
                p16 = self.b16(torch.cat([
                    a16, b16, (a16 - b16).abs(), t_map16,
                    local_corr(fa16, fb16, 1), local_corr(fa16, fb16, 2),
                ], dim=1))

            fa8, fb8 = self.enc(a8), self.enc(b8)
            p8_up = flow_upsample_ratio(p16, a8.shape[-2:])
            f01_8, f10_8 = p8_up[:, 0:2], p8_up[:, 2:4]
            w_a8 = warp(a8, f01_8, self.onnx_export)
            w_b8 = warp(b8, f10_8, self.onnx_export)
            t_map8 = t.view(b, 1, 1, 1).expand(b, 1, a8.shape[2], a8.shape[3])
            d8 = self.b8(torch.cat([
                a8, b8, w_a8, w_b8, f01_8, f10_8, p8_up[:, 4:5], t_map8,
                local_corr_warped(fa8, fb8, f01_8, f10_8, self.onnx_export),
            ], dim=1))
            p8 = torch.cat([f01_8 + d8[:, 0:2], f10_8 + d8[:, 2:4], p8_up[:, 4:5] + d8[:, 4:5]], dim=1)

            fa4, fb4 = self.enc(a4), self.enc(b4)
            p4_up = flow_upsample_ratio(p8, a4.shape[-2:])
            f01_4, f10_4 = p4_up[:, 0:2], p4_up[:, 2:4]
            w_a4 = warp(a4, f01_4, self.onnx_export)
            w_b4 = warp(b4, f10_4, self.onnx_export)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            d4 = self.b4(torch.cat([
                a4, b4, w_a4, w_b4, f01_4, f10_4, p4_up[:, 4:5], t_map4,
                local_corr_warped(fa4, fb4, f01_4, f10_4, self.onnx_export),
            ], dim=1))
            p4 = torch.cat([f01_4 + d4[:, 0:2], f10_4 + d4[:, 2:4], p4_up[:, 4:5] + d4[:, 4:5]], dim=1)
        elif self.scales == 4:
            a8 = F.avg_pool2d(a4, 2)
            b8 = F.avg_pool2d(b4, 2)
            fa8, fb8 = self.enc(a8), self.enc(b8)
            t_map8 = t.view(b, 1, 1, 1).expand(b, 1, a8.shape[2], a8.shape[3])
            p8 = self.b8(torch.cat([
                a8, b8, (a8 - b8).abs(), t_map8,
                local_corr(fa8, fb8, 1), local_corr(fa8, fb8, 2),
            ], dim=1))
            fa4, fb4 = self.enc(a4), self.enc(b4)
            p4_up = flow_upsample_ratio(p8, a4.shape[-2:])
            f01_4, f10_4 = p4_up[:, 0:2], p4_up[:, 2:4]
            w_a4 = warp(a4, f01_4, self.onnx_export)
            w_b4 = warp(b4, f10_4, self.onnx_export)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            d4 = self.b4(torch.cat([
                a4, b4, w_a4, w_b4, f01_4, f10_4, p4_up[:, 4:5], t_map4,
                local_corr_warped(fa4, fb4, f01_4, f10_4, self.onnx_export),
            ], dim=1))
            p4 = torch.cat([f01_4 + d4[:, 0:2], f10_4 + d4[:, 2:4], p4_up[:, 4:5] + d4[:, 4:5]], dim=1)
        else:
            fa4, fb4 = self.enc(a4), self.enc(b4)
            t_map4 = t.view(b, 1, 1, 1).expand(b, 1, a4.shape[2], a4.shape[3])
            p4 = self.b4(torch.cat([
                a4, b4, (a4 - b4).abs(), t_map4,
                local_corr(fa4, fb4, 1), local_corr(fa4, fb4, 2),
            ], dim=1))

        p2_up = flow_upsample_ratio(p4, a2.shape[-2:])
        f01_2, f10_2 = p2_up[:, 0:2], p2_up[:, 2:4]
        w_a2_p = warp(a2, f01_2, self.onnx_export)
        w_b2_p = warp(b2, f10_2, self.onnx_export)
        t_map2 = t.view(b, 1, 1, 1).expand(b, 1, a2.shape[2], a2.shape[3])
        d2 = self.b2(torch.cat([a2, b2, w_a2_p, w_b2_p, f01_2, f10_2, p2_up[:, 4:5], t_map2], dim=1))
        f01_2 = f01_2 + d2[:, 0:2]
        f10_2 = f10_2 + d2[:, 2:4]
        mask_2 = p2_up[:, 4:5] + d2[:, 4:5]

        # SynthesisHead natively at 1/4 res reusing fa4/fb4 (exact parity with neural_flow.hlsl mode 12 & 13)
        rx4 = float(a4.shape[3]) / float(max(1, a2.shape[3]))
        ry4 = float(a4.shape[2]) / float(max(1, a2.shape[2]))
        f01_s4 = F.interpolate(f01_2, size=a4.shape[-2:], mode="bilinear", align_corners=False)
        f10_s4 = F.interpolate(f10_2, size=a4.shape[-2:], mode="bilinear", align_corners=False)
        f01_s4 = torch.stack([f01_s4[:, 0] * rx4, f01_s4[:, 1] * ry4], dim=1)
        f10_s4 = torch.stack([f10_s4[:, 0] * rx4, f10_s4[:, 1] * ry4], dim=1)
        mask_s4 = F.interpolate(mask_2, size=a4.shape[-2:], mode="bilinear", align_corners=False)
        w_a4_s = warp(a4, f01_s4, self.onnx_export)
        w_b4_s = warp(b4, f10_s4, self.onnx_export)
        w_fa4_s = warp(fa4, f01_s4, self.onnx_export)
        w_fb4_s = warp(fb4, f10_s4, self.onnx_export)
        err4 = (w_a4_s - w_b4_s).abs().mean(dim=1, keepdim=True)
        occ4 = smoothstep_t(0.03, 0.14, err4)
        syn4 = self.synth(torch.cat([w_a4_s, w_b4_s, w_fa4_s, w_fb4_s, torch.sigmoid(mask_s4), occ4], dim=1))
        # Binary layout keeps four head outputs. Runtime consumes the visibility logit only.
        syn_logit2 = mask_2 + F.interpolate(syn4[:, :1].float(), size=a2.shape[-2:],
                                            mode="bilinear", align_corners=False)
        rx_f = float(w) / float(max(1, a2.shape[3]))
        ry_f = float(h) / float(max(1, a2.shape[2]))
        f01_up = F.interpolate(f01_2, size=(h, w), mode="bilinear", align_corners=False)
        f10_up = F.interpolate(f10_2, size=(h, w), mode="bilinear", align_corners=False)
        f01 = torch.stack([f01_up[:, 0] * rx_f, f01_up[:, 1] * ry_f], dim=1)
        f10 = torch.stack([f10_up[:, 0] * rx_f, f10_up[:, 1] * ry_f], dim=1)
        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)

        mask_logit = F.interpolate(syn_logit2, size=(h, w), mode="bilinear", align_corners=False)
        # Warp validity at midpoint, using pixel centers (same rule as HLSL).
        with torch.no_grad():
            gx, gy = _get_grid(h, w, prev.device, torch.float32)
            def inside(field):
                x,y = gx+field[:,0], gy+field[:,1]
                return ((x>=0.0)&(x<=w-1)&(y>=0.0)&(y<=h-1)).unsqueeze(1)
            va,vb = inside(f01), inside(f10)
            choose_a = torch.where(va!=vb, va, mask_logit>=0.0)
        out = torch.where(choose_a, w_a, w_b)
        out = torch.where(va|vb, out, cur)
        if return_coarse:
            return out, f01, f10, w_a, w_b, mask_logit, p32
        if return_aux:
            return out, f01, f10, w_a, w_b, mask_logit
        return out


def build_or_open_ssd_cache(all_dirs: list[Path], cache_dir: Path) -> tuple[Path, tuple[int, ...]]:
    bin_path = cache_dir / "_cache_uint8.bin"
    meta_path = cache_dir / "_cache_meta.json"
    # Include every PNG's identity and size, not only the first/last directory.
    import hashlib
    digest = hashlib.sha256()
    for folder in all_dirs:
        for name in ("frame0.png", "frame1.png", "frame2.png"):
            f = folder / name
            st = f.stat()
            digest.update(repr((f.relative_to(cache_dir).as_posix(), st.st_size, st.st_mtime_ns)).encode())
    signature = digest.hexdigest()
    sample = cv2.imdecode(np.fromfile(str(all_dirs[0] / "frame0.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    if sample is None:
        raise ValueError(f"Bad sample in {all_dirs[0]}")
    h, w, c = sample.shape
    shape = (len(all_dirs), 3, h, w, c)
    if bin_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta.get("signature") == signature and meta.get("shape") == list(shape)
                    and bin_path.stat().st_size == math.prod(shape)):
                return bin_path, shape
        except ValueError:
            pass
    meta_path.unlink(missing_ok=True)
    gb = (np.prod(shape) / (1024 ** 3))
    print(f"Building SSD uint8 memmap cache ({len(all_dirs)} triplets, {gb:.2f} GB) -> {bin_path}", flush=True)
    mm = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=shape)
    for i, d in enumerate(tqdm(all_dirs, desc="Caching triplets", unit="clip", dynamic_ncols=True)):
        for j, name in enumerate(("frame0.png", "frame1.png", "frame2.png")):
            img = cv2.imdecode(np.fromfile(str(d / name), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.shape != (h,w,c):
                raise ValueError(f"Corrupt PNG or mixed resolutions: {d / name}")
            mm[i, j] = img
    mm.flush()
    del mm
    meta_path.write_text(json.dumps({"count": len(all_dirs), "shape": list(shape), "signature": signature}), encoding="utf-8")
    return bin_path, shape


class TripletDataset(Dataset):
    def __init__(
        self,
        dirs: list[Path],
        indices: list[int],
        crop: int = 256,
        train: bool = True,
        cache_bin: Path | None = None,
        cache_shape: tuple[int, ...] | None = None,
    ):
        self.dirs = dirs
        self.indices = indices
        self.crop = crop
        self.train = train
        self.cache_bin = cache_bin
        self.cache_shape = cache_shape
        self._mm = None

    def __len__(self) -> int:
        return len(self.indices)

    @staticmethod
    def _load_png(path: Path) -> torch.Tensor:
        buf = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not decode image: {path}")
        return torch.from_numpy(bgr)

    def _get_triplet(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        real_idx = self.indices[idx]
        if self.cache_bin is not None and self.cache_shape is not None:
            if self._mm is None:
                self._mm = np.memmap(self.cache_bin, dtype=np.uint8, mode="r", shape=self.cache_shape)
            arr = np.array(self._mm[real_idx], copy=True)  # [3, H, W, 3] BGR uint8
            f0 = torch.from_numpy(arr[0])
            f1 = torch.from_numpy(arr[1])
            f2 = torch.from_numpy(arr[2])
            return f0, f1, f2
        d = self.dirs[real_idx]
        return (
            self._load_png(d / "frame0.png"),
            self._load_png(d / "frame1.png"),
            self._load_png(d / "frame2.png"),
        )

    def __getitem__(self, idx: int):
        f0, f1, f2 = self._get_triplet(idx)

        h, w, _ = f0.shape
        if self.crop > 0 and h >= self.crop and w >= self.crop:
            if self.train:
                y0 = random.randint(0, h - self.crop)
                x0 = random.randint(0, w - self.crop)
            else:
                y0 = (h - self.crop) // 2
                x0 = (w - self.crop) // 2
            f0 = f0[y0:y0 + self.crop, x0:x0 + self.crop, :]
            f1 = f1[y0:y0 + self.crop, x0:x0 + self.crop, :]
            f2 = f2[y0:y0 + self.crop, x0:x0 + self.crop, :]

        if self.train:
            if random.random() < 0.5:
                f0, f1, f2 = f0.flip(1), f1.flip(1), f2.flip(1)
            if random.random() < 0.5:
                f0, f1, f2 = f0.flip(0), f1.flip(0), f2.flip(0)
            if random.random() < 0.5:
                f0, f2 = f2, f0

        return f0, f2, torch.tensor(0.5, dtype=torch.float32), f1


def setup_cv_worker(_worker_id: int) -> None:
    cv2.setNumThreads(1)


def to_device_batch(batch, dev: torch.device):
    prev, cur, t, gt = batch
    def prep(x: torch.Tensor) -> torch.Tensor:
        # BHWC BGR uint8 -> BCHW RGB float32 [0, 1] on GPU
        return x.to(dev, non_blocking=True).permute(0, 3, 1, 2)[:, [2, 1, 0], :, :].float().mul_(1.0 / 255.0)
    return prep(prev), prep(cur), t.to(dev, non_blocking=True), prep(gt)


def ssim_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred_f = pred.float()
    gt_f = gt.float()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(pred_f, 5, 1, 2)
    mu_y = F.avg_pool2d(gt_f, 5, 1, 2)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x = (F.avg_pool2d(pred_f * pred_f, 5, 1, 2) - mu_x2).clamp(min=0.0)
    sig_y = (F.avg_pool2d(gt_f * gt_f, 5, 1, 2) - mu_y2).clamp(min=0.0)
    sig_xy = F.avg_pool2d(pred_f * gt_f, 5, 1, 2) - mu_xy
    lum = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)
    contrast = (2.0 * sig_xy + c2) / (sig_x + sig_y + c2)
    return (1.0 - lum * contrast).clamp(0.0, 2.0).mean()


def visibility_warp_loss(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    mask_logit: torch.Tensor,
    gt: torch.Tensor,
) -> torch.Tensor:
    """Teaches mask_logit to pick the truly visible surface instead of 50/50 averaging."""
    with torch.no_grad():
        ea = (w_a - gt).abs().mean(dim=1, keepdim=True)
        eb = (w_b - gt).abs().mean(dim=1, keepdim=True)
        target_a = (ea < eb).float()
        conf = ((ea - eb).abs() > 0.015).float()
    bce = F.binary_cross_entropy_with_logits(mask_logit.float(), target_a, reduction="none")
    vis_loss = (bce * conf).sum() / conf.sum().clamp(min=1.0)
    # The main reconstruction already trains the selected endpoint. Give
    # both fields a weak signal where the two reprojections agree.
    agree = ((w_a.detach() - w_b.detach()).abs().mean(1,keepdim=True) < 0.06).float()
    auxiliary = (agree * ((w_a - gt).abs() + (w_b - gt).abs())).mean()
    return 0.08 * vis_loss + 0.05 * auxiliary


def charbonnier_edge_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    diff = pred - gt
    loss = torch.sqrt(diff * diff + 1e-6).mean() + 0.15 * ssim_loss(pred, gt)
    p, g = pred, gt
    for w in (0.20, 0.15, 0.10):
        gx_p = p[:, :, :, 1:] - p[:, :, :, :-1]
        gx_g = g[:, :, :, 1:] - g[:, :, :, :-1]
        gy_p = p[:, :, 1:, :] - p[:, :, :-1, :]
        gy_g = g[:, :, 1:, :] - g[:, :, :-1, :]
        loss = loss + w * ((gx_p - gx_g).abs().mean() + (gy_p - gy_g).abs().mean())
        p = F.avg_pool2d(p, 2)
        g = F.avg_pool2d(g, 2)
    return loss


def stability_reg(res: torch.Tensor, f01: torch.Tensor, f10: torch.Tensor) -> torch.Tensor:
    """Prevent global frame brightness strobing while keeping sharp flow & occlusion edges."""
    res_dc = res.mean(dim=(2, 3)).abs().mean()
    return 0.25 * res_dc


def save_preview(prev: torch.Tensor, pred: torch.Tensor, gt: torch.Tensor, cur: torch.Tensor, path: Path) -> None:
    strip = torch.cat([prev[0], pred[0], gt[0], cur[0]], dim=2).clamp(0.0, 1.0)
    arr = (strip.permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def export_onnx(model: FlowMaskLite, out_path: Path, h: int, w: int, opset: int = 16) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    model_cpu.onnx_export = True
    prev = torch.randn(1, 3, h, w, dtype=torch.float32)
    cur = torch.randn(1, 3, h, w, dtype=torch.float32)
    t = torch.tensor([0.5], dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        (prev, cur, t),
        str(out_path),
        input_names=["prev_frame", "cur_frame", "t"],
        output_names=["interpolated_frame"],
        opset_version=opset,
        do_constant_folding=True,
        export_params=True,
    )
    model_cpu.onnx_export = False
    print(f"Exported ONNX ({w}x{h}) -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("dataset_triplets"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0, help="Learning rate (0 = auto from batch size)")
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--base-ch", type=int, default=16)
    ap.add_argument("--b2-mid", type=int, default=8)
    ap.add_argument("--arch", choices=["synth", "corr", "lite"], default="synth", help="synth = FlowCorrSynth (FSNW v6), corr = FlowCorrLite (v4), lite = FlowMaskLite (v3)")
    ap.add_argument("--scales", type=int, choices=[3, 4, 5, 6], default=6)
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers (-1 = auto)")
    ap.add_argument("--cache-ssd", action="store_true", help="Pack PNGs once into a fast uint8 SSD memmap")
    ap.add_argument("--out", type=Path, default=Path("runs/flowmask"))
    ap.add_argument("--export-h", type=int, default=360)
    ap.add_argument("--export-w", type=int, default=640)
    ap.add_argument("--opset", type=int, default=16)
    ap.add_argument("--export-onnx", action="store_true", help="Export ONNX after training (optional)")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Load weights from existing .pt checkpoint for fine-tuning")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=None)
    args = ap.parse_args()
    if args.bs < 1 or args.epochs < 1:
        ap.error("Positive --bs and --epochs required")
    cv2.setNumThreads(1)

    if args.export_only:
        ckpt = torch.load(args.ckpt or (args.out / "best.pt"), map_location="cpu", weights_only=True)
        sd = ckpt["state"]
        has_synth = any(k.startswith("synth.") for k in sd.keys())
        has_enc = any(k.startswith("enc.") for k in sd.keys())
        arch = str(ckpt.get("arch", "synth" if has_synth else ("corr" if has_enc else "lite")))
        has_b32 = any(k.startswith("b32.") for k in sd.keys())
        has_b16 = any(k.startswith("b16.") for k in sd.keys())
        has_b8 = any(k.startswith("b8.") for k in sd.keys())
        scales = int(ckpt.get("scales", 6 if has_b32 else (5 if has_b16 else (4 if has_b8 else 3))))
        base_ch = int(ckpt.get("base_ch", sd["refine.net.0.bias"].numel()))
        b2_mid = int(ckpt.get("b2_mid", sd["b2.net.0.bias"].numel()))
        cls = FlowCorrSynth if arch == "synth" else (FlowCorrLite if arch == "corr" else FlowMaskLite)
        b32_in = int(sd["b32.net.0.weight"].shape[1]) if "b32.net.0.weight" in sd else 28
        model = cls(base_ch=base_ch, scales=scales, b2_mid=b2_mid, b32_in_ch=b32_in) if arch == "synth" else cls(base_ch=base_ch, scales=scales, b2_mid=b2_mid)
        model.load_state_dict(sd)
        export_onnx(model, args.onnx or (args.out / "neural_fg.onnx"), args.export_h, args.export_w, args.opset)
        return

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    if args.init_ckpt is not None:
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        sd = init_ckpt["state"]
        has_synth = any(k.startswith("synth.") for k in sd.keys())
        has_enc = any(k.startswith("enc.") for k in sd.keys())
        ckpt_arch = str(init_ckpt.get("arch", "synth" if has_synth else ("corr" if has_enc else "lite")))
        # Allow upgrading a FlowCorrLite (corr) checkpoint directly into FlowCorrSynth (synth)!
        if not (args.arch == "synth" and ckpt_arch == "corr"):
            args.arch = ckpt_arch
        has_b32 = any(k.startswith("b32.") for k in sd.keys())
        has_b16 = any(k.startswith("b16.") for k in sd.keys())
        has_b8 = any(k.startswith("b8.") for k in sd.keys())
        args.scales = int(init_ckpt.get("scales", 6 if has_b32 else (5 if has_b16 else (4 if has_b8 else 3))))
        args.base_ch = int(init_ckpt.get("base_ch", sd["refine.net.0.bias"].numel()))
        ckpt_b2_mid = int(init_ckpt.get("b2_mid", sd["b2.net.0.bias"].numel()))
        import sys
        user_b2_mid = any(a == "--b2-mid" or a.startswith("--b2-mid=") for a in sys.argv[1:])
        target_b2_mid = args.b2_mid if user_b2_mid else ckpt_b2_mid
        args.b2_mid = target_b2_mid

        pruned_note = ""
        if target_b2_mid > ckpt_b2_mid:
            ap.error("Increasing b2 width requires a new model")
        if target_b2_mid < ckpt_b2_mid:
            # L1-importance channel pruning for b2 (keeps top target_b2_mid channels out of ckpt_b2_mid)
            w0 = sd["b2.net.0.weight"]
            w5 = sd["b2.net.5.weight"]
            imp = w0.abs().sum(dim=(1, 2, 3)) * w5.abs().sum(dim=(0, 2, 3))
            keep = torch.topk(imp, k=target_b2_mid, largest=True).indices.sort().values
            sd["b2.net.0.weight"] = sd["b2.net.0.weight"][keep]
            sd["b2.net.0.bias"] = sd["b2.net.0.bias"][keep]
            sd["b2.net.2.weight"] = sd["b2.net.2.weight"][keep]
            sd["b2.net.2.bias"] = sd["b2.net.2.bias"][keep]
            sd["b2.net.3.weight"] = sd["b2.net.3.weight"][keep][:, keep]
            sd["b2.net.3.bias"] = sd["b2.net.3.bias"][keep]
            sd["b2.net.5.weight"] = sd["b2.net.5.weight"][:, keep]
            pruned_note = f" [pruned b2_mid {ckpt_b2_mid}->{target_b2_mid}]"

        if args.arch == "synth" and args.scales == 6 and "b32.net.0.weight" in sd:
            w_b32 = sd["b32.net.0.weight"]
            if w_b32.shape[1] < 46:
                add_ch = 46 - w_b32.shape[1]
                pad = torch.zeros(w_b32.shape[0], add_ch, w_b32.shape[2], w_b32.shape[3], dtype=w_b32.dtype)
                sd["b32.net.0.weight"] = torch.cat([w_b32, pad], dim=1)
                pruned_note += f" [expanded b32 {w_b32.shape[1]}->46ch (dil=1,2,4,8)]"

        cls = FlowCorrSynth if args.arch == "synth" else (FlowCorrLite if args.arch == "corr" else FlowMaskLite)
        model = cls(base_ch=args.base_ch, scales=args.scales, b2_mid=args.b2_mid)
        strict_load = (args.arch == ckpt_arch)
        missing, unexpected = model.load_state_dict(sd, strict=strict_load)
        extra = f" (upgraded {ckpt_arch}->{args.arch}, new params: {len(missing)})" if not strict_load else ""
        print(f"Fine-tuning [{args.arch}] from {args.init_ckpt} (scales={args.scales}, base_ch={args.base_ch}, b2_mid={args.b2_mid}){pruned_note}{extra}", flush=True)
    else:
        cls = FlowCorrSynth if args.arch == "synth" else (FlowCorrLite if args.arch == "corr" else FlowMaskLite)
        model = cls(base_ch=args.base_ch, scales=args.scales, b2_mid=args.b2_mid)

    all_dirs = sorted(p.parent for p in args.data.glob("**/frame0.png") if (p.parent / "frame1.png").exists() and (p.parent / "frame2.png").exists())
    assert all_dirs, f"No triplet folders found in {args.data}"
    rng = random.Random(42)
    rng.shuffle(all_dirs)

    cache_bin, cache_shape = (None, None)
    if args.cache_ssd:
        cache_bin, cache_shape = build_or_open_ssd_cache(all_dirs, args.data)

    val_n = max(1, int(0.05 * len(all_dirs)))
    val_idx = list(range(val_n))
    train_idx = list(range(val_n, len(all_dirs)))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(
        f"Device: {gpu_name} | Arch: {args.arch} | Scales: {args.scales} | Params: {n_params:,} | "
        f"Triplets: {len(train_idx)} train / {len(val_idx)} val",
        flush=True,
    )

    if args.lr <= 0:
        if args.init_ckpt is not None:
            args.lr = min(3.0e-4, max(1.0e-4, 1.8e-4 * math.sqrt(args.bs / 16.0)))
            print(f"Auto Fine-Tune LR: {args.lr:.2e} (for --bs {args.bs})", flush=True)
        else:
            args.lr = min(1.2e-3, max(2.0e-4, 5.5e-4 * math.sqrt(args.bs / 16.0)))
            print(f"Auto LR: {args.lr:.2e} (for --bs {args.bs})", flush=True)

    if args.workers < 0:
        if os.name == "nt" and args.cache_ssd:
            print("Windows + --cache-ssd: using num_workers=0 to avoid WinError 1455 (pass --workers 2 to overlap SSD I/O).", flush=True)
            num_workers = 0
        else:
            num_workers = 4
    else:
        num_workers = args.workers
    dl_kw = {"prefetch_factor": 2, "persistent_workers": False} if num_workers > 0 else {}
    train_dl = DataLoader(
        TripletDataset(all_dirs, train_idx, args.crop, True, cache_bin, cache_shape),
        batch_size=args.bs, shuffle=True, num_workers=num_workers,
        pin_memory=(dev.type == "cuda"), drop_last=True,
        worker_init_fn=(setup_cv_worker if num_workers > 0 else None), **dl_kw,
    )
    val_dl = DataLoader(
        TripletDataset(all_dirs, val_idx, args.crop, False, cache_bin, cache_shape),
        batch_size=args.bs, shuffle=False, num_workers=0,
        pin_memory=(dev.type == "cuda"),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    best_val = 1e9
    if not len(train_dl):
        ap.error("No complete training batch; lower --bs or add training triplets.")

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = torch.zeros((), device=dev, dtype=torch.float64)
        pbar = tqdm(train_dl, desc=f"Epoch {ep:02d}/{args.epochs}", unit="batch", dynamic_ncols=True)
        for step, batch in enumerate(pbar, 1):
            prev, cur, t, gt = to_device_batch(batch, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                if args.arch == "synth":
                    pred, _, _, w_a, w_b, mask_logit = model(prev, cur, t, return_aux=True)
                    loss = charbonnier_edge_loss(pred, gt) + visibility_warp_loss(w_a, w_b, mask_logit, gt)
                else:
                    pred, _, _, wa, wb, logit = model(prev, cur, t, return_aux="visibility")
                    loss = charbonnier_edge_loss(pred, gt) + visibility_warp_loss(wa, wb, logit, gt)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss.add_(loss.detach())
            if step % 50 == 0 or step == len(train_dl):
                pbar.set_postfix(loss=f"{tr_loss.item() / step:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}")
        sched.step()

        model.eval()
        val_totals = torch.zeros(2, device=dev, dtype=torch.float64)
        preview_batch = None
        with torch.no_grad():
            for batch in val_dl:
                prev, cur, t, gt = to_device_batch(batch, dev)
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    pred = model(prev, cur, t)
                val_totals.add_(torch.stack((F.l1_loss(pred, gt), F.mse_loss(pred, gt))) * gt.size(0))
                if preview_batch is None:
                    preview_batch = tuple(x[:1].clone() for x in (prev, pred, gt, cur))

        tr_avg = tr_loss.item() / len(train_dl)
        val_l1, val_mse = val_totals.tolist()
        val_avg = val_l1 / max(1, len(val_idx))
        mse_avg = max(1e-10, val_mse / max(1, len(val_idx)))
        psnr = 10.0 * math.log10(1.0 / mse_avg)
        dt = time.perf_counter() - t0
        is_best = val_avg < best_val
        if is_best:
            best_val = val_avg
            torch.save(
                {"state": model.state_dict(), "arch": args.arch, "base_ch": args.base_ch, "b2_mid": args.b2_mid, "scales": args.scales},
                args.out / "best.pt",
            )
        if preview_batch is not None and (ep == 1 or ep % 5 == 0 or is_best):
            save_preview(*preview_batch, args.out / f"preview_ep{ep:02d}.png")

        tag = " [BEST]" if is_best else ""
        print(
            f"epoch {ep:02d}/{args.epochs} | {dt:.1f}s | train_loss {tr_avg:.4f} | "
            f"val_l1 {val_avg:.4f} | val_psnr {psnr:.2f} dB{tag}",
            flush=True,
        )

    ckpt = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state"])
    if args.export_onnx:
        export_onnx(model, args.out / "neural_fg.onnx", args.export_h, args.export_w, args.opset)


if __name__ == "__main__":
    main()