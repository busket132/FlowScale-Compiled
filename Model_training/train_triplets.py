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
        mask = torch.sigmoid(mask_logit + ref[:, 0:1])
        out = torch.clamp(w_a * mask + w_b * (1.0 - mask), 0.0, 1.0)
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
        mask = torch.sigmoid(mask_logit + ref[:, 0:1])
        out = torch.clamp(w_a * mask + w_b * (1.0 - mask), 0.0, 1.0)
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

    def __init__(self, base_ch: int = 16, scales: int = 6, b2_mid: int = 16, b32_in_ch: int = 46):
        super().__init__(base_ch=base_ch, scales=scales, b2_mid=b2_mid)
        self.b32_in_ch = int(b32_in_ch if scales == 6 else 28)
        if scales == 6 and self.b32_in_ch != 28:
            self.b32 = ConvBlock(self.b32_in_ch, base_ch, 5, dw_dilation=2)
        self.synth = ConvBlock(24, base_ch, 4)
        nn.init.zeros_(self.synth.net[5].weight)
        nn.init.zeros_(self.synth.net[5].bias)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False):
        b, _, h, w = prev.shape
        # Cascading 2x2 avg_pool2d RGB pyramid (matches HLSL cached RGB pyramid 1:1)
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
        syn2 = F.interpolate(syn4, size=a2.shape[-2:], mode="bilinear", align_corners=False)

        w_a2 = warp(a2, f01_2, self.onnx_export)
        w_b2 = warp(b2, f10_2, self.onnx_export)
        err2 = (w_a2 - w_b2).abs().mean(dim=1, keepdim=True)
        occ2 = smoothstep_t(0.03, 0.14, err2)
        fail_fade2 = 1.0 - smoothstep_t(0.22, 0.42, err2)
        syn_logit2 = mask_2 + syn2[:, 0:1]
        syn_mask2 = torch.sigmoid(syn_logit2)
        syn_res2 = 0.25 * torch.tanh(syn2[:, 1:4]) * occ2 * fail_fade2

        rx_f = float(w) / float(max(1, a2.shape[3]))
        ry_f = float(h) / float(max(1, a2.shape[2]))
        f01_up = F.interpolate(f01_2, size=(h, w), mode="bilinear", align_corners=False)
        f10_up = F.interpolate(f10_2, size=(h, w), mode="bilinear", align_corners=False)
        f01 = torch.stack([f01_up[:, 0] * rx_f, f01_up[:, 1] * ry_f], dim=1)
        f10 = torch.stack([f10_up[:, 0] * rx_f, f10_up[:, 1] * ry_f], dim=1)
        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)

        mask_logit = F.interpolate(syn_logit2, size=(h, w), mode="bilinear", align_corners=False)
        mask_syn = F.interpolate(syn_mask2, size=(h, w), mode="bilinear", align_corners=False)
        res_syn = F.interpolate(syn_res2, size=(h, w), mode="bilinear", align_corners=False)

        out = torch.clamp(w_a * mask_syn + w_b * (1.0 - mask_syn) + res_syn, 0.0, 1.0)
        if return_aux:
            return out, f01, f10, w_a, w_b, mask_logit, res_syn
        return out




class CondConv2d(nn.Module):
    """Per-frame Mixture-of-Experts Conv2d (CondConv): K experts blended once per frame -> Kx capacity at 1x FLOPs."""

    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1, padding: int = 1, groups: int = 1, experts: int = 4):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.k = k
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.experts = max(1, int(experts))
        if self.experts == 1:
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, groups=groups)
        else:
            self.weight = nn.Parameter(torch.empty(self.experts, cout, cin // groups, k, k))
            self.bias = nn.Parameter(torch.zeros(self.experts, cout))
            for e in range(self.experts):
                nn.init.kaiming_uniform_(self.weight[e], a=0.1, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor, alpha: torch.Tensor | None = None) -> torch.Tensor:
        if self.experts == 1 or alpha is None:
            if self.experts == 1:
                return self.conv(x)
            w = self.weight.mean(dim=0)
            b = self.bias.mean(dim=0)
            return F.conv2d(x, w, b, stride=self.stride, padding=self.padding, groups=self.groups)
        b, c, h, w_in = x.shape
        # Blend expert kernels per sample in batch (at B=1 inference this is a single weight blend before conv)
        w = torch.einsum("bk,kocij->bocij", alpha.to(x.dtype), self.weight.to(x.dtype))
        bias = torch.einsum("bk,ko->bo", alpha.to(x.dtype), self.bias.to(x.dtype))
        x_g = x.reshape(1, b * c, h, w_in)
        w_g = w.reshape(b * self.cout, self.cin // self.groups, self.k, self.k)
        b_g = bias.reshape(b * self.cout)
        out = F.conv2d(x_g, w_g, b_g, stride=self.stride, padding=self.padding, groups=b * self.groups)
        return out.reshape(b, self.cout, out.shape[2], out.shape[3])


class PyramidEncoder(nn.Module):
    """Shared 5-level strided feature pyramid (1/2 .. 1/32). Runs ONCE per real frame (cached on GPU)."""

    def __init__(self):
        super().__init__()
        def stage(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(cout, cout, 3, stride=1, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
            )
        self.s1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 16, 3, stride=1, padding=1, groups=16),
            nn.Conv2d(16, 16, 1),
            nn.LeakyReLU(0.1, inplace=True),
        )  # 1/2 (Iris Xe fast path)
        self.s2 = stage(16, 24)   # 1/4
        self.s3 = stage(24, 32)   # 1/8
        self.s4 = stage(32, 48)   # 1/16
        self.s5 = stage(48, 48)   # 1/32

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        f2 = self.s1(x)
        f4 = self.s2(f2)
        f8 = self.s3(f4)
        f16 = self.s4(f8)
        f32 = self.s5(f16)
        return f2, f4, f8, f16, f32


class FrameRouter(nn.Module):
    """Global scene/motion router predicting K per-frame MoE expert weights."""

    def __init__(self, in_ch: int = 48, experts: int = 4):
        super().__init__()
        self.experts = max(1, int(experts))
        self.net = nn.Sequential(
            nn.Linear(in_ch * 3, 32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(32, self.experts),
        )

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        if self.experts == 1:
            return fa.new_ones((fa.shape[0], 1))
        feat = torch.cat([fa.mean(dim=(2, 3)), fb.mean(dim=(2, 3)), (fa - fb).abs().mean(dim=(2, 3))], dim=1)
        return F.softmax(self.net(feat.float()), dim=1)


class IFRDecBlock(nn.Module):
    """Residual IFR decoder block with CondConv MoE + depthwise-separable efficiency."""

    def __init__(self, cin: int, cmid: int, cout: int, experts: int = 4, dw_dilation: int = 1, out_k: int = 1):
        super().__init__()
        self.in_proj = nn.Conv2d(cin, cmid, 1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.dw = nn.Conv2d(cmid, cmid, 3, padding=dw_dilation, dilation=dw_dilation, groups=cmid)
        self.pw_moe = CondConv2d(cmid, cmid, k=1, padding=0, experts=experts)
        self.dw2 = nn.Conv2d(cmid, cmid, 3, padding=1, groups=cmid)
        self.pw2 = nn.Conv2d(cmid, cmid, 1)
        self.out_conv = nn.Conv2d(cmid, cout, out_k, padding=out_k // 2)

    def forward(self, x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_proj(x))
        r = self.act(self.pw_moe(self.dw(h), alpha))
        r = self.act(self.pw2(self.dw2(r)))
        return self.out_conv(h + r)


def l2_norm_feat(f: torch.Tensor) -> torch.Tensor:
    return f * torch.rsqrt((f * f).sum(dim=1, keepdim=True) + 1e-4)


def convex_upsample_2x(x: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
    """RAFT/IFRNet 2x convex 3x3 upsampler: sharp edges without bilinear haloing."""
    b, c, h, w = x.shape
    weights = F.softmax(mask_logits.float().view(b, 1, 9, 2, 2, h, w), dim=2)
    unfolded = F.unfold(x.float(), kernel_size=3, padding=1).view(b, c, 9, 1, 1, h, w)
    up = (weights * unfolded).sum(dim=2)  # [B, C, 2, 2, H, W]
    return up.permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * 2, w * 2)


class FlowIFRNet(nn.Module):
    """Next-gen LSFG/IFRNet-inspired interpolator for D3D12 cs_6_2 (FP16) on Intel Iris Xe.
    - Shared 5-level PyramidEncoder (cached 1x per real frame)
    - Multi-scale intermediate-feature IFR decoder with 4-expert per-frame CondConv MoE
    - Wide dilated correlation at 1/32 (dil=1,2,4,8) + warped correlation at 1/16
    - Convex 3x3 2x upsampler for razor-sharp full-res flow & mask edges
    """

    def __init__(self, experts: int = 4):
        super().__init__()
        self.experts = max(1, int(experts))
        self.onnx_export = False
        self.enc = PyramidEncoder()
        self.router = FrameRouter(48, self.experts)
        # 1/32: fa(48) + fb(48) + corr_d1,2,4,8(36) + t(1) = 133 -> flow/mask(5) + ctx(32) = 37
        self.d32 = IFRDecBlock(133, 48, 37, experts=self.experts, dw_dilation=2, out_k=3)
        # 1/16: wfa(48) + wfb(48) + ctx(32) + prior(5) + t(1) + corr(9) = 143 -> delta(5) + ctx(32) = 37
        self.d16 = IFRDecBlock(143, 48, 37, experts=self.experts, dw_dilation=2, out_k=3)
        # 1/8:  wfa(32) + wfb(32) + ctx(32) + prior(5) + t(1) = 102 -> delta(5) + ctx(24) = 29
        self.d8 = IFRDecBlock(102, 32, 29, experts=self.experts, dw_dilation=1, out_k=1)
        # 1/4:  wfa(24) + wfb(24) + ctx(24) + prior(5) + t(1) = 78 -> delta(5) + ctx(16) = 21
        self.d4 = IFRDecBlock(78, 24, 21, experts=self.experts, dw_dilation=1, out_k=1)
        # 1/2:  wfa(16) + wfb(16) + ctx(16) + prior(5) + t(1) = 54 -> delta(5) + res(3) + convex_mask(36) = 44
        self.d2 = IFRDecBlock(54, 16, 44, experts=self.experts, dw_dilation=1, out_k=1)
        nn.init.zeros_(self.d2.out_conv.weight[5:8])
        nn.init.zeros_(self.d2.out_conv.bias[5:8])

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False):
        b, _, h, w = prev.shape
        fa2, fa4, fa8, fa16, fa32 = self.enc(prev)
        fb2, fb4, fb8, fb16, fb32 = self.enc(cur)
        alpha = self.router(fa32, fb32)

        # Level 1/32
        na32, nb32 = l2_norm_feat(fa32), l2_norm_feat(fb32)
        t32 = t.view(b, 1, 1, 1).expand(b, 1, fa32.shape[2], fa32.shape[3])
        x32 = torch.cat([
            fa32, fb32,
            local_corr(na32, nb32, 1), local_corr(na32, nb32, 2),
            local_corr(na32, nb32, 4), local_corr(na32, nb32, 8),
            t32,
        ], dim=1)
        o32 = self.d32(x32, alpha)
        p32, z32 = o32[:, :5], o32[:, 5:]

        # Level 1/16
        p16_up = flow_upsample_ratio(p32, fa16.shape[-2:])
        z16_up = F.interpolate(z32, size=fa16.shape[-2:], mode="bilinear", align_corners=False)
        f01_16, f10_16 = p16_up[:, 0:2], p16_up[:, 2:4]
        wfa16 = warp(fa16, f01_16, self.onnx_export)
        wfb16 = warp(fb16, f10_16, self.onnx_export)
        na16, nb16 = l2_norm_feat(fa16), l2_norm_feat(fb16)
        c16 = local_corr_warped(na16, nb16, f01_16, f10_16, self.onnx_export)
        t16 = t.view(b, 1, 1, 1).expand(b, 1, fa16.shape[2], fa16.shape[3])
        o16 = self.d16(torch.cat([wfa16, wfb16, z16_up, p16_up, t16, c16], dim=1), alpha)
        p16 = torch.cat([f01_16 + o16[:, 0:2], f10_16 + o16[:, 2:4], p16_up[:, 4:5] + o16[:, 4:5]], dim=1)
        z16 = o16[:, 5:]

        # Level 1/8
        p8_up = flow_upsample_ratio(p16, fa8.shape[-2:])
        z8_up = F.interpolate(z16, size=fa8.shape[-2:], mode="bilinear", align_corners=False)
        f01_8, f10_8 = p8_up[:, 0:2], p8_up[:, 2:4]
        wfa8 = warp(fa8, f01_8, self.onnx_export)
        wfb8 = warp(fb8, f10_8, self.onnx_export)
        t8 = t.view(b, 1, 1, 1).expand(b, 1, fa8.shape[2], fa8.shape[3])
        o8 = self.d8(torch.cat([wfa8, wfb8, z8_up, p8_up, t8], dim=1), alpha)
        p8 = torch.cat([f01_8 + o8[:, 0:2], f10_8 + o8[:, 2:4], p8_up[:, 4:5] + o8[:, 4:5]], dim=1)
        z8 = o8[:, 5:]

        # Level 1/4
        p4_up = flow_upsample_ratio(p8, fa4.shape[-2:])
        z4_up = F.interpolate(z8, size=fa4.shape[-2:], mode="bilinear", align_corners=False)
        f01_4, f10_4 = p4_up[:, 0:2], p4_up[:, 2:4]
        wfa4 = warp(fa4, f01_4, self.onnx_export)
        wfb4 = warp(fb4, f10_4, self.onnx_export)
        t4 = t.view(b, 1, 1, 1).expand(b, 1, fa4.shape[2], fa4.shape[3])
        o4 = self.d4(torch.cat([wfa4, wfb4, z4_up, p4_up, t4], dim=1), alpha)
        p4 = torch.cat([f01_4 + o4[:, 0:2], f10_4 + o4[:, 2:4], p4_up[:, 4:5] + o4[:, 4:5]], dim=1)
        z4 = o4[:, 5:]

        # Level 1/2 + Convex 3x3 2x Upsampler
        p2_up = flow_upsample_ratio(p4, fa2.shape[-2:])
        z2_up = F.interpolate(z4, size=fa2.shape[-2:], mode="bilinear", align_corners=False)
        f01_2, f10_2 = p2_up[:, 0:2], p2_up[:, 2:4]
        wfa2 = warp(fa2, f01_2, self.onnx_export)
        wfb2 = warp(fb2, f10_2, self.onnx_export)
        t2 = t.view(b, 1, 1, 1).expand(b, 1, fa2.shape[2], fa2.shape[3])
        o2 = self.d2(torch.cat([wfa2, wfb2, z2_up, p2_up, t2], dim=1), alpha)
        f01_2 = f01_2 + o2[:, 0:2]
        f10_2 = f10_2 + o2[:, 2:4]
        mask_2 = p2_up[:, 4:5] + o2[:, 4:5]
        res_2 = 0.20 * torch.tanh(o2[:, 5:8])
        up_mask = o2[:, 8:44]

        packed_2 = torch.cat([f01_2 * 2.0, f10_2 * 2.0, mask_2, res_2], dim=1)  # [B, 8, H/2, W/2]
        packed_full = convex_upsample_2x(packed_2, up_mask)
        if packed_full.shape[2] != h or packed_full.shape[3] != w:
            packed_full = F.interpolate(packed_full, size=(h, w), mode="bilinear", align_corners=False)

        f01 = packed_full[:, 0:2]
        f10 = packed_full[:, 2:4]
        mask_logit = packed_full[:, 4:5]
        res_full = packed_full[:, 5:8]

        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)
        err = (w_a - w_b).abs().mean(dim=1, keepdim=True)
        occ = smoothstep_t(0.03, 0.14, err)
        fail_fade = 1.0 - smoothstep_t(0.22, 0.42, err)
        res_gated = res_full * occ * fail_fade
        mask_sig = torch.sigmoid(mask_logit)
        out = torch.clamp(w_a * mask_sig + w_b * (1.0 - mask_sig) + res_gated, 0.0, 1.0)
        if return_aux:
            return out, f01, f10, w_a, w_b, mask_logit, res_gated
        return out



class PyramidEncoderLite(nn.Module):
    """Ultra-fast 4-level feature pyramid (1/4 .. 1/32) for Intel Iris Xe <= 5 ms budget.
    Skips heavy 1/2-res refinement; runs ONCE per real frame (cached on GPU)."""

    def __init__(self):
        super().__init__()
        def stage(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(cout, cout, 3, stride=1, padding=1),
                nn.LeakyReLU(0.1, inplace=True),
            )
        # Stride-4 stem directly to 1/4 resolution (no heavy 1/2 dw/pw refinement)
        self.s1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )  # 1/4
        self.s2 = stage(24, 32)   # 1/8
        self.s3 = stage(32, 40)   # 1/16
        self.s4 = stage(40, 40)   # 1/32

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        f4 = self.s1(x)
        f8 = self.s2(f4)
        f16 = self.s3(f8)
        f32 = self.s4(f16)
        return f4, f8, f16, f32


class IFRDecBlockLite(nn.Module):
    """Single-stage residual IFR decoder block (in_proj -> DW3x3 -> CondConv PW1x1 -> out_conv).
    Cuts decoder FLOPs & memory dispatches by ~40% vs IFRDecBlock while keeping MoE specialization."""

    def __init__(self, cin: int, cmid: int, cout: int, experts: int = 4, dw_dilation: int = 1, out_k: int = 1):
        super().__init__()
        self.in_proj = nn.Conv2d(cin, cmid, 1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.dw = nn.Conv2d(cmid, cmid, 3, padding=dw_dilation, dilation=dw_dilation, groups=cmid)
        self.pw_moe = CondConv2d(cmid, cmid, k=1, padding=0, experts=experts)
        self.out_conv = nn.Conv2d(cmid, cout, out_k, padding=out_k // 2)

    def forward(self, x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_proj(x))
        r = self.act(self.pw_moe(self.dw(h), alpha))
        return self.out_conv(h + r)


class PostWarpSynthHead(nn.Module):
    """Compact 1/4-res post-warp synthesis & mask refinement head (~0.3 ms on Iris Xe).
    Sees actual warped RGB (w_a4, w_b4) and mismatch |w_a4 - w_b4| to heal thin-object occlusions."""

    def __init__(self, in_ch: int = 30, mid_ch: int = 16):
        super().__init__()
        self.in_proj = nn.Conv2d(in_ch, mid_ch, 1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.dw = nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch)
        self.out_conv = nn.Conv2d(mid_ch, 4, 1)
        # Small non-zero init on RGB residual so gradients wake it immediately without destabilizing epoch 1
        nn.init.normal_(self.out_conv.weight[1:4], mean=0.0, std=0.01)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_proj(x))
        h = h + self.act(self.dw(h))
        return self.out_conv(h)


def joint_bilateral_upsample(
    packed_lr: torch.Tensor,
    guide_hr: torch.Tensor,
    sigma: float = 0.06,
) -> torch.Tensor:
    """Fast 4-tap Lorentzian joint-bilateral upsample (1/4 -> 1/1) guided by full-res luma.
    Uses zero-copy 4x quadrant broadcast (no slow index_select / atomic scatter-add in backward!).
    Exact 1:1 match with CS_BilateralUpsampleAndWarp in D3D12 HLSL."""
    b, c, lh, lw = packed_lr.shape
    _, _, hh, hw = guide_hr.shape
    guide_lr = F.interpolate(guide_hr.float(), size=(lh, lw), mode="bilinear", align_corners=False)
    inv_sig2 = 1.0 / (sigma * sigma)
    gh = guide_hr.float()
    plr = packed_lr.float()

    # Fast exact 4x path (covers 100% of training & synth_pan batches, ~5-10x faster backward)
    if hh == lh * 4 and hw == lw * 4:
        p_pad = F.pad(plr, (1, 1, 1, 1), mode="replicate")
        g_pad = F.pad(guide_lr, (1, 1, 1, 1), mode="replicate")
        gh4 = gh.view(b, 1, lh, 4, lw, 4)
        wy_q = (
            plr.new_tensor([0.625, 0.875]).view(1, 1, 1, 2, 1, 1),
            plr.new_tensor([0.125, 0.375]).view(1, 1, 1, 2, 1, 1),
        )
        wx_q = (
            plr.new_tensor([0.625, 0.875]).view(1, 1, 1, 1, 1, 2),
            plr.new_tensor([0.125, 0.375]).view(1, 1, 1, 1, 1, 2),
        )
        rows = []
        for qy in (0, 1):
            ys0, ys1 = qy, qy + 1
            wy_s = wy_q[qy]
            cols = []
            for qx in (0, 1):
                xs0, xs1 = qx, qx + 1
                wx_s = wx_q[qx]
                sub_g = gh4[:, :, :, qy * 2:qy * 2 + 2, :, qx * 2:qx * 2 + 2]
                g00 = g_pad[:, :, ys0:ys0 + lh, xs0:xs0 + lw].unsqueeze(3).unsqueeze(5)
                g01 = g_pad[:, :, ys0:ys0 + lh, xs1:xs1 + lw].unsqueeze(3).unsqueeze(5)
                g10 = g_pad[:, :, ys1:ys1 + lh, xs0:xs0 + lw].unsqueeze(3).unsqueeze(5)
                g11 = g_pad[:, :, ys1:ys1 + lh, xs1:xs1 + lw].unsqueeze(3).unsqueeze(5)
                u00 = (1.0 - wx_s) * (1.0 - wy_s) / (1.0 + (sub_g - g00).pow(2) * inv_sig2) + 1e-5
                u01 = wx_s * (1.0 - wy_s) / (1.0 + (sub_g - g01).pow(2) * inv_sig2) + 1e-5
                u10 = (1.0 - wx_s) * wy_s / (1.0 + (sub_g - g10).pow(2) * inv_sig2) + 1e-5
                u11 = wx_s * wy_s / (1.0 + (sub_g - g11).pow(2) * inv_sig2) + 1e-5
                p00 = p_pad[:, :, ys0:ys0 + lh, xs0:xs0 + lw].unsqueeze(3).unsqueeze(5)
                p01 = p_pad[:, :, ys0:ys0 + lh, xs1:xs1 + lw].unsqueeze(3).unsqueeze(5)
                p10 = p_pad[:, :, ys1:ys1 + lh, xs0:xs0 + lw].unsqueeze(3).unsqueeze(5)
                p11 = p_pad[:, :, ys1:ys1 + lh, xs1:xs1 + lw].unsqueeze(3).unsqueeze(5)
                cols.append((p00 * u00 + p01 * u01 + p10 * u10 + p11 * u11) / (u00 + u01 + u10 + u11))
            rows.append(torch.cat(cols, dim=5))
        return torch.cat(rows, dim=3).reshape(b, c, hh, hw)

    # General fallback for non-4x resolutions
    dev = packed_lr.device
    fy = (torch.arange(hh, device=dev, dtype=torch.float32) + 0.5) * (float(lh) / float(hh)) - 0.5
    fx = (torch.arange(hw, device=dev, dtype=torch.float32) + 0.5) * (float(lw) / float(hw)) - 0.5
    fy = fy.clamp(0.0, float(lh - 1))
    fx = fx.clamp(0.0, float(lw - 1))
    y0 = fy.floor().long(); x0 = fx.floor().long()
    y1 = (y0 + 1).clamp(max=lh - 1); x1 = (x0 + 1).clamp(max=lw - 1)
    wy = (fy - y0.float()).view(1, 1, hh, 1); wx = (fx - x0.float()).view(1, 1, 1, hw)
    w00_s = (1.0 - wx) * (1.0 - wy); w01_s = wx * (1.0 - wy)
    w10_s = (1.0 - wx) * wy; w11_s = wx * wy
    def gather2d(t: torch.Tensor, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
        return t[:, :, yy, :][:, :, :, xx]
    w00 = w00_s / (1.0 + (gh - gather2d(guide_lr, y0, x0)).pow(2) * inv_sig2) + 1e-5
    w01 = w01_s / (1.0 + (gh - gather2d(guide_lr, y0, x1)).pow(2) * inv_sig2) + 1e-5
    w10 = w10_s / (1.0 + (gh - gather2d(guide_lr, y1, x0)).pow(2) * inv_sig2) + 1e-5
    w11 = w11_s / (1.0 + (gh - gather2d(guide_lr, y1, x1)).pow(2) * inv_sig2) + 1e-5
    return (
        gather2d(plr, y0, x0) * w00 + gather2d(plr, y0, x1) * w01 +
        gather2d(plr, y1, x0) * w10 + gather2d(plr, y1, x1) * w11
    ) / (w00 + w01 + w10 + w11)

class FlowIFRNetLite(nn.Module):
    """OSFG v3 — Intel Iris Xe 50%-flow-scale architecture (target <= 5-6 ms flow + ~1.5 ms warp):
    - 4-level PyramidEncoderLite (1/4 .. 1/32, no heavy 1/2 stage)
    - 4-level single-block IFRDecBlockLite (d32 -> d16 -> d8 -> d4) with 4-expert CondConv MoE
    - Compact 1/4-res PostWarpSynthHead seeing actual warped RGB & error |w_a4 - w_b4|
    - 4-tap joint-bilateral upsample (1/4 -> 1/1) guided by real frame luma (no 36-ch convex mask)
    """

    def __init__(self, experts: int = 4):
        super().__init__()
        self.experts = max(1, int(experts))
        self.onnx_export = False
        self.enc = PyramidEncoderLite()
        self.router = FrameRouter(40, self.experts)
        # 1/32: fa(40) + fb(40) + corr_d1,2,4,8(36) + t(1) = 117 -> p(5) + ctx(24) = 29
        self.d32 = IFRDecBlockLite(117, 40, 29, experts=self.experts, dw_dilation=2, out_k=3)
        # 1/16: wfa(40) + wfb(40) + ctx(24) + prior(5) + t(1) + corr(9) = 119 -> delta(5) + ctx(24) = 29
        self.d16 = IFRDecBlockLite(119, 32, 29, experts=self.experts, dw_dilation=2, out_k=3)
        # 1/8:  wfa(32) + wfb(32) + ctx(24) + prior(5) + t(1) = 94 -> delta(5) + ctx(16) = 21
        self.d8 = IFRDecBlockLite(94, 24, 21, experts=self.experts, dw_dilation=1, out_k=1)
        # 1/4:  wfa(24) + wfb(24) + ctx(16) + prior(5) + t(1) = 70 -> delta(5) + ctx(16) = 21
        self.d4 = IFRDecBlockLite(70, 20, 21, experts=self.experts, dw_dilation=1, out_k=1)
        # Post-warp 1/4 synth head: wa4(3) + wb4(3) + err4(3) + f01_4(2) + f10_4(2) + mask_4(1) + ctx_4(16) = 30 -> 4
        self.synth = PostWarpSynthHead(30, 16)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False):
        b, _, h, w = prev.shape
        fa4, fa8, fa16, fa32 = self.enc(prev)
        fb4, fb8, fb16, fb32 = self.enc(cur)
        alpha = self.router(fa32, fb32)

        # Level 1/32
        na32, nb32 = l2_norm_feat(fa32), l2_norm_feat(fb32)
        t32 = t.view(b, 1, 1, 1).expand(b, 1, fa32.shape[2], fa32.shape[3])
        x32 = torch.cat([
            fa32, fb32,
            local_corr(na32, nb32, 1), local_corr(na32, nb32, 2),
            local_corr(na32, nb32, 4), local_corr(na32, nb32, 8),
            t32,
        ], dim=1)
        o32 = self.d32(x32, alpha)
        p32, z32 = o32[:, :5], o32[:, 5:]

        # Level 1/16
        p16_up = flow_upsample_ratio(p32, fa16.shape[-2:])
        z16_up = F.interpolate(z32, size=fa16.shape[-2:], mode="bilinear", align_corners=False)
        f01_16, f10_16 = p16_up[:, 0:2], p16_up[:, 2:4]
        wfa16 = warp(fa16, f01_16, self.onnx_export)
        wfb16 = warp(fb16, f10_16, self.onnx_export)
        na16, nb16 = l2_norm_feat(fa16), l2_norm_feat(fb16)
        c16 = local_corr_warped(na16, nb16, f01_16, f10_16, self.onnx_export)
        t16 = t.view(b, 1, 1, 1).expand(b, 1, fa16.shape[2], fa16.shape[3])
        o16 = self.d16(torch.cat([wfa16, wfb16, z16_up, p16_up, t16, c16], dim=1), alpha)
        p16 = torch.cat([f01_16 + o16[:, 0:2], f10_16 + o16[:, 2:4], p16_up[:, 4:5] + o16[:, 4:5]], dim=1)
        z16 = o16[:, 5:]

        # Level 1/8
        p8_up = flow_upsample_ratio(p16, fa8.shape[-2:])
        z8_up = F.interpolate(z16, size=fa8.shape[-2:], mode="bilinear", align_corners=False)
        f01_8, f10_8 = p8_up[:, 0:2], p8_up[:, 2:4]
        wfa8 = warp(fa8, f01_8, self.onnx_export)
        wfb8 = warp(fb8, f10_8, self.onnx_export)
        t8 = t.view(b, 1, 1, 1).expand(b, 1, fa8.shape[2], fa8.shape[3])
        o8 = self.d8(torch.cat([wfa8, wfb8, z8_up, p8_up, t8], dim=1), alpha)
        p8 = torch.cat([f01_8 + o8[:, 0:2], f10_8 + o8[:, 2:4], p8_up[:, 4:5] + o8[:, 4:5]], dim=1)
        z8 = o8[:, 5:]

        # Level 1/4
        p4_up = flow_upsample_ratio(p8, fa4.shape[-2:])
        z4_up = F.interpolate(z8, size=fa4.shape[-2:], mode="bilinear", align_corners=False)
        f01_4, f10_4 = p4_up[:, 0:2], p4_up[:, 2:4]
        wfa4 = warp(fa4, f01_4, self.onnx_export)
        wfb4 = warp(fb4, f10_4, self.onnx_export)
        t4 = t.view(b, 1, 1, 1).expand(b, 1, fa4.shape[2], fa4.shape[3])
        o4 = self.d4(torch.cat([wfa4, wfb4, z4_up, p4_up, t4], dim=1), alpha)
        f01_4 = f01_4 + o4[:, 0:2]
        f10_4 = f10_4 + o4[:, 2:4]
        mask_4 = p4_up[:, 4:5] + o4[:, 4:5]
        z4 = o4[:, 5:]

        # Post-Warp Mini-Synth Head at 1/4
        h4, w4 = fa4.shape[2], fa4.shape[3]
        prev4 = F.interpolate(prev.float(), size=(h4, w4), mode="bilinear", align_corners=False)
        cur4 = F.interpolate(cur.float(), size=(h4, w4), mode="bilinear", align_corners=False)
        wa4 = warp(prev4, f01_4, self.onnx_export)
        wb4 = warp(cur4, f10_4, self.onnx_export)
        err4 = (wa4 - wb4).abs()
        syn_in = torch.cat([wa4, wb4, err4, f01_4 * 0.1, f10_4 * 0.1, mask_4, z4], dim=1)
        syn_out = self.synth(syn_in)
        mask_4 = mask_4 + syn_out[:, 0:1]
        res_4 = 0.25 * torch.tanh(syn_out[:, 1:4])

        # Exact scale ratio from 1/4 to full-res + edge-preserving joint-bilateral upsample
        sx = float(w) / float(max(1, w4))
        sy = float(h) / float(max(1, h4))
        f01_scaled = torch.stack([f01_4[:, 0] * sx, f01_4[:, 1] * sy], dim=1)
        f10_scaled = torch.stack([f10_4[:, 0] * sx, f10_4[:, 1] * sy], dim=1)
        packed_4 = torch.cat([f01_scaled, f10_scaled, mask_4, res_4], dim=1)  # [B, 8, H/4, W/4]

        # Full-res luma guide = 0.5 * (luma(prev) + luma(cur))
        luma_w = prev.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        guide_hr = 0.5 * ((prev * luma_w).sum(dim=1, keepdim=True) + (cur * luma_w).sum(dim=1, keepdim=True))
        packed_full = joint_bilateral_upsample(packed_4, guide_hr, sigma=0.06)

        f01 = packed_full[:, 0:2]
        f10 = packed_full[:, 2:4]
        mask_logit = packed_full[:, 4:5]
        res_full = packed_full[:, 5:8]

        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)
        err = (w_a - w_b).abs().mean(dim=1, keepdim=True)
        occ = smoothstep_t(0.02, 0.10, err)
        fail_fade = 1.0 - smoothstep_t(0.24, 0.45, err)
        res_gated = res_full * occ * fail_fade
        mask_sig = torch.sigmoid(mask_logit)
        out = torch.clamp(w_a * mask_sig + w_b * (1.0 - mask_sig) + res_gated, 0.0, 1.0)
        if return_aux:
            return out, f01, f10, w_a, w_b, mask_logit, res_gated
        return out


class FastEncoder(nn.Module):
    """OSFG v4.5 iGPU-first 4-level encoder (4 dispatches total, no heavy 1/2 stage):
    - s4  (1/4 res,  24ch): Conv4x4 stride=4 directly from RGB
    - s8  (1/8 res,  32ch): Conv3x3 stride=2
    - s16 (1/16 res, 40ch): Conv3x3 stride=2
    - s32 (1/32 res, 40ch): Conv3x3 stride=2
    """

    def __init__(self):
        super().__init__()
        self.s4 = nn.Conv2d(3, 24, kernel_size=4, stride=4, padding=0)
        self.s8 = nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1)
        self.s16 = nn.Conv2d(32, 40, kernel_size=3, stride=2, padding=1)
        self.s32 = nn.Conv2d(40, 40, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f4 = F.leaky_relu(self.s4(x), 0.1, inplace=True)
        f8 = F.leaky_relu(self.s8(f4), 0.1, inplace=True)
        f16 = F.leaky_relu(self.s16(f8), 0.1, inplace=True)
        f32 = F.leaky_relu(self.s32(f16), 0.1, inplace=True)
        return f4, f8, f16, f32


class FastDecBlock(nn.Module):
    """Zero-MoE compact IFR decoder block:
    in_proj (1x1) -> DW3x3 (d=1 or 2) -> PW1x1 + LeakyReLU + residual (+h) -> out_conv (3x3 or 1x1).
    """

    def __init__(self, cin: int, cmid: int, cout: int, dw_dilation: int = 1, out_k: int = 1, small_delta_init: bool = False):
        super().__init__()
        self.in_proj = nn.Conv2d(cin, cmid, 1)
        self.dw = nn.Conv2d(cmid, cmid, 3, padding=dw_dilation, dilation=dw_dilation, groups=cmid)
        self.pw = nn.Conv2d(cmid, cmid, 1)
        self.out_conv = nn.Conv2d(cmid, cout, out_k, padding=out_k // 2)
        if small_delta_init:
            with torch.no_grad():
                self.out_conv.weight[:5].mul_(0.1)
                self.out_conv.bias[:5].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.in_proj(x), 0.1, inplace=True)
        r = F.leaky_relu(self.pw(self.dw(h)), 0.1, inplace=True)
        return self.out_conv(h + r)


class FlowFastNet(nn.Module):
    """OSFG v4.5 (FSNW v10) — Intel Iris Xe 720p/1080p real-time architecture (~65k params, 17 flow dispatches):
    - 4-level FastEncoder (1/4, 1/8, 1/16, 1/32) with Conv4x4 stride-4 stem (no 1/2 stage)
    - 4-level zero-MoE FastDecBlock:
        d32 (corr d=1,2,4,8 -> +-256px) -> d16 (warped 3x3 corr) -> d8 (fused) -> d4 (fused)
    - 1/4-res PostWarpSynthHead + hardware-bilinear upsample (exact 1:1 parity with D3D12 fast warp)
    """

    def __init__(self):
        super().__init__()
        self.experts = 1
        self.onnx_export = False
        self.enc = FastEncoder()
        # 1/32: fa(40) + fb(40) + corr_d1,2,4,8(36) + t(1) = 117 -> p(5) + ctx(16) = 21
        self.d32 = FastDecBlock(117, 32, 21, dw_dilation=2, out_k=3, small_delta_init=True)
        # 1/16: wfa(40) + wfb(40) + ctx(16) + prior(5) + t(1) + corr_w(9) = 111 -> delta(5) + ctx(16) = 21
        self.d16 = FastDecBlock(111, 32, 21, dw_dilation=2, out_k=3, small_delta_init=True)
        # 1/8:  wfa(32) + wfb(32) + ctx(16) + prior(5) + t(1) = 86 -> delta(5) + ctx(16) = 21
        self.d8 = FastDecBlock(86, 32, 21, dw_dilation=1, out_k=1, small_delta_init=True)
        # 1/4:  wfa(24) + wfb(24) + ctx(16) + prior(5) + t(1) = 70 -> delta(5) + ctx(16) = 21
        self.d4 = FastDecBlock(70, 24, 21, dw_dilation=1, out_k=1, small_delta_init=True)
        # Post-warp 1/4 synth head: wa4(3)+wb4(3)+err4(3)+f01(2)+f10(2)+mask(1)+z4(16) = 30 -> 4
        self.synth = PostWarpSynthHead(30, 16)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, t: torch.Tensor, return_aux: bool = False, return_ms: bool = False):
        b, _, h, w = prev.shape
        fa4, fa8, fa16, fa32 = self.enc(prev)
        fb4, fb8, fb16, fb32 = self.enc(cur)

        # Level 1/32 (wide receptive field: d=1,2,4,8 local corr -> +-256px at flow res)
        na32, nb32 = l2_norm_feat(fa32), l2_norm_feat(fb32)
        t32 = t.view(b, 1, 1, 1).expand(b, 1, fa32.shape[2], fa32.shape[3])
        x32 = torch.cat([
            fa32, fb32,
            local_corr(na32, nb32, 1),
            local_corr(na32, nb32, 2),
            local_corr(na32, nb32, 4),
            local_corr(na32, nb32, 8),
            t32,
        ], dim=1)
        o32 = self.d32(x32)
        p32, z32 = o32[:, :5], o32[:, 5:]

        # Level 1/16 (warped 3x3 local correlation)
        p16_up = flow_upsample_ratio(p32, fa16.shape[-2:])
        z16_up = F.interpolate(z32, size=fa16.shape[-2:], mode="bilinear", align_corners=False)
        f01_16, f10_16 = p16_up[:, 0:2], p16_up[:, 2:4]
        wfa16 = warp(fa16, f01_16, self.onnx_export)
        wfb16 = warp(fb16, f10_16, self.onnx_export)
        na16, nb16 = l2_norm_feat(fa16), l2_norm_feat(fb16)
        corr16 = local_corr_warped(na16, nb16, f01_16, f10_16, self.onnx_export)
        t16 = t.view(b, 1, 1, 1).expand(b, 1, fa16.shape[2], fa16.shape[3])
        o16 = self.d16(torch.cat([wfa16, wfb16, z16_up, p16_up, t16, corr16], dim=1))
        p16 = torch.cat([f01_16 + o16[:, 0:2], f10_16 + o16[:, 2:4], p16_up[:, 4:5] + o16[:, 4:5]], dim=1)
        z16 = o16[:, 5:]

        # Level 1/8
        p8_up = flow_upsample_ratio(p16, fa8.shape[-2:])
        z8_up = F.interpolate(z16, size=fa8.shape[-2:], mode="bilinear", align_corners=False)
        f01_8, f10_8 = p8_up[:, 0:2], p8_up[:, 2:4]
        wfa8 = warp(fa8, f01_8, self.onnx_export)
        wfb8 = warp(fb8, f10_8, self.onnx_export)
        t8 = t.view(b, 1, 1, 1).expand(b, 1, fa8.shape[2], fa8.shape[3])
        o8 = self.d8(torch.cat([wfa8, wfb8, z8_up, p8_up, t8], dim=1))
        p8 = torch.cat([f01_8 + o8[:, 0:2], f10_8 + o8[:, 2:4], p8_up[:, 4:5] + o8[:, 4:5]], dim=1)
        z8 = o8[:, 5:]

        # Level 1/4
        p4_up = flow_upsample_ratio(p8, fa4.shape[-2:])
        z4_up = F.interpolate(z8, size=fa4.shape[-2:], mode="bilinear", align_corners=False)
        f01_4, f10_4 = p4_up[:, 0:2], p4_up[:, 2:4]
        wfa4 = warp(fa4, f01_4, self.onnx_export)
        wfb4 = warp(fb4, f10_4, self.onnx_export)
        t4 = t.view(b, 1, 1, 1).expand(b, 1, fa4.shape[2], fa4.shape[3])
        o4 = self.d4(torch.cat([wfa4, wfb4, z4_up, p4_up, t4], dim=1))
        f01_4 = f01_4 + o4[:, 0:2]
        f10_4 = f10_4 + o4[:, 2:4]
        mask_4 = p4_up[:, 4:5] + o4[:, 4:5]
        z4 = o4[:, 5:]

        # Post-Warp Mini-Synth Head at 1/4
        h4, w4 = fa4.shape[2], fa4.shape[3]
        prev4 = F.interpolate(prev.float(), size=(h4, w4), mode="bilinear", align_corners=False)
        cur4 = F.interpolate(cur.float(), size=(h4, w4), mode="bilinear", align_corners=False)
        wa4 = warp(prev4, f01_4, self.onnx_export)
        wb4 = warp(cur4, f10_4, self.onnx_export)
        err4 = (wa4 - wb4).abs()
        syn_in = torch.cat([wa4, wb4, err4, f01_4 * 0.1, f10_4 * 0.1, mask_4, z4], dim=1)
        syn_out = self.synth(syn_in)
        mask_4 = mask_4 + syn_out[:, 0:1]
        res_4 = 0.25 * torch.tanh(syn_out[:, 1:4])

        # Exact hardware-bilinear upsample (1/4 -> 1/1) matching D3D12 fast warp 1:1
        sx = float(w) / float(max(1, w4))
        sy = float(h) / float(max(1, h4))
        f01_scaled = torch.stack([f01_4[:, 0] * sx, f01_4[:, 1] * sy], dim=1)
        f10_scaled = torch.stack([f10_4[:, 0] * sx, f10_4[:, 1] * sy], dim=1)
        packed_4 = torch.cat([f01_scaled, f10_scaled, mask_4, res_4], dim=1)
        packed_full = F.interpolate(packed_4, size=(h, w), mode="bilinear", align_corners=False)

        f01 = packed_full[:, 0:2]
        f10 = packed_full[:, 2:4]
        mask_logit = packed_full[:, 4:5]
        res_full = packed_full[:, 5:8]

        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)
        err = (w_a - w_b).abs().mean(dim=1, keepdim=True)
        occ = smoothstep_t(0.02, 0.10, err)
        fail_fade = 1.0 - smoothstep_t(0.24, 0.45, err)
        res_gated = res_full * occ * fail_fade
        mask_sig = torch.sigmoid(mask_logit)
        out = torch.clamp(w_a * mask_sig + w_b * (1.0 - mask_sig) + res_gated, 0.0, 1.0)
        if return_aux:
            if return_ms:
                ms_flows = (
                    p32[:, 0:4],
                    p16[:, 0:4],
                    p8[:, 0:4],
                    torch.cat([f01_4, f10_4], dim=1),
                )
                return out, f01, f10, w_a, w_b, mask_logit, res_gated, ms_flows
            return out, f01, f10, w_a, w_b, mask_logit, res_gated
        return out


def _warp_hlsl(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Exact HLSL SampleLevel(gLinearClamp, (tid.xy + 0.5 + flow) / size, 0) parity (align_corners=False)."""
    b, _, h, w = x.shape
    flow = flow.float()
    gx, gy = _get_grid(h, w, x.device, flow.dtype)
    nx = (gx + 0.5 + flow[:, 0]) * (2.0 / float(max(1, w))) - 1.0
    ny = (gy + 0.5 + flow[:, 1]) * (2.0 / float(max(1, h))) - 1.0
    grid = torch.stack((nx, ny), dim=-1)
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


def local_corr_warped_hlsl(
    fa: torch.Tensor,
    fb: torch.Tensor,
    f01: torch.Tensor,
    f10: torch.Tensor,
) -> torch.Tensor:
    """Exact 1:1 parity with ifrnet_dec.hlsl:155-216 (warp raw features FIRST, then L2-normalize with rsqrt(sq + 1e-4))."""
    wfa = _warp_hlsl(fa, f01)
    na = wfa * torch.rsqrt((wfa * wfa).sum(dim=1, keepdim=True) + 1e-4)
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                wfb = _warp_hlsl(fb, f10)
            else:
                off = f10.new_tensor([float(dx), float(dy)]).view(1, 2, 1, 1)
                wfb = _warp_hlsl(fb, f10 + off)
            nb = wfb * torch.rsqrt((wfb * wfb).sum(dim=1, keepdim=True) + 1e-4)
            out.append((na * nb).sum(dim=1, keepdim=True))
    return torch.cat(out, dim=1)


def sample_rgb_at_quarter_hlsl(rgb_full: torch.Tensor, flow4: torch.Tensor) -> torch.Tensor:
    """Exact 1:1 parity with ifrnet_synth.hlsl:64-67 (direct full-res RGB bilinear sample at quarter-res UV)."""
    _, _, h4, w4 = flow4.shape
    flow4 = flow4.float()
    gx, gy = _get_grid(h4, w4, rgb_full.device, flow4.dtype)
    nx = (gx + 0.5 + flow4[:, 0]) * (2.0 / float(max(1, w4))) - 1.0
    ny = (gy + 0.5 + flow4[:, 1]) * (2.0 / float(max(1, h4))) - 1.0
    grid = torch.stack((nx, ny), dim=-1)
    return F.grid_sample(rgb_full.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


class FlowFastNetTemporal(nn.Module):
    """OSFG v4.6 Temporal (FSNW v11) — FlowFastNet + 1/32 temporal flow prior (~65,176 params, +160 weights).
    d32 input (122ch -> 31 vec4 slices, exact 1:1 with CS_BuildInputD32Temp in ifrnet_d32_temp.hlsl):
        [fa32(40), fb32(40), corr_d1,2,4,8(36), t(1), prev_flow32(4), has_prev(1)]
    """

    def __init__(self):
        super().__init__()
        self.experts = 1
        self.onnx_export = False
        self.enc = FastEncoder()
        # 1/32: fa(40) + fb(40) + corr_d1,2,4,8(36) + t(1) + prev_flow(4) + has_prev(1) = 122 -> p(5) + ctx(16) = 21
        self.d32 = FastDecBlock(122, 32, 21, dw_dilation=2, out_k=3, small_delta_init=True)
        # 1/16, 1/8, 1/4, synth identical to FlowFastNet (FSNW v10)
        self.d16 = FastDecBlock(111, 32, 21, dw_dilation=2, out_k=3, small_delta_init=True)
        self.d8 = FastDecBlock(86, 32, 21, dw_dilation=1, out_k=1, small_delta_init=True)
        self.d4 = FastDecBlock(70, 24, 21, dw_dilation=1, out_k=1, small_delta_init=True)
        self.synth = PostWarpSynthHead(30, 16)

    @staticmethod
    def _perturb_temporal_prior(
        flow32: torch.Tensor,
        has_prev_prob: float = 0.65,
        noise_scale: float = 1.0,
        fail_prob: float = 0.04,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build realistic runtime temporal prior with curriculum-scaled drift, reversals, camera stops, and scene cuts."""
        b, _, h32, w32 = flow32.shape
        dev = flow32.device
        dt = flow32.dtype
        has_mask = (torch.rand((b, 1, 1, 1), device=dev) < has_prev_prob).to(dtype=dt)
        # Scale jitter + spatially correlated low-frequency surface drift + small fine jitter
        s_span = 0.12 * noise_scale
        scale = ((1.0 - s_span) + (2.0 * s_span) * torch.rand((b, 1, 1, 1), device=dev)).to(dtype=dt)
        lh, lw = max(2, h32 // 4), max(2, w32 // 4)
        low_noise = torch.randn((b, 4, lh, lw), device=dev, dtype=torch.float32) * (0.12 * noise_scale)
        corr_noise = F.interpolate(low_noise, size=(h32, w32), mode="bilinear", align_corners=False).to(dtype=dt)
        fine_noise = torch.randn((b, 4, h32, w32), device=dev, dtype=dt) * (0.04 * noise_scale)
        prior = flow32.to(dtype=dt) * scale + corr_noise + fine_noise

        # Diverse failure-mode priors so d32 always cross-checks memory against correlation:
        # fail_prob each for reversal, stale-zero (camera started from rest), and random scene-cut outlier
        u = torch.rand((b, 1, 1, 1), device=dev)
        rev_mask = (u < fail_prob).to(dtype=dt)
        zero_mask = ((u >= fail_prob) & (u < 2.0 * fail_prob)).to(dtype=dt)
        cut_mask = ((u >= 2.0 * fail_prob) & (u < 3.0 * fail_prob)).to(dtype=dt)
        rand_vec = ((torch.rand((b, 2, 1, 1), device=dev) * 2.0 - 1.0) * 3.0).to(dtype=dt)
        rand_cut = torch.cat([rand_vec, -rand_vec], dim=1).expand(b, 4, h32, w32)
        prior = prior * (1.0 - rev_mask) + (-prior) * rev_mask
        prior = prior * (1.0 - zero_mask)
        prior = prior * (1.0 - cut_mask) + rand_cut * cut_mask
        prior = (prior * has_mask).clamp(-8.0, 8.0)
        has_prev32 = has_mask.expand(b, 1, h32, w32)
        return prior, has_prev32

    @torch.no_grad()
    def predict_d32_step(
        self,
        prev: torch.Tensor,
        cur: torch.Tensor,
        t: torch.Tensor,
        prev_flow32: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        flow_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Fast encoder + d32 pass only (for multi-step recurrent temporal rollout without teacher)."""
        b = prev.shape[0]
        if flow_hw is not None and (prev.shape[2] != flow_hw[0] or prev.shape[3] != flow_hw[1]):
            enc_p = F.interpolate(prev, size=flow_hw, mode="bilinear", align_corners=False)
            enc_c = F.interpolate(cur, size=flow_hw, mode="bilinear", align_corners=False)
        else:
            enc_p, enc_c = prev, cur
        _, _, _, fa32 = self.enc(enc_p)
        _, _, _, fb32 = self.enc(enc_c)
        h32, w32 = fa32.shape[2], fa32.shape[3]
        na32, nb32 = l2_norm_feat(fa32), l2_norm_feat(fb32)
        t32 = t.view(b, 1, 1, 1).expand(b, 1, h32, w32)
        if prev_flow32 is None:
            pf32 = fa32.new_zeros((b, 4, h32, w32))
            hp32 = fa32.new_zeros((b, 1, h32, w32))
        else:
            pf32 = prev_flow32.to(dtype=fa32.dtype, device=fa32.device)
            if pf32.shape[-2:] != (h32, w32):
                pf32 = F.interpolate(pf32, size=(h32, w32), mode="bilinear", align_corners=False)
            if has_prev is None:
                hp32 = fa32.new_ones((b, 1, h32, w32))
            else:
                hp = has_prev.to(dtype=fa32.dtype, device=fa32.device)
                if hp.ndim < 4:
                    hp = hp.view(b, 1, 1, 1)
                hp32 = hp.expand(b, 1, h32, w32)
            pf32 = (pf32 * hp32).clamp(-8.0, 8.0)
        x32 = torch.cat([
            fa32, fb32,
            local_corr(na32, nb32, 1),
            local_corr(na32, nb32, 2),
            local_corr(na32, nb32, 4),
            local_corr(na32, nb32, 8),
            t32, pf32, hp32,
        ], dim=1)
        return self.d32(x32)[:, :4].detach()

    def forward(
        self,
        prev: torch.Tensor,
        cur: torch.Tensor,
        t: torch.Tensor,
        return_aux: bool = False,
        return_ms: bool = False,
        prev_flow32: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        self_temporal_train: bool = False,
        flow_hw: tuple[int, int] | None = None,
        temp_has_prob: float = 0.65,
        temp_noise_scale: float = 1.0,
        temp_fail_prob: float = 0.04,
    ):
        b, _, h, w = prev.shape
        if flow_hw is not None and (h != flow_hw[0] or w != flow_hw[1]):
            enc_prev = F.interpolate(prev, size=flow_hw, mode="bilinear", align_corners=False)
            enc_cur = F.interpolate(cur, size=flow_hw, mode="bilinear", align_corners=False)
        else:
            enc_prev, enc_cur = prev, cur
        fa4, fa8, fa16, fa32 = self.enc(enc_prev)
        fb4, fb8, fb16, fb32 = self.enc(enc_cur)

        # Level 1/32 (wide receptive field: d=1,2,4,8 local corr -> +-256px at flow res + temporal prior)
        h32, w32 = fa32.shape[2], fa32.shape[3]
        na32, nb32 = l2_norm_feat(fa32), l2_norm_feat(fb32)
        t32 = t.view(b, 1, 1, 1).expand(b, 1, h32, w32)
        base32 = torch.cat([
            fa32, fb32,
            local_corr(na32, nb32, 1),
            local_corr(na32, nb32, 2),
            local_corr(na32, nb32, 4),
            local_corr(na32, nb32, 8),
            t32,
        ], dim=1)

        if prev_flow32 is None:
            if self_temporal_train and self.training:
                # Teacher-free self-prior on real triplets: reuse already-computed base32 for a cheap detached cold d32 pass
                with torch.no_grad():
                    z_pf = fa32.new_zeros((b, 4, h32, w32))
                    z_hp = fa32.new_zeros((b, 1, h32, w32))
                    cold_p32 = self.d32(torch.cat([base32, z_pf, z_hp], dim=1))[:, :4].detach()
                    pf32, hp32 = self._perturb_temporal_prior(
                        cold_p32,
                        has_prev_prob=temp_has_prob,
                        noise_scale=temp_noise_scale,
                        fail_prob=temp_fail_prob,
                    )
            else:
                pf32 = fa32.new_zeros((b, 4, h32, w32))
                hp32 = fa32.new_zeros((b, 1, h32, w32))
        else:
            pf32 = prev_flow32.to(dtype=fa32.dtype, device=fa32.device)
            if pf32.shape[-2:] != (h32, w32):
                pf32 = F.interpolate(pf32, size=(h32, w32), mode="bilinear", align_corners=False)
            if has_prev is None:
                hp32 = fa32.new_ones((b, 1, h32, w32))
            else:
                hp = has_prev.to(dtype=fa32.dtype, device=fa32.device)
                if hp.ndim < 4:
                    hp = hp.view(b, 1, 1, 1)
                hp32 = hp.expand(b, 1, h32, w32)
            pf32 = (pf32 * hp32).clamp(-8.0, 8.0)

        x32 = torch.cat([base32, pf32, hp32], dim=1)
        o32 = self.d32(x32)
        p32, z32 = o32[:, :5], o32[:, 5:]

        # Level 1/16 (warped 3x3 local correlation — exact 1:1 HLSL parity: warp raw -> L2-norm)
        p16_up = flow_upsample_ratio(p32, fa16.shape[-2:])
        z16_up = F.interpolate(z32, size=fa16.shape[-2:], mode="bilinear", align_corners=False)
        f01_16, f10_16 = p16_up[:, 0:2], p16_up[:, 2:4]
        wfa16 = _warp_hlsl(fa16, f01_16).to(dtype=fa16.dtype)
        wfb16 = _warp_hlsl(fb16, f10_16).to(dtype=fb16.dtype)
        corr16 = local_corr_warped_hlsl(fa16, fb16, f01_16, f10_16).to(dtype=fa16.dtype)
        t16 = t.view(b, 1, 1, 1).expand(b, 1, fa16.shape[2], fa16.shape[3])
        o16 = self.d16(torch.cat([wfa16, wfb16, z16_up, p16_up, t16, corr16], dim=1))
        p16 = torch.cat([f01_16 + o16[:, 0:2], f10_16 + o16[:, 2:4], p16_up[:, 4:5] + o16[:, 4:5]], dim=1)
        z16 = o16[:, 5:]

        # Level 1/8
        p8_up = flow_upsample_ratio(p16, fa8.shape[-2:])
        z8_up = F.interpolate(z16, size=fa8.shape[-2:], mode="bilinear", align_corners=False)
        f01_8, f10_8 = p8_up[:, 0:2], p8_up[:, 2:4]
        wfa8 = warp(fa8, f01_8, self.onnx_export)
        wfb8 = warp(fb8, f10_8, self.onnx_export)
        t8 = t.view(b, 1, 1, 1).expand(b, 1, fa8.shape[2], fa8.shape[3])
        o8 = self.d8(torch.cat([wfa8, wfb8, z8_up, p8_up, t8], dim=1))
        p8 = torch.cat([f01_8 + o8[:, 0:2], f10_8 + o8[:, 2:4], p8_up[:, 4:5] + o8[:, 4:5]], dim=1)
        z8 = o8[:, 5:]

        # Level 1/4
        p4_up = flow_upsample_ratio(p8, fa4.shape[-2:])
        z4_up = F.interpolate(z8, size=fa4.shape[-2:], mode="bilinear", align_corners=False)
        f01_4, f10_4 = p4_up[:, 0:2], p4_up[:, 2:4]
        wfa4 = warp(fa4, f01_4, self.onnx_export)
        wfb4 = warp(fb4, f10_4, self.onnx_export)
        t4 = t.view(b, 1, 1, 1).expand(b, 1, fa4.shape[2], fa4.shape[3])
        o4 = self.d4(torch.cat([wfa4, wfb4, z4_up, p4_up, t4], dim=1))
        f01_4 = f01_4 + o4[:, 0:2]
        f10_4 = f10_4 + o4[:, 2:4]
        mask_4 = p4_up[:, 4:5] + o4[:, 4:5]
        z4 = o4[:, 5:]

        # Post-Warp Mini-Synth Head at 1/4 — exact 1:1 HLSL parity (direct full-res RGB sample at quarter-res UV)
        h4, w4 = fa4.shape[2], fa4.shape[3]
        wa4 = sample_rgb_at_quarter_hlsl(prev, f01_4)
        wb4 = sample_rgb_at_quarter_hlsl(cur, f10_4)
        err4 = (wa4 - wb4).abs()
        syn_in = torch.cat([wa4, wb4, err4, f01_4 * 0.1, f10_4 * 0.1, mask_4, z4], dim=1)
        syn_out = self.synth(syn_in)
        mask_4 = mask_4 + syn_out[:, 0:1]
        res_4 = 0.25 * torch.tanh(syn_out[:, 1:4])

        # Exact hardware-bilinear upsample (1/4 -> 1/1) matching D3D12 fast warp 1:1
        sx = float(w) / float(max(1, w4))
        sy = float(h) / float(max(1, h4))
        f01_scaled = torch.stack([f01_4[:, 0] * sx, f01_4[:, 1] * sy], dim=1)
        f10_scaled = torch.stack([f10_4[:, 0] * sx, f10_4[:, 1] * sy], dim=1)
        packed_4 = torch.cat([f01_scaled, f10_scaled, mask_4, res_4], dim=1)
        packed_full = F.interpolate(packed_4, size=(h, w), mode="bilinear", align_corners=False)

        f01 = packed_full[:, 0:2]
        f10 = packed_full[:, 2:4]
        mask_logit = packed_full[:, 4:5]
        res_full = packed_full[:, 5:8]

        w_a = warp(prev, f01, self.onnx_export)
        w_b = warp(cur, f10, self.onnx_export)
        err = (w_a - w_b).abs().mean(dim=1, keepdim=True)
        occ = smoothstep_t(0.02, 0.10, err)
        fail_fade = 1.0 - smoothstep_t(0.24, 0.45, err)
        res_gated = res_full * occ * fail_fade
        mask_sig = torch.sigmoid(mask_logit)
        out = torch.clamp(w_a * mask_sig + w_b * (1.0 - mask_sig) + res_gated, 0.0, 1.0)
        if return_aux:
            if return_ms:
                ms_flows = (
                    p32[:, 0:4],
                    p16[:, 0:4],
                    p8[:, 0:4],
                    torch.cat([f01_4, f10_4], dim=1),
                )
                return out, f01, f10, w_a, w_b, mask_logit, res_gated, ms_flows
            return out, f01, f10, w_a, w_b, mask_logit, res_gated
        return out

def build_or_open_ssd_cache(all_dirs: list[Path], cache_dir: Path) -> tuple[Path, tuple[int, ...]]:
    bin_path = cache_dir / "_cache_uint8.bin"
    meta_path = cache_dir / "_cache_meta.json"
    sig_first = str(all_dirs[0].relative_to(cache_dir)) if all_dirs else ""
    sig_last = str(all_dirs[-1].relative_to(cache_dir)) if all_dirs else ""
    if bin_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("count") == len(all_dirs)
            and meta.get("first") == sig_first
            and meta.get("last") == sig_last
        ):
            return bin_path, tuple(meta["shape"])

    sample_p = all_dirs[0] / "frame0.jpg"
    if not sample_p.exists():
        sample_p = all_dirs[0] / "frame0.png"
    sample = cv2.imdecode(np.fromfile(str(sample_p), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w, c = sample.shape
    shape = (len(all_dirs), 3, h, w, c)
    gb = (np.prod(shape) / (1024 ** 3))
    print(f"Building SSD uint8 memmap cache ({len(all_dirs)} triplets, {gb:.2f} GB) -> {bin_path}", flush=True)
    mm = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=shape)
    for i, d in enumerate(tqdm(all_dirs, desc="Caching triplets", unit="clip", dynamic_ncols=True)):
        for j, stem in enumerate(("frame0", "frame1", "frame2")):
            fp = d / f"{stem}.jpg"
            if not fp.exists():
                fp = d / f"{stem}.png"
            img = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)
            mm[i, j] = img
    mm.flush()
    del mm
    meta_path.write_text(json.dumps({"count": len(all_dirs), "shape": list(shape), "first": sig_first, "last": sig_last}), encoding="utf-8")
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
        self._fh = None
        self._item_bytes = int(np.prod(cache_shape[1:])) if cache_shape is not None else 0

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
            if self._fh is None:
                self._fh = open(self.cache_bin, "rb")
            self._fh.seek(real_idx * self._item_bytes)
            raw = self._fh.read(self._item_bytes)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.cache_shape[1:]).copy()
            f0 = torch.from_numpy(arr[0])
            f1 = torch.from_numpy(arr[1])
            f2 = torch.from_numpy(arr[2])
            return f0, f1, f2
        d = self.dirs[real_idx]
        def pick(stem: str) -> Path:
            p = d / f"{stem}.jpg"
            return p if p.exists() else (d / f"{stem}.png")
        return (
            self._load_png(pick("frame0")),
            self._load_png(pick("frame1")),
            self._load_png(pick("frame2")),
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
    valid_a: torch.Tensor | None = None,
    valid_b: torch.Tensor | None = None,
    vis_w: float = 0.35,
    bimodal_w: float = 0.10,
) -> torch.Tensor:
    """Absolute-confidence occlusion mask supervision + symmetric oracle warp + exact pan visibility (0 GPU sync)."""
    charb_a = torch.sqrt((w_a - gt).pow(2) + 1e-6).mean(dim=1, keepdim=True)
    charb_b = torch.sqrt((w_b - gt).pow(2) + 1e-6).mean(dim=1, keepdim=True)
    ml = mask_logit.float()
    ms = torch.sigmoid(ml)

    if valid_a is not None and valid_b is not None:
        # Exact geometric visibility on pure synthetic pans (teacher-free occlusion supervision!)
        only_a = valid_a * (1.0 - valid_b)
        only_b = valid_b * (1.0 - valid_a)
        any_v = torch.maximum(valid_a, valid_b)
        conf = (only_a + only_b).float()
        target_a = only_a.float()
        denom = conf.sum().clamp_min(0.05 * float(conf.numel()))
        bce = F.binary_cross_entropy_with_logits(ml, target_a, reduction="none")
        vis_loss = (bce * conf).sum() / denom
        bimodal = (ms * (1.0 - ms) * conf).sum() / denom
        # Hard & individual warp losses strictly on valid pixels
        hard_map = torch.where(only_a > 0.5, charb_a, torch.where(only_b > 0.5, charb_b, torch.minimum(charb_a, charb_b)))
        hard_l1 = (hard_map * any_v).sum() / any_v.sum().clamp_min(1.0)
        va_den = valid_a.sum().clamp_min(0.05 * float(valid_a.numel()))
        vb_den = valid_b.sum().clamp_min(0.05 * float(valid_b.numel()))
        indiv_warp = 0.5 * ((valid_a * charb_a).sum() / va_den + (valid_b * charb_b).sum() / vb_den)
    else:
        with torch.no_grad():
            ea = (w_a - gt).abs().mean(dim=1, keepdim=True)
            eb = (w_b - gt).abs().mean(dim=1, keepdim=True)
            target_a = (ea < eb).float()
            gap = (ea - eb).abs()
            best = torch.minimum(ea, eb)
            # Dead-zone (0.005) + quality gate; absolute floor prevents noise amplification & removes GPU->CPU sync
            conf = ((gap - 0.005) / 0.045).clamp(0.0, 1.0) * torch.exp(-best / 0.06)
            # Conservative co-visibility: do not treat two bad warps as co-visible (keep 0.10 floor for hard motion)
            co_vis = torch.exp(-torch.maximum(ea, eb) / 0.12).clamp_min(0.10)
            v_a = co_vis * (1.0 - conf * (1.0 - target_a))
            v_b = co_vis * (1.0 - conf * target_a)
        denom = conf.sum().clamp_min(0.01 * float(conf.numel()))
        bce = F.binary_cross_entropy_with_logits(ml, target_a, reduction="none")
        vis_loss = (bce * conf).sum() / denom
        bimodal = (ms * (1.0 - ms) * conf).sum() / denom
        # Symmetric oracle selection (equal gradient to A & B on ties)
        hard_l1 = torch.minimum(charb_a, charb_b).mean()
        indiv_warp = 0.5 * ((v_a * charb_a).mean() + (v_b * charb_b).mean())

    return vis_w * vis_loss + 0.30 * hard_l1 + 0.15 * indiv_warp + bimodal_w * bimodal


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


def census_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Illumination-invariant 3x3 Census loss (stays sharp in dark Cyberpunk interiors)."""
    p = pred.float().mean(dim=1, keepdim=True)
    g = gt.float().mean(dim=1, keepdim=True)
    p_pad = F.pad(p, (1, 1, 1, 1), mode="replicate")
    g_pad = F.pad(g, (1, 1, 1, 1), mode="replicate")
    h, w = p.shape[2], p.shape[3]
    loss = p.new_zeros(())
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            dp = p_pad[:, :, dy:dy + h, dx:dx + w] - p
            dg = g_pad[:, :, dy:dy + h, dx:dx + w] - g
            tp = dp / torch.sqrt(dp * dp + 1e-4)
            tg = dg / torch.sqrt(dg * dg + 1e-4)
            diff = tp - tg
            loss = loss + torch.sqrt(diff * diff + 1e-4).mean()
    return loss * (1.0 / 8.0)


def flow_regularization(f01: torch.Tensor, f10: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Edge-aware TV smoothness + Jacobian folding penalty (prevents 'melted paint' blobs)."""
    # Compute at 1/2 res for speed and better spatial support
    f01_h = F.avg_pool2d(f01.float(), 2) * 0.5
    f10_h = F.avg_pool2d(f10.float(), 2) * 0.5
    gt_h = F.avg_pool2d(gt.float(), 2)

    gx_img = (gt_h[:, :, :, 1:] - gt_h[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    gy_img = (gt_h[:, :, 1:, :] - gt_h[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    wx = torch.exp(-10.0 * gx_img)
    wy = torch.exp(-10.0 * gy_img)

    tv = gt.new_zeros(())
    fold = gt.new_zeros(())
    for f in (f01_h, f10_h):
        dfx_dx = f[:, 0:1, :, 1:] - f[:, 0:1, :, :-1]
        dfy_dx = f[:, 1:2, :, 1:] - f[:, 1:2, :, :-1]
        dfx_dy = f[:, 0:1, 1:, :] - f[:, 0:1, :-1, :]
        dfy_dy = f[:, 1:2, 1:, :] - f[:, 1:2, :-1, :]
        tv = tv + (wx * (dfx_dx.abs() + dfy_dx.abs())).mean() + (wy * (dfx_dy.abs() + dfy_dy.abs())).mean()
        # Folding occurs when dfx/dx <= -1 or dfy/dy <= -1 (many output pixels collapse to 1 source pixel)
        fold = fold + F.relu(-0.85 - dfx_dx).mean() + F.relu(-0.85 - dfy_dy).mean()

    # Midpoint linear-motion symmetry prior in M-frame coordinates: f01(M->A) ≈ -f10(M->B)
    sym = F.smooth_l1_loss(f01_h + f10_h, torch.zeros_like(f01_h), beta=1.5)
    return 0.020 * tv + 0.06 * fold + 0.004 * sym


def shift_binary_mask_batch(mask_1x1: torch.Tensor, shifts: list[tuple[int, int]], sign: int = 1) -> torch.Tensor:
    """Sample static [1,1,H,W] mask at (x + sign*dx, y + sign*dy) for each batch item via pure indexing (0 grid_sample)."""
    b = len(shifts)
    _, _, h, w = mask_1x1.shape
    out = torch.zeros((b, 1, h, w), device=mask_1x1.device, dtype=mask_1x1.dtype)
    for bi, (dx0, dy0) in enumerate(shifts):
        dx, dy = sign * dx0, sign * dy0
        dy_dst0, dy_dst1 = max(0, -dy), min(h, h - dy)
        dy_src0, dy_src1 = max(0, dy), min(h, h + dy)
        dx_dst0, dx_dst1 = max(0, -dx), min(w, w - dx)
        dx_src0, dx_src1 = max(0, dx), min(w, w + dx)
        if dy_dst1 > dy_dst0 and dx_dst1 > dx_dst0:
            out[bi, 0, dy_dst0:dy_dst1, dx_dst0:dx_dst1] = mask_1x1[0, 0, dy_src0:dy_src1, dx_src0:dx_src1]
    return out


def make_synthetic_pan_batch(
    prev: torch.Tensor, cur: torch.Tensor, gt: torch.Tensor, pure_pan: bool, pan_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, list[tuple[int, int]] | None]:
    """Create fast camera pan on GPU with independent per-sample (dx, dy), single H2D shift transfer, and exact warp visibility."""
    b, _, h, w = gt.shape
    ch = ((int(h * 0.82)) // 32) * 32
    cw = ((int(w * 0.82)) // 32) * 32
    max_dy = (h - ch) // 2
    max_dx = (w - cw) // 2
    if max_dx < 8 or max_dy < 8:
        return prev, cur, gt, None, None, None, None, None

    cur_dx = max(8, int(max_dx * pan_scale))
    cur_dy = max(8, int(max_dy * pan_scale))
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    gt_c = gt[:, :, y0:y0 + ch, x0:x0 + cw]

    # Independent per-sample (dx, dy) across the batch (preserves small & large shifts)
    src_a, src_b = (gt, gt) if pure_pan else (prev, cur)
    lim_x = cur_dx if pure_pan else max(8, cur_dx // 2)
    lim_y = cur_dy if pure_pan else max(8, cur_dy // 2)
    shifts: list[tuple[int, int]] = [(random.randint(-lim_x, lim_x), random.randint(-lim_y, lim_y)) for _ in range(b)]
    prev_list, cur_list = [], []
    va_list, vb_list = [], []
    if pure_pan:
        xs = torch.arange(cw, device=gt.device).view(1, 1, 1, cw)
        ys = torch.arange(ch, device=gt.device).view(1, 1, ch, 1)
    for bi, (dx, dy) in enumerate(shifts):
        prev_list.append(src_a[bi:bi + 1, :, y0 - dy:y0 - dy + ch, x0 - dx:x0 - dx + cw])
        cur_list.append(src_b[bi:bi + 1, :, y0 + dy:y0 + dy + ch, x0 + dx:x0 + dx + cw])
        if pure_pan:
            # Exact warp visibility: sampling prev_c at (x+dx, y+dy) and cur_c at (x-dx, y-dy)
            va_list.append(((xs + dx >= 0) & (xs + dx < cw) & (ys + dy >= 0) & (ys + dy < ch)).to(gt.dtype))
            vb_list.append(((xs - dx >= 0) & (xs - dx < cw) & (ys - dy >= 0) & (ys - dy < ch)).to(gt.dtype))
    prev_c = torch.cat(prev_list, dim=0)
    cur_c = torch.cat(cur_list, dim=0)
    if pure_pan:
        shifts_t = torch.tensor(shifts, device=gt.device, dtype=gt.dtype).view(b, 2, 1, 1)
        f01_gt = shifts_t.expand(b, 2, ch, cw).contiguous()
        f10_gt = -f01_gt
        return prev_c, cur_c, gt_c, f01_gt, f10_gt, torch.cat(va_list, dim=0), torch.cat(vb_list, dim=0), shifts
    return prev_c, cur_c, gt_c, None, None, None, None, None


def make_synthetic_seq_batch(
    gt: torch.Tensor, pan_scale: float = 1.0, max_prefix: int = 4
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    list[tuple[int, int]],
] | None:
    """Create multi-step (2/3/5-pair) recurrent temporal sequences on GPU with acceleration, reversal, stop, and scene cuts.
    Prefix pairs [(a_0, b_0), ...] unroll model.predict_d32_step() under no_grad -> feeds final pair (p_a, p_b -> p_gt).
    """
    b, _, h, w = gt.shape
    ch = ((int(h * 0.72)) // 32) * 32
    cw = ((int(w * 0.72)) // 32) * 32
    max_dy = (h - ch) // 2
    max_dx = (w - cw) // 2
    if max_dx < 12 or max_dy < 12 or ch < 64 or cw < 64:
        return None

    lim_x = max(8, int(max_dx * pan_scale))
    lim_y = max(8, int(max_dy * pan_scale))
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2

    # Multi-step rollout length capped by curriculum max_prefix (1 -> 2 -> 4)
    r_len = random.random()
    if max_prefix <= 1:
        n_prefix = 1
    elif max_prefix <= 2:
        n_prefix = 1 if r_len < 0.65 else 2
    else:
        n_prefix = 1 if r_len < 0.60 else (2 if r_len < 0.85 else 4)
    n_prefix = min(n_prefix, max_prefix)

    xs = torch.arange(cw, device=gt.device).view(1, 1, 1, cw)
    ys = torch.arange(ch, device=gt.device).view(1, 1, ch, 1)

    # Store only lightweight integer crop coords (0 bytes VRAM) instead of materializing all prefix RGB pairs!
    pref_step_specs: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(n_prefix)]
    fin_a_l, fin_b_l, fin_gt_l = [], [], []
    va_l, vb_l = [], []
    shifts_fin: list[tuple[int, int]] = []

    half_x = max(4, lim_x // 2)
    half_y = max(4, lim_y // 2)

    for bi in range(b):
        mode = random.random()
        # Generate a bounded multi-step camera trajectory ending at the final pair
        # Anchor shared frame before final pair at (x0, y0)
        vx = random.randint(-half_x, half_x)
        vy = random.randint(-half_y, half_y)

        # Build prefix pairs backward from (x0, y0) so every crop stays strictly inside [0, w-cw] x [0, h-ch]
        cx, cy = x0, y0
        pref_coords: list[tuple[int, int, int, int]] = []  # (ax, ay, bx, by)
        cur_vx, cur_vy = vx, vy
        for _ in range(n_prefix):
            bx, by = cx, cy
            ax = max(0, min(w - cw, bx - 2 * cur_vx))
            ay = max(0, min(h - ch, by - 2 * cur_vy))
            pref_coords.append((ax, ay, bx, by))
            cx, cy = ax, ay
            # Gentle velocity drift along earlier prefix steps (keeps realistic smooth motion)
            cur_vx = max(-half_x, min(half_x, int(round(cur_vx * random.uniform(0.75, 1.25))) + random.randint(-2, 2)))
            cur_vy = max(-half_y, min(half_y, int(round(cur_vy * random.uniform(0.75, 1.25))) + random.randint(-2, 2)))
        pref_coords.reverse()

        # Final pair transition from the last prefix pair's velocity
        last_ax, last_ay, last_bx, last_by = pref_coords[-1]
        prev_dx = (last_bx - last_ax) // 2
        prev_dy = (last_by - last_ay) // 2

        if mode < 0.55:
            dx2 = int(round(prev_dx * random.uniform(0.70, 1.35))) + random.randint(-3, 3)
            dy2 = int(round(prev_dy * random.uniform(0.70, 1.35))) + random.randint(-3, 3)
            dx2 = max(-half_x, min(half_x, dx2))
            dy2 = max(-half_y, min(half_y, dy2))
            src_pref = bi
        elif mode < 0.70:
            dx2, dy2 = -prev_dx, -prev_dy
            src_pref = bi
        elif mode < 0.85:
            if random.random() < 0.65:
                dx2, dy2 = 0, 0
            else:
                dx2, dy2 = prev_dx, prev_dy
                pref_coords = [(x0, y0, x0, y0) for _ in range(n_prefix)]
            src_pref = bi
        else:
            dx2 = random.randint(-half_x, half_x)
            dy2 = random.randint(-half_y, half_y)
            src_pref = (bi + 1) % b if b > 1 else bi

        for pi, (ax, ay, bx, by) in enumerate(pref_coords):
            pref_step_specs[pi].append((src_pref, ax, ay, bx, by))

        fin_a_l.append(gt[bi:bi + 1, :, y0:y0 + ch, x0:x0 + cw])
        fin_gt_l.append(gt[bi:bi + 1, :, y0 + dy2:y0 + dy2 + ch, x0 + dx2:x0 + dx2 + cw])
        fin_b_l.append(gt[bi:bi + 1, :, y0 + 2 * dy2:y0 + 2 * dy2 + ch, x0 + 2 * dx2:x0 + 2 * dx2 + cw])
        shifts_fin.append((dx2, dy2))
        va_l.append(((xs + dx2 >= 0) & (xs + dx2 < cw) & (ys + dy2 >= 0) & (ys + dy2 < ch)).to(gt.dtype))
        vb_l.append(((xs - dx2 >= 0) & (xs - dx2 < cw) & (ys - dy2 >= 0) & (ys - dy2 < ch)).to(gt.dtype))

    prefix_specs = (ch, cw, pref_step_specs)
    shifts_t = torch.tensor(shifts_fin, device=gt.device, dtype=gt.dtype).view(b, 2, 1, 1)
    f01_gt = shifts_t.expand(b, 2, ch, cw).contiguous()
    f10_gt = -f01_gt
    return (
        prefix_specs,
        torch.cat(fin_a_l, dim=0),
        torch.cat(fin_b_l, dim=0),
        torch.cat(fin_gt_l, dim=0),
        f01_gt,
        f10_gt,
        torch.cat(va_l, dim=0),
        torch.cat(vb_l, dim=0),
        shifts_fin,
    )


def apply_static_hud_batch(
    prev: torch.Tensor, cur: torch.Tensor, gt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composite synthetic static screen-space HUD onto (prev, gt, cur).
    Returns (prev, cur, gt, hud_vis[1,1,H,W], hud_opaque[1,1,H,W]) splitting any HUD from fully opaque (alpha=1.0) HUD."""
    b, _, h, w = gt.shape
    hud_rgb = torch.zeros((1, 3, h, w), device=gt.device, dtype=gt.dtype)
    hud_a = torch.zeros((1, 1, h, w), device=gt.device, dtype=gt.dtype)

    def draw_rect(y0: int, x0: int, y1: int, x1: int, color: tuple[float, float, float], alpha: float) -> None:
        y0, x0 = max(0, y0), max(0, x0)
        y1, x1 = min(h, y1), min(w, x1)
        if y1 <= y0 or x1 <= x0:
            return
        c = hud_rgb.new_tensor(color).view(1, 3, 1, 1)
        hud_rgb[:, :, y0:y1, x0:x1] = c
        hud_a[:, :, y0:y1, x0:x1] = alpha

    if random.random() < 0.85:
        mw = random.randint(max(32, w // 10), max(48, w // 6))
        mh = random.randint(max(32, h // 7), max(48, h // 4))
        my0 = random.randint(6, max(8, h // 20))
        mx0 = (w - mw - random.randint(6, max(8, w // 24))) if random.random() < 0.7 else random.randint(6, max(8, w // 24))
        # Semi-transparent minimap backdrop + fully opaque border/markers (alpha=1.0)
        draw_rect(my0, mx0, my0 + mh, mx0 + mw, (0.06, 0.08, 0.12), random.uniform(0.50, 0.72))
        draw_rect(my0, mx0, my0 + 2, mx0 + mw, (0.95, 0.25, 0.25), 1.0)
        draw_rect(my0 + mh - 14, mx0, my0 + mh, mx0 + mw, (0.85, 0.22, 0.22), 1.0)
        draw_rect(my0 + mh // 3, mx0 + mw // 4, my0 + mh // 3 + 3, mx0 + mw * 3 // 4, (0.20, 0.90, 0.95), 1.0)
        draw_rect(my0 + mh // 2 - 4, mx0 + mw // 2 - 4, my0 + mh // 2 + 4, mx0 + mw // 2 + 4, (0.25, 1.0, 0.45), 1.0)

    for _ in range(random.randint(2, 5)):
        tw = random.randint(max(40, w // 12), max(60, w // 4))
        th = random.randint(5, 11)
        tx0 = w - tw - random.randint(8, max(12, w // 20))
        ty0 = random.randint(int(h * 0.28), max(int(h * 0.28) + 2, h - th - 12))
        col = random.choice([(0.95, 0.98, 1.0), (0.25, 0.95, 0.90), (1.0, 0.35, 0.30), (1.0, 0.85, 0.25)])
        alpha = 1.0 if random.random() < 0.75 else random.uniform(0.55, 0.75)
        x = tx0
        while x < tx0 + tw - 4:
            gw = random.randint(2, 7)
            draw_rect(ty0, x, ty0 + th, min(tx0 + tw, x + gw), col, alpha)
            x += gw + random.randint(2, 5)

    if random.random() < 0.75:
        bx = random.randint(10, 28)
        by = h - random.randint(44, 72)
        for _ in range(random.randint(2, 4)):
            bs = random.randint(20, 34)
            draw_rect(by, bx, by + bs, bx + bs, (0.08, 0.12, 0.16), random.uniform(0.55, 0.72))
            draw_rect(by + 2, bx + 2, by + 4, bx + bs - 2, (0.30, 0.90, 1.0), 1.0)
            draw_rect(by + bs // 3, bx + bs // 3, by + bs * 2 // 3, bx + bs * 2 // 3, (0.95, 0.95, 0.95), 1.0)
            bx += bs + random.randint(6, 12)

    if random.random() < 0.85:
        cy, cx = h // 2, w // 2
        gap = random.randint(3, 8)
        arm = random.randint(6, 16)
        col = random.choice([(0.95, 1.0, 1.0), (0.30, 1.0, 0.85), (1.0, 0.95, 0.35)])
        draw_rect(cy - 1, cx - gap - arm, cy + 1, cx - gap, col, 0.95)
        draw_rect(cy - 1, cx + gap, cy + 1, cx + gap + arm, col, 0.95)
        draw_rect(cy - gap - arm, cx - 1, cy - gap, cx + 1, col, 0.95)
        draw_rect(cy + gap, cx - 1, cy + gap + arm, cx + 1, col, 0.95)

    # Floating thin-stroke text lines WITHOUT dark background boxes (matches Cyberpunk quest text / key prompts)
    for _ in range(random.randint(3, 6)):
        tw = random.randint(max(48, w // 10), max(96, w // 4))
        th = random.randint(8, 14)
        if random.random() < 0.7:
            tx0 = w - tw - random.randint(8, max(16, w // 18))
        else:
            tx0 = random.randint(8, max(16, w // 18))
        ty0 = random.randint(int(h * 0.18), max(int(h * 0.18) + 2, h - th - 16))
        col = random.choice([(0.30, 0.96, 0.92), (0.96, 0.98, 1.0), (1.0, 0.42, 0.35), (1.0, 0.88, 0.30)])
        alpha = 1.0 if random.random() < 0.70 else random.uniform(0.55, 0.85)
        x = tx0
        while x < tx0 + tw - 5:
            gw = random.randint(4, 7)
            draw_rect(ty0, x, ty0 + th, x + 2, col, alpha)
            if random.random() < 0.65:
                draw_rect(ty0, x, ty0 + 2, min(tx0 + tw, x + gw), col, alpha)
            if random.random() < 0.55:
                draw_rect(ty0 + th // 2, x, ty0 + th // 2 + 2, min(tx0 + tw, x + gw), col, alpha)
            if random.random() < 0.50:
                draw_rect(ty0 + th - 2, x, ty0 + th, min(tx0 + tw, x + gw), col, alpha)
            if random.random() < 0.45 and x + gw < tx0 + tw:
                draw_rect(ty0, x + gw - 2, ty0 + th, x + gw, col, alpha)
            x += gw + random.randint(2, 4)

    inv_a = 1.0 - hud_a
    hud_fg = hud_rgb * hud_a
    prev_o = prev * inv_a + hud_fg
    cur_o = cur * inv_a + hud_fg
    gt_o = gt * inv_a + hud_fg
    hud_vis = (hud_a > 0.01).to(gt.dtype)
    hud_opaque = (hud_a >= 0.999).to(gt.dtype)
    return prev_o, cur_o, gt_o, hud_vis, hud_opaque, hud_fg, inv_a


def stability_reg(res: torch.Tensor, f01: torch.Tensor, f10: torch.Tensor, gt: torch.Tensor, res_dc_w: float = 0.25) -> torch.Tensor:
    """Prevent brightness strobing + enforce smooth non-folding flow."""
    res_dc = res.mean(dim=(2, 3)).abs().mean()
    return res_dc_w * res_dc + flow_regularization(f01, f10, gt)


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
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (cuts VRAM without lowering effective batch size)")
    ap.add_argument("--synth-pan-prob", type=float, default=0.35, help="Probability of GPU synthetic fast camera pan augmentation (0 = off)")
    ap.add_argument("--hud-prob", type=float, default=0.50, help="Probability of GPU synthetic static HUD/crosshair/text overlay (0 = off)")
    ap.add_argument("--lr", type=float, default=0.0, help="Learning rate (0 = auto from batch size)")
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--base-ch", type=int, default=16)
    ap.add_argument("--b2-mid", type=int, default=16)
    ap.add_argument("--arch", choices=["fastnet_temp", "fastnet", "ifrnet_lite", "ifrnet", "synth", "corr", "lite"], default="synth", help="fastnet_temp = FlowFastNetTemporal (v11, Iris Xe + temporal memory), fastnet = FlowFastNet (v10), ifrnet_lite = FlowIFRNetLite (v8), ifrnet = FlowIFRNet (v7)")
    ap.add_argument("--experts", type=int, default=4, help="CondConv MoE experts for --arch ifrnet (1 = off, 4 = default)")
    ap.add_argument("--scales", type=int, choices=[3, 4, 5, 6], default=6)
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers (-1 = auto)")
    ap.add_argument("--cache-ssd", action="store_true", help="Pack PNGs once into a fast uint8 SSD memmap")
    ap.add_argument("--out", type=Path, default=Path("runs/flowmask"))
    ap.add_argument("--export-h", type=int, default=360)
    ap.add_argument("--export-w", type=int, default=640)
    ap.add_argument("--opset", type=int, default=16)
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Load weights from existing .pt checkpoint for fine-tuning")
    ap.add_argument("--resume", type=Path, default=None, help="Resume full training state (model, optimizer, scaler, epoch, step, RNG) from resume.pt")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=None)
    args = ap.parse_args()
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
        if arch == "fastnet_temp" or ("d32.in_proj.weight" in sd and int(sd["d32.in_proj.weight"].shape[1]) == 122):
            model = FlowFastNetTemporal()
        elif arch == "fastnet" or ("enc.s4.weight" in sd and "d16.pw.weight" in sd):
            model = FlowFastNet()
        elif arch == "ifrnet_lite" or ("d32.in_proj.weight" in sd and "synth.in_proj.weight" in sd):
            model = FlowIFRNetLite(experts=int(ckpt.get("experts", 4)))
        elif arch == "ifrnet":
            model = FlowIFRNet(experts=int(ckpt.get("experts", 4)))
        else:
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
    if args.resume is not None and args.init_ckpt is not None:
        ap.error("Use either --resume or --init-ckpt, not both.")
    resume_ckpt = None
    if args.resume is not None:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = resume_ckpt["state"]
        r_arch = str(resume_ckpt.get("arch", args.arch))
        args.arch = r_arch
        args.base_ch = int(resume_ckpt.get("base_ch", args.base_ch))
        args.b2_mid = int(resume_ckpt.get("b2_mid", args.b2_mid))
        args.scales = int(resume_ckpt.get("scales", args.scales))
        args.experts = int(resume_ckpt.get("experts", args.experts))
        if r_arch == "fastnet_temp" or ("d32.in_proj.weight" in sd and int(sd["d32.in_proj.weight"].shape[1]) == 122):
            args.arch = "fastnet_temp"
            args.experts = 1
            model = FlowFastNetTemporal()
        elif r_arch == "fastnet" or ("enc.s4.weight" in sd and "d16.pw.weight" in sd):
            args.arch = "fastnet"
            args.experts = 1
            model = FlowFastNet()
        elif r_arch == "ifrnet_lite" or ("d32.in_proj.weight" in sd and "synth.in_proj.weight" in sd):
            args.arch = "ifrnet_lite"
            model = FlowIFRNetLite(experts=args.experts)
        elif r_arch == "ifrnet":
            model = FlowIFRNet(experts=args.experts)
        elif r_arch == "synth":
            b32_in = int(sd["b32.net.0.weight"].shape[1]) if "b32.net.0.weight" in sd else 28
            model = FlowCorrSynth(base_ch=args.base_ch, scales=args.scales, b2_mid=args.b2_mid, b32_in_ch=b32_in)
        elif r_arch == "corr":
            model = FlowCorrLite(base_ch=args.base_ch, scales=args.scales, b2_mid=args.b2_mid)
        else:
            model = FlowMaskLite(base_ch=args.base_ch, scales=args.scales, b2_mid=args.b2_mid)
        model.load_state_dict(sd, strict=True)
    elif args.init_ckpt is not None:
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        sd = init_ckpt["state"]
        is_ckpt_fastnet_temp = (
            str(init_ckpt.get("arch", "")) == "fastnet_temp"
            or ("d32.in_proj.weight" in sd and int(sd["d32.in_proj.weight"].shape[1]) == 122)
        )
        is_ckpt_fastnet = (
            str(init_ckpt.get("arch", "")) == "fastnet"
            or ("enc.s4.weight" in sd and "d16.pw.weight" in sd)
        )
        if is_ckpt_fastnet_temp:
            args.arch = "fastnet_temp"
            args.experts = 1
            model = FlowFastNetTemporal()
            model.load_state_dict(sd, strict=True)
            print(f"Fine-tuning [fastnet_temp] from {args.init_ckpt}", flush=True)
        elif is_ckpt_fastnet and args.arch == "fastnet_temp":
            args.experts = 1
            model = FlowFastNetTemporal()
            w32 = sd["d32.in_proj.weight"]
            assert w32.shape[1] == 117, f"Expected 117ch v10 d32.in_proj, got {w32.shape}"
            pad5 = torch.zeros(w32.shape[0], 5, w32.shape[2], w32.shape[3], dtype=w32.dtype)
            sd["d32.in_proj.weight"] = torch.cat([w32, pad5], dim=1)
            model.load_state_dict(sd, strict=True)
            print(
                f"Fine-tuning [fastnet_temp] from {args.init_ckpt} "
                f"[upgraded v10->v11: zero-init d32 temporal channels 117->122ch]",
                flush=True,
            )
        elif is_ckpt_fastnet:
            args.arch = "fastnet"
            args.experts = 1
            model = FlowFastNet()
            model.load_state_dict(sd, strict=True)
            print(f"Fine-tuning [fastnet] from {args.init_ckpt}", flush=True)
        elif str(init_ckpt.get("arch", "")) == "ifrnet_lite" or ("d32.in_proj.weight" in sd and "synth.in_proj.weight" in sd):
            args.arch = "ifrnet_lite"
            args.experts = int(init_ckpt.get("experts", args.experts))
            model = FlowIFRNetLite(experts=args.experts)
            model.load_state_dict(sd, strict=True)
            print(f"Fine-tuning [ifrnet_lite] from {args.init_ckpt} (experts={args.experts})", flush=True)
        elif str(init_ckpt.get("arch", "")) == "ifrnet" or any(k.startswith("d32.") for k in sd.keys()):
            args.arch = "ifrnet"
            args.experts = int(init_ckpt.get("experts", args.experts))
            model = FlowIFRNet(experts=args.experts)
            model.load_state_dict(sd, strict=True)
            print(f"Fine-tuning [ifrnet] from {args.init_ckpt} (experts={args.experts})", flush=True)
        else:
            model = None
    else:
        model = None
    if model is None and args.init_ckpt is not None:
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
    elif model is None:
        if args.arch == "fastnet_temp":
            args.experts = 1
            model = FlowFastNetTemporal()
        elif args.arch == "fastnet":
            args.experts = 1
            model = FlowFastNet()
        elif args.arch == "ifrnet_lite":
            model = FlowIFRNetLite(experts=args.experts)
        elif args.arch == "ifrnet":
            model = FlowIFRNet(experts=args.experts)
        else:
            cls = FlowCorrSynth if args.arch == "synth" else (FlowCorrLite if args.arch == "corr" else FlowMaskLite)
            model = cls(base_ch=args.base_ch, scales=args.scales, b2_mid=args.b2_mid)

    rng = random.Random(42)
    direct_bin = args.data / "_cache_uint8.bin"
    direct_meta = args.data / "_cache_meta.json"
    if direct_bin.exists() and direct_meta.exists():
        meta = json.loads(direct_meta.read_text(encoding="utf-8"))
        if meta.get("cache_only") and int(meta.get("count", 0)) > 0:
            all_dirs = []
            cache_bin = direct_bin
            cache_shape = tuple(meta["shape"])
            indices = list(range(int(meta["count"])))
            rng.shuffle(indices)
            val_n = max(1, int(0.05 * len(indices)))
            val_idx = indices[:val_n]
            train_idx = indices[val_n:]
        else:
            all_dirs = None
    else:
        all_dirs = None

    if all_dirs is None:
        dirs_jpg = [p.parent for p in args.data.glob("**/frame0.jpg") if (p.parent / "frame1.jpg").exists() and (p.parent / "frame2.jpg").exists()]
        dirs_png = [p.parent for p in args.data.glob("**/frame0.png") if (p.parent / "frame1.png").exists() and (p.parent / "frame2.png").exists()]
        all_dirs = sorted(set(dirs_jpg + dirs_png))
        assert all_dirs, f"No triplet folders or _cache_uint8.bin found in {args.data}"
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

    if args.lr <= 0 and resume_ckpt is not None and float(resume_ckpt.get("lr", 0.0)) > 0.0:
        args.lr = float(resume_ckpt["lr"])
    if args.lr <= 0:
        if args.init_ckpt is not None:
            if args.arch == "fastnet_temp":
                args.lr = 3.0e-5
            else:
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
    use_pin = (dev.type == "cuda") and not (os.name == "nt" and cache_bin is not None)
    train_dl = DataLoader(
        TripletDataset(all_dirs, train_idx, args.crop, True, cache_bin, cache_shape),
        batch_size=args.bs, shuffle=True, num_workers=num_workers,
        pin_memory=use_pin, drop_last=True,
        worker_init_fn=(setup_cv_worker if num_workers > 0 else None), **dl_kw,
    )
    val_dl = DataLoader(
        TripletDataset(all_dirs, val_idx, args.crop, False, cache_bin, cache_shape),
        batch_size=1, shuffle=False, num_workers=0,
        pin_memory=False,
    )

    is_ft = bool(resume_ckpt.get("is_ft", False)) if resume_ckpt is not None else (args.init_ckpt is not None)
    freeze_stage = 0
    temp_hook_handle = None
    frozen_snap: dict[str, torch.Tensor] = {}
    opt_lr_mults: list[float] = []

    def _mask_d32_old_channels(grad: torch.Tensor) -> torch.Tensor:
        g = grad.clone()
        g[:, :117, :, :].zero_()
        return g

    def _build_temp_optimizer(stage: int):
        nonlocal temp_hook_handle, opt_lr_mults
        if temp_hook_handle is not None:
            temp_hook_handle.remove()
            temp_hook_handle = None
        if stage == 1:
            # Stage 1: train ONLY the 160 new weights d32.in_proj.weight[:, 117:122, :, :]
            for n, p in model.named_parameters():
                if n == "d32.in_proj.weight":
                    p.requires_grad_(True)
                    temp_hook_handle = p.register_hook(_mask_d32_old_channels)
                else:
                    p.requires_grad_(False)
            opt_lr_mults = [1.0]
            o = torch.optim.AdamW(
                [{"params": [model.d32.in_proj.weight], "lr": args.lr, "lr_mult": 1.0, "weight_decay": 0.0}],
                lr=args.lr,
                weight_decay=0.0,
            )
            print(f"Staged freeze [Stage 1]: ONLY d32.in_proj.weight[:, 117:122] (160 weights) trainable, lr={args.lr:.1e}, wd=0.0", flush=True)
            return o
        elif stage == 2:
            # Stage 2: unfreeze d32 (keep encoder/d16/d8/d4/synth frozen)
            for n, p in model.named_parameters():
                p.requires_grad_(n.startswith("d32."))
            d32_p = [p for n, p in model.named_parameters() if n.startswith("d32.")]
            opt_lr_mults = [0.2]
            o = torch.optim.AdamW(
                [{"params": d32_p, "lr": args.lr * 0.2, "lr_mult": 0.2, "weight_decay": 1e-4}],
                lr=args.lr,
                weight_decay=1e-4,
            )
            print(f"Staged freeze [Stage 2]: d32 unfrozen (lr={args.lr * 0.2:.1e}, 0.2x); backbone/other dec frozen", flush=True)
            return o
        else:
            # Stage 3: full model differential LR
            for p in model.parameters():
                p.requires_grad_(True)
            d32_p = [p for n, p in model.named_parameters() if n.startswith("d32.")]
            oth_p = [p for n, p in model.named_parameters() if not n.startswith("d32.")]
            opt_lr_mults = [0.2, 0.05]
            o = torch.optim.AdamW(
                [
                    {"params": d32_p, "lr": args.lr * 0.2, "lr_mult": 0.2, "weight_decay": 1e-4},
                    {"params": oth_p, "lr": args.lr * 0.05, "lr_mult": 0.05, "weight_decay": 1e-4},
                ],
                lr=args.lr,
                weight_decay=1e-4,
            )
            print(f"Staged freeze [Stage 3]: full model unfrozen d32={args.lr * 0.2:.1e} (0.2x), other={args.lr * 0.05:.1e} (0.05x)", flush=True)
            return o

    def _capture_frozen_snap() -> dict[str, torch.Tensor]:
        snap = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n == "d32.in_proj.weight":
                    snap[n] = p[:, :117, :, :].detach().cpu().clone()
                else:
                    snap[n] = p.detach().cpu().clone()
        return snap

    def _check_frozen_diff(stage: int) -> float:
        if not frozen_snap:
            return 0.0
        max_diff = 0.0
        with torch.no_grad():
            for n, p in model.named_parameters():
                if stage == 1:
                    ref = frozen_snap[n]
                    cur_t = p[:, :117, :, :].detach().cpu() if n == "d32.in_proj.weight" else p.detach().cpu()
                    d = float((cur_t - ref).abs().max().item())
                    if d > max_diff:
                        max_diff = d
                elif stage == 2 and not n.startswith("d32."):
                    d = float((p.detach().cpu() - frozen_snap[n]).abs().max().item())
                    if d > max_diff:
                        max_diff = d
        return max_diff

    if is_ft and args.arch == "fastnet_temp":
        freeze_stage = int(resume_ckpt.get("freeze_stage", 1)) if resume_ckpt is not None else 1
        frozen_snap = _capture_frozen_snap()
        opt = _build_temp_optimizer(freeze_stage)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        opt_lr_mults = [1.0]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    best_val = 1e9
    best_epe4 = 1e9
    best_temp_score = 1e9
    baseline_psnr = 0.0
    baseline_cold = 1e9
    start_epoch = 1
    if not len(train_dl):
        ap.error("No complete training batch; lower --bs or add training triplets.")

    accum = max(1, int(args.grad_accum))
    steps_per_ep = (len(train_dl) + accum - 1) // accum
    total_opt_steps = (
        int(resume_ckpt.get("total_opt_steps", max(1, steps_per_ep * args.epochs)))
        if resume_ckpt is not None
        else max(1, steps_per_ep * args.epochs)
    )
    default_warmup = (
        min(800, max(100, total_opt_steps // 10))
        if is_ft
        else min(1200, max(100, total_opt_steps // 10))
    )
    warmup_steps = (
        int(resume_ckpt.get("warmup_steps", default_warmup))
        if resume_ckpt is not None
        else default_warmup
    )
    opt_step = 0

    def set_step_lr(cur_step: int) -> None:
        if cur_step <= warmup_steps:
            scale = 0.05 + 0.95 * (float(cur_step) / float(warmup_steps))
        else:
            prog = float(cur_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * scale * float(pg.get("lr_mult", 1.0))

    def _on_opt_step(_optimizer, _args, _kwargs) -> None:
        nonlocal opt_step
        opt_step += 1
        set_step_lr(opt_step + 1)

    if resume_ckpt is not None:
        if "optimizer" in resume_ckpt and resume_ckpt["optimizer"] is not None:
            try:
                opt.load_state_dict(resume_ckpt["optimizer"])
                if opt_lr_mults and len(opt.param_groups) == len(opt_lr_mults):
                    for pg, m in zip(opt.param_groups, opt_lr_mults):
                        pg["lr_mult"] = m
                        pg["lr"] = args.lr * m
                lrs_str = ", ".join(f"{pg['lr']:.1e} (mult={pg.get('lr_mult', 1.0)})" for pg in opt.param_groups)
                print(f"Optimizer restored; effective LRs: {lrs_str}", flush=True)
            except Exception as e:
                print(f"WARNING: optimizer state incompatible ({e}); keeping fresh optimizer for stage {freeze_stage}", flush=True)
        if "scaler" in resume_ckpt and resume_ckpt["scaler"] is not None:
            scaler.load_state_dict(resume_ckpt["scaler"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        opt_step = int(resume_ckpt.get("opt_step", 0))
        best_val = float(resume_ckpt.get("best_val", 1e9))
        best_epe4 = float(resume_ckpt.get("best_epe4", 1e9))
        best_temp_score = float(resume_ckpt.get("best_temp_score", 1e9))
        baseline_psnr = float(resume_ckpt.get("baseline_psnr", 0.0))
        baseline_cold = float(resume_ckpt.get("baseline_cold", 1e9))
        if resume_ckpt.get("py_rng") is not None:
            random.setstate(resume_ckpt["py_rng"])
        if resume_ckpt.get("np_rng") is not None:
            np.random.set_state(resume_ckpt["np_rng"])
        if resume_ckpt.get("torch_rng") is not None:
            torch.set_rng_state(resume_ckpt["torch_rng"])
        if dev.type == "cuda" and resume_ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume_ckpt["cuda_rng"], dev)
        print(
            f"Resumed [{args.arch}] from {args.resume} "
            f"(next epoch {start_epoch}/{args.epochs}, opt_step={opt_step}, "
            f"best_val={best_val:.4f}, best_epe4={best_epe4:.2f})",
            flush=True,
        )

    opt.register_step_post_hook(_on_opt_step)
    set_step_lr(opt_step + 1)

    if is_ft and start_epoch == 1 and len(val_dl) > 0:
        model.eval()
        b_l1, b_mse, b_cnt = 0.0, 0.0, 0
        # Single unified shift grid shared by epoch 00 baseline and epoch 01+ validation
        pan_bench_shifts = (
            (4, 0), (0, 4), (12, 12),
            (16, 0), (0, 16), (-16, 8),
            (32, 0), (0, 32), (24, -24),
            (64, 0), (-48, 32), (64, 32),
        )
        b_epe32, b_epe4, b_pcnt = 0.0, 0.0, 0
        b_cold, b_warm, b_rev, b_stop, b_rcnt = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for vi, batch in enumerate(val_dl):
                prev, cur, t, gt = to_device_batch(batch, dev)
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    pred = model(prev, cur, t)
                b_l1 += float((pred - gt).abs().mean().item())
                b_mse += float((pred - gt).pow(2).mean().item())
                b_cnt += 1
                if args.arch in ("fastnet", "fastnet_temp") and vi < 4:
                    hv, wv = gt.shape[2], gt.shape[3]
                    ch_b = ((int(hv * 0.80)) // 32) * 32
                    cw_b = ((int(wv * 0.80)) // 32) * 32
                    if ch_b >= 64 and cw_b >= 64:
                        y0_b, x0_b = (hv - ch_b) // 2, (wv - cw_b) // 2
                        for dx_b, dy_b in pan_bench_shifts:
                            if x0_b < abs(dx_b) + 2 or y0_b < abs(dy_b) + 2:
                                continue
                            p_b = gt[:, :, y0_b - dy_b:y0_b - dy_b + ch_b, x0_b - dx_b:x0_b - dx_b + cw_b]
                            c_b = gt[:, :, y0_b + dy_b:y0_b + dy_b + ch_b, x0_b + dx_b:x0_b + dx_b + cw_b]
                            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                                _, _, _, _, _, _, _, ms_b = model(p_b, c_b, t, return_aux=True, return_ms=True)
                                ms_bc, ms_bw, ms_br, ms_bs = None, None, None, None
                                ch_r = ((int(hv * 0.72)) // 32) * 32
                                cw_r = ((int(wv * 0.72)) // 32) * 32
                                if args.arch == "fastnet_temp" and ch_r >= 64 and cw_r >= 64:
                                    y0_r, x0_r = (hv - ch_r) // 2, (wv - cw_r) // 2
                                    if x0_r >= 2 * abs(dx_b) + 2 and y0_r >= 2 * abs(dy_b) + 2:
                                        f0_r = gt[:, :, y0_r - 2 * dy_b:y0_r - 2 * dy_b + ch_r, x0_r - 2 * dx_b:x0_r - 2 * dx_b + cw_r]
                                        f2_r = gt[:, :, y0_r:y0_r + ch_r, x0_r:x0_r + cw_r]
                                        f4_r = gt[:, :, y0_r + 2 * dy_b:y0_r + 2 * dy_b + ch_r, x0_r + 2 * dx_b:x0_r + 2 * dx_b + cw_r]
                                        _, _, _, _, _, _, _, ms_bc = model(f2_r, f4_r, t, return_aux=True, return_ms=True)
                                        pf0 = model.predict_d32_step(f0_r, f2_r, t)
                                        h32_r, w32_r = pf0.shape[2], pf0.shape[3]
                                        hp1 = torch.ones((1, 1, h32_r, w32_r), device=dev, dtype=pf0.dtype)
                                        _, _, _, _, _, _, _, ms_bw = model(f2_r, f4_r, t, return_aux=True, return_ms=True, prev_flow32=pf0, has_prev=hp1)
                                        pr0 = model.predict_d32_step(f4_r, f2_r, t)
                                        _, _, _, _, _, _, _, ms_br = model(f2_r, f4_r, t, return_aux=True, return_ms=True, prev_flow32=pr0, has_prev=hp1)
                                        _, _, _, _, _, _, _, ms_bs = model(f2_r, f2_r, t, return_aux=True, return_ms=True, prev_flow32=pf0, has_prev=hp1)
                            def _bepe(pf_x, cw_x, ch_x, dx_x, dy_x):
                                hl_x, wl_x = pf_x.shape[2], pf_x.shape[3]
                                sx_x, sy_x = float(cw_x) / float(wl_x), float(ch_x) / float(hl_x)
                                ua_x, va_x = pf_x[:, 0].float() * sx_x, pf_x[:, 1].float() * sy_x
                                ub_x, vb_x = pf_x[:, 2].float() * sx_x, pf_x[:, 3].float() * sy_x
                                mx_x = int(math.ceil(abs(dx_x) / sx_x)) if dx_x != 0 else 0
                                my_x = int(math.ceil(abs(dy_x) / sy_x)) if dy_x != 0 else 0
                                if wl_x > 2 * mx_x and hl_x > 2 * my_x:
                                    ys_x = slice(my_x, hl_x - my_x) if my_x > 0 else slice(None)
                                    xs_x = slice(mx_x, wl_x - mx_x) if mx_x > 0 else slice(None)
                                    ua_x, va_x = ua_x[:, ys_x, xs_x], va_x[:, ys_x, xs_x]
                                    ub_x, vb_x = ub_x[:, ys_x, xs_x], vb_x[:, ys_x, xs_x]
                                ea_x = float(torch.sqrt((ua_x - float(dx_x)).pow(2) + (va_x - float(dy_x)).pow(2) + 1e-8).mean().item())
                                eb_x = float(torch.sqrt((ub_x + float(dx_x)).pow(2) + (vb_x + float(dy_x)).pow(2) + 1e-8).mean().item())
                                return 0.5 * (ea_x + eb_x)
                            b_epe32 += _bepe(ms_b[0], cw_b, ch_b, dx_b, dy_b)
                            b_epe4 += _bepe(ms_b[3], cw_b, ch_b, dx_b, dy_b)
                            b_pcnt += 1
                            if ms_bc is not None and ms_bw is not None and ms_br is not None and ms_bs is not None:
                                b_cold += _bepe(ms_bc[3], cw_r, ch_r, dx_b, dy_b)
                                b_warm += _bepe(ms_bw[3], cw_r, ch_r, dx_b, dy_b)
                                b_rev += _bepe(ms_br[3], cw_r, ch_r, dx_b, dy_b)
                                b_stop += _bepe(ms_bs[3], cw_r, ch_r, 0.0, 0.0)
                                b_rcnt += 1
        bl1 = b_l1 / max(1, b_cnt)
        bmse = b_mse / max(1, b_cnt)
        bpsnr = -10.0 * math.log10(max(bmse, 1e-10))
        baseline_psnr = bpsnr
        epe_note = f" | epe32 {b_epe32 / b_pcnt:.1f} epe4 {b_epe4 / b_pcnt:.1f}" if b_pcnt > 0 else ""
        if b_rcnt > 0:
            baseline_cold = b_cold / b_rcnt
            bw = b_warm / b_rcnt
            bg = ((baseline_cold - bw) / max(baseline_cold, 1e-6)) * 100.0
            epe_note += f" | cold {baseline_cold:.1f}->warm {bw:.1f} ({bg:+.1f}%) rev {b_rev / b_rcnt:.1f} stop {b_stop / b_rcnt:.1f}"
        print(f"epoch 00 (init baseline, {b_cnt} val) | val_l1 {bl1:.4f} | val_psnr {bpsnr:.2f} dB{epe_note}", flush=True)

    for ep in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = torch.zeros((), device=dev, dtype=torch.float64)
        pan_scale = 1.0 if is_ft else min(1.0, 0.20 + 0.16 * (ep - 1))
        pure_pan_prob = 0.50 if is_ft else max(0.50, 0.75 - 0.05 * max(0, ep - 3))
        vis_w = 0.50 if is_ft else (0.15 if ep == 1 else (0.30 if ep == 2 else 0.45))
        bimodal_w = 0.15 if is_ft else (0.0 if ep == 1 else (0.03 if ep == 2 else (0.08 if ep == 3 else 0.14)))
        # Staged temporal curriculum for fastnet_temp fine-tuning (prevents Ep1 shock & rollout divergence)
        if is_ft and args.arch == "fastnet_temp":
            if ep == 1:
                ms_sim_prob, seq_max_prefix = 0.0, 1
                temp_has_prob, temp_noise_scale, temp_fail_prob = 0.50, 0.35, 0.015
            elif ep == 2:
                ms_sim_prob, seq_max_prefix = 0.10, 2
                temp_has_prob, temp_noise_scale, temp_fail_prob = 0.55, 0.65, 0.025
            elif ep == 3:
                ms_sim_prob, seq_max_prefix = 0.20, 3
                temp_has_prob, temp_noise_scale, temp_fail_prob = 0.60, 0.85, 0.035
            else:
                ms_sim_prob, seq_max_prefix = 0.25, 4
                temp_has_prob, temp_noise_scale, temp_fail_prob = 0.65, 1.00, 0.040
        else:
            ms_sim_prob, seq_max_prefix = 0.25, 4
            temp_has_prob, temp_noise_scale, temp_fail_prob = 0.65, 1.00, 0.040
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(train_dl, desc=f"Epoch {ep:02d}/{args.epochs}", unit="batch", dynamic_ncols=True)
        for step, batch in enumerate(pbar, 1):
            prev, cur, t, gt = to_device_batch(batch, dev)
            f01_bg, f10_bg, valid_a, valid_b, pan_shifts = None, None, None, None, None
            seq_prefix_specs = None
            seq_src_gt = None
            if args.synth_pan_prob > 0.0 and random.random() < args.synth_pan_prob:
                if args.arch == "fastnet_temp" and random.random() < 0.50:
                    seq_src_gt = gt
                    seq_out = make_synthetic_seq_batch(seq_src_gt, pan_scale, max_prefix=seq_max_prefix)
                    if seq_out is not None:
                        seq_prefix_specs, prev, cur, gt, f01_bg, f10_bg, valid_a, valid_b, pan_shifts = seq_out
                    else:
                        seq_src_gt = None
                    del seq_out
                if seq_prefix_specs is None:
                    pure_pan = (random.random() < pure_pan_prob)
                    prev, cur, gt, f01_bg, f10_bg, valid_a, valid_b, pan_shifts = make_synthetic_pan_batch(
                        prev, cur, gt, pure_pan, pan_scale
                    )
            hud_vis, hud_opaque, hud_fg, hud_inv_a = None, None, None, None
            if args.hud_prob > 0.0 and random.random() < args.hud_prob:
                prev, cur, gt, hud_vis, hud_opaque, hud_fg, hud_inv_a = apply_static_hud_batch(prev, cur, gt)
                if valid_a is not None and valid_b is not None and pan_shifts is not None:
                    # Account for source-frame HUD occlusion on moving background pixels:
                    # 1) Pure bg: occluded in A if (x+dx, y+dy) hits HUD; occluded in B if (x-dx, y-dy) hits HUD
                    # 2) Opaque HUD: visible in both A & B (zero motion)
                    # 3) Semi-transparent HUD: excluded from hard visibility labels (still trained by final recon)
                    src_hud_a = shift_binary_mask_batch(hud_vis, pan_shifts, sign=1)
                    src_hud_b = shift_binary_mask_batch(hud_vis, pan_shifts, sign=-1)
                    pure_bg = 1.0 - hud_vis
                    valid_a = pure_bg * valid_a * (1.0 - src_hud_a) + hud_opaque
                    valid_b = pure_bg * valid_b * (1.0 - src_hud_b) + hud_opaque
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                if args.arch in ("synth", "ifrnet", "ifrnet_lite", "fastnet", "fastnet_temp"):
                    ms_flows = None
                    if args.arch == "fastnet_temp":
                        # Multi-scale runtime simulation (ramped via curriculum: 0% -> 15% -> 30%)
                        flow_hw = None
                        if ms_sim_prob > 0.0 and random.random() < ms_sim_prob:
                            fs_r = random.choice((0.60, 0.70, 0.75, 0.85))
                            fh_r = max(128, (int(gt.shape[2] * fs_r) // 32) * 32)
                            fw_r = max(128, (int(gt.shape[3] * fs_r) // 32) * 32)
                            if fh_r < gt.shape[2] and fw_r < gt.shape[3]:
                                flow_hw = (fh_r, fw_r)
                        pf32_in, hp32_in = None, None
                        had_seq = (seq_prefix_specs is not None)
                        if seq_prefix_specs is not None and seq_src_gt is not None:
                            # True multi-step recurrent rollout (2/3/5 pairs) built 1 pair at a time -> 8x lower VRAM!
                            ch_s, cw_s, step_specs = seq_prefix_specs
                            h_prev = None
                            for step_coords in step_specs:
                                pa_k = torch.cat(
                                    [seq_src_gt[sp:sp + 1, :, ay:ay + ch_s, ax:ax + cw_s] for (sp, ax, ay, _, _) in step_coords],
                                    dim=0,
                                )
                                pb_k = torch.cat(
                                    [seq_src_gt[sp:sp + 1, :, by:by + ch_s, bx:bx + cw_s] for (sp, _, _, bx, by) in step_coords],
                                    dim=0,
                                )
                                if hud_fg is not None and hud_inv_a is not None:
                                    pa_k = pa_k * hud_inv_a + hud_fg
                                    pb_k = pb_k * hud_inv_a + hud_fg
                                h_prev = model.predict_d32_step(
                                    pa_k, pb_k, t,
                                    prev_flow32=h_prev,
                                    has_prev=(torch.ones((pa_k.shape[0], 1, 1, 1), device=dev, dtype=h_prev.dtype) if h_prev is not None else None),
                                    flow_hw=flow_hw,
                                )
                                del pa_k, pb_k
                            seq_prefix_specs = None
                            seq_src_gt = None
                            b_s, _, h32_s, w32_s = h_prev.shape
                            hp_mask = (torch.rand((b_s, 1, 1, 1), device=dev) < 0.80).to(h_prev.dtype)
                            pf32_in = (h_prev * hp_mask).clamp(-8.0, 8.0)
                            hp32_in = hp_mask.expand(b_s, 1, h32_s, w32_s)
                            del h_prev
                        elif f01_bg is not None:
                            # Exact 1/32 GT flow prior (zeroed on opaque HUD) with spatially correlated drift & failure modes
                            h_full, w_full = gt.shape[2], gt.shape[3]
                            h_eff = flow_hw[0] if flow_hw is not None else h_full
                            w_eff = flow_hw[1] if flow_hw is not None else w_full
                            h32_t, w32_t = max(1, h_eff // 32), max(1, w_eff // 32)
                            sx32 = float(w_full) / float(w32_t)
                            sy32 = float(h_full) / float(h32_t)
                            gt01_32 = F.interpolate(f01_bg, size=(h32_t, w32_t), mode="area")
                            gt10_32 = F.interpolate(f10_bg, size=(h32_t, w32_t), mode="area")
                            gt_f32 = torch.stack([
                                gt01_32[:, 0] / sx32, gt01_32[:, 1] / sy32,
                                gt10_32[:, 0] / sx32, gt10_32[:, 1] / sy32,
                            ], dim=1)
                            if hud_opaque is not None:
                                cov_op32 = (F.interpolate(hud_opaque, size=(h32_t, w32_t), mode="area") > 0.5).to(gt_f32.dtype)
                                gt_f32 = gt_f32 * (1.0 - cov_op32)
                            pf32_in, hp32_in = model._perturb_temporal_prior(
                                gt_f32,
                                has_prev_prob=temp_has_prob,
                                noise_scale=temp_noise_scale,
                                fail_prob=temp_fail_prob,
                            )
                        pred, f01, f10, w_a, w_b, mask_logit, res_syn, ms_flows = model(
                            prev, cur, t, return_aux=True, return_ms=True,
                            prev_flow32=pf32_in, has_prev=hp32_in,
                            self_temporal_train=(f01_bg is None and not had_seq),
                            flow_hw=flow_hw,
                            temp_has_prob=temp_has_prob,
                            temp_noise_scale=temp_noise_scale,
                            temp_fail_prob=temp_fail_prob,
                        )
                    elif args.arch == "fastnet":
                        pred, f01, f10, w_a, w_b, mask_logit, res_syn, ms_flows = model(
                            prev, cur, t, return_aux=True, return_ms=True
                        )
                    else:
                        pred, f01, f10, w_a, w_b, mask_logit, res_syn = model(prev, cur, t, return_aux=True)
                    res_dc_w = 0.05 if args.arch in ("ifrnet_lite", "fastnet", "fastnet_temp") else 0.25
                    # Mask out doubly-invalid corners on pure synthetic pans (keep semi-transparent HUD in recon)
                    if valid_a is not None and valid_b is not None:
                        any_v = torch.maximum(valid_a, valid_b)
                        if hud_vis is not None:
                            any_v = torch.maximum(any_v, hud_vis)
                        pred_eval = pred * any_v + gt * (1.0 - any_v)
                    else:
                        pred_eval = pred
                    loss = (
                        charbonnier_edge_loss(pred_eval, gt)
                        + 0.12 * census_loss(pred_eval, gt)
                        + visibility_warp_loss(
                            w_a, w_b, mask_logit, gt,
                            valid_a=valid_a, valid_b=valid_b,
                            vis_w=vis_w, bimodal_w=bimodal_w,
                        )
                        + stability_reg(res_syn, f01, f10, gt, res_dc_w=res_dc_w)
                    )
                    if f01_bg is not None:
                        if ms_flows is not None:
                            # Multi-scale direct flow supervision in FULL-RES pixel units (beta=4.0),
                            # excluding mixed HUD/background boundary cells (zero CUDA tensor alloc per level)
                            h_full, w_full = gt.shape[2], gt.shape[3]
                            ms_err = gt.new_zeros(())
                            for li, (pf, lw) in enumerate(zip(ms_flows, (0.30, 0.25, 0.20, 0.25))):
                                hl, wl = pf.shape[2], pf.shape[3]
                                sx_f = float(w_full) / float(wl)
                                sy_f = float(h_full) / float(hl)
                                if sx_f == sy_f:
                                    pred01 = pf[:, 0:2].float() * sx_f
                                    pred10 = pf[:, 2:4].float() * sx_f
                                else:
                                    pred01 = torch.stack([pf[:, 0].float() * sx_f, pf[:, 1].float() * sy_f], dim=1)
                                    pred10 = torch.stack([pf[:, 2].float() * sx_f, pf[:, 3].float() * sy_f], dim=1)
                                tgt01 = F.interpolate(f01_bg, size=(hl, wl), mode="area")
                                tgt10 = F.interpolate(f10_bg, size=(hl, wl), mode="area")
                                if hud_vis is not None:
                                    cov_vis = F.interpolate(hud_vis, size=(hl, wl), mode="area")
                                    valid_bg = (cov_vis < 0.02).float()
                                    err_bg = (
                                        F.smooth_l1_loss(pred01, tgt01, beta=4.0, reduction="none")
                                        + F.smooth_l1_loss(pred10, tgt10, beta=4.0, reduction="none")
                                    ) * valid_bg
                                    bg_den = valid_bg.sum().clamp_min(0.05 * float(valid_bg.numel())) * pf.shape[0] * 2.0
                                    lvl_err = err_bg.sum() / bg_den
                                    # Supervise pure opaque HUD cells only at d4 (li == 3) to avoid coarsening UI into bg
                                    if li == 3 and hud_opaque is not None:
                                        cov_op = F.interpolate(hud_opaque, size=(hl, wl), mode="area")
                                        valid_hud = (cov_op > 0.98).float()
                                        err_hud = (
                                            F.smooth_l1_loss(pred01, torch.zeros_like(pred01), beta=2.0, reduction="none")
                                            + F.smooth_l1_loss(pred10, torch.zeros_like(pred10), beta=2.0, reduction="none")
                                        ) * valid_hud
                                        hud_den = valid_hud.sum().clamp_min(0.05 * float(valid_hud.numel())) * pf.shape[0] * 2.0
                                        lvl_err = lvl_err + 0.5 * (err_hud.sum() / hud_den)
                                else:
                                    lvl_err = (
                                        F.smooth_l1_loss(pred01, tgt01, beta=4.0)
                                        + F.smooth_l1_loss(pred10, tgt10, beta=4.0)
                                    )
                                ms_err = ms_err + lw * lvl_err
                            loss = loss + 0.025 * ms_err
                        else:
                            f01_t = f01_bg * (1.0 - hud_vis) if hud_vis is not None else f01_bg
                            f10_t = f10_bg * (1.0 - hud_vis) if hud_vis is not None else f10_bg
                            flow_err = (
                                F.smooth_l1_loss(f01.float(), f01_t, beta=4.0)
                                + F.smooth_l1_loss(f10.float(), f10_t, beta=4.0)
                            )
                            loss = loss + 0.004 * flow_err
                    if hud_opaque is not None and f01_bg is None:
                        # Zero-flow anchor strictly on fully opaque HUD (alpha >= 0.98) with 5% area floor
                        area_floor = max(1.0, 0.05 * float(hud_opaque.numel()))
                        denom = hud_opaque.sum().clamp(min=area_floor) * f01.shape[0] * 2.0
                        hud_f0 = (
                            F.smooth_l1_loss(f01.float(), torch.zeros_like(f01.float()), beta=2.0, reduction="none") * hud_opaque
                            + F.smooth_l1_loss(f10.float(), torch.zeros_like(f10.float()), beta=2.0, reduction="none") * hud_opaque
                        ).sum() / denom
                        hud_w = (0.015 if is_ft else (0.005 + 0.010 * min(1.0, (ep - 1) / 3.0))) if args.arch in ("fastnet", "fastnet_temp") else 0.02
                        loss = loss + hud_w * hud_f0
                else:
                    pred = model(prev, cur, t)
                    loss = charbonnier_edge_loss(pred, gt) + 0.12 * census_loss(pred, gt)
            group_start = ((step - 1) // accum) * accum
            group_size = min(accum, len(train_dl) - group_start)
            scaler.scale(loss / float(group_size)).backward()
            if step % accum == 0 or step == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tr_loss.add_(loss.detach())
            if step % 50 == 0 or step == len(train_dl):
                pbar.set_postfix(loss=f"{tr_loss.item() / step:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}")

        if dev.type == "cuda":
            torch.cuda.empty_cache()
        model.eval()
        val_totals = torch.zeros(2, device=dev, dtype=torch.float64)
        diag_raw_ab = 0.0
        diag_warp_ab = 0.0
        diag_soft_num = 0.0
        diag_acc_num = 0.0
        diag_soft_den = 0.0
        diag_pan_epe32 = 0.0
        diag_pan_epe4 = 0.0
        diag_pan_epe4_a = 0.0
        diag_pan_epe4_b = 0.0
        diag_pan_epe4_cold = 0.0
        diag_pan_epe4_roll = 0.0
        diag_pan_epe4_rev = 0.0
        diag_pan_epe4_stop = 0.0
        diag_roll_cnt = 0
        diag_pan_cnt = 0
        is_fastnet_arch = args.arch in ("fastnet", "fastnet_temp")
        # Fixed 2D (H/V/diagonal) shift grid evaluated on the same 4 val frames
        pan_bench_shifts = (
            (4, 0), (0, 4), (12, 12),
            (16, 0), (0, 16), (-16, 8),
            (32, 0), (0, 32), (24, -24),
            (64, 0), (-48, 32), (64, 32),
        )
        preview_batch = None
        with torch.no_grad():
            for vi, batch in enumerate(val_dl):
                prev, cur, t, gt = to_device_batch(batch, dev)
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    if is_fastnet_arch:
                        pred, f01_v, f10_v, wa_v, wb_v, ml_v, _ = model(prev, cur, t, return_aux=True)
                    else:
                        pred = model(prev, cur, t)
                val_totals.add_(torch.stack((F.l1_loss(pred, gt), F.mse_loss(pred, gt))))
                if is_fastnet_arch and vi < 64:
                    diag_raw_ab += float((prev - cur).abs().mean().item())
                    diag_warp_ab += float((wa_v - wb_v).abs().mean().item())
                    ea_v = (wa_v - gt).abs().mean(dim=1, keepdim=True)
                    eb_v = (wb_v - gt).abs().mean(dim=1, keepdim=True)
                    conf_v = ((ea_v - eb_v).abs() > 0.03) & (torch.minimum(ea_v, eb_v) < 0.05)
                    ms_v = torch.sigmoid(ml_v.float())
                    soft_v = ((ms_v > 0.3) & (ms_v < 0.7) & conf_v)
                    correct_v = (((ms_v > 0.5) == (ea_v < eb_v)) & conf_v)
                    diag_soft_num += float(soft_v.sum().item())
                    diag_acc_num += float(correct_v.sum().item())
                    diag_soft_den += float(conf_v.sum().item())
                # Fixed 2D bidirectional synthetic pan benchmark on the same 4 val frames (4 x 12 = 48 tests)
                if is_fastnet_arch and vi < 4:
                    _, _, hv, wv = gt.shape
                    ch_b = ((int(hv * 0.80)) // 32) * 32
                    cw_b = ((int(wv * 0.80)) // 32) * 32
                    if ch_b >= 64 and cw_b >= 64:
                        y0_b, x0_b = (hv - ch_b) // 2, (wv - cw_b) // 2
                        for si_b, (dx_b, dy_b) in enumerate(pan_bench_shifts):
                            if (wv - cw_b) // 2 < abs(dx_b) + 2 or (hv - ch_b) // 2 < abs(dy_b) + 2:
                                continue
                            p_b = gt[:, :, y0_b - dy_b:y0_b - dy_b + ch_b, x0_b - dx_b:x0_b - dx_b + cw_b]
                            c_b = gt[:, :, y0_b + dy_b:y0_b + dy_b + ch_b, x0_b + dx_b:x0_b + dx_b + cw_b]
                            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                                _, _, _, _, _, _, _, ms_b = model(p_b, c_b, t, return_aux=True, return_ms=True)
                                ms_b_cold, ms_b_roll, ms_b_rev, ms_b_stop = None, None, None, None
                                ch_r, cw_r = ch_b, cw_b
                                if args.arch == "fastnet_temp":
                                    # True 2-pair rollout on DISTINCT pairs (F0, F2) -> (F2, F4) with exact same-pair Cold vs Warm!
                                    ch_r = ((int(hv * 0.72)) // 32) * 32
                                    cw_r = ((int(wv * 0.72)) // 32) * 32
                                    y0_r, x0_r = (hv - ch_r) // 2, (wv - cw_r) // 2
                                    if ch_r >= 64 and cw_r >= 64 and x0_r >= 2 * abs(dx_b) + 2 and y0_r >= 2 * abs(dy_b) + 2:
                                        f0_r = gt[:, :, y0_r - 2 * dy_b:y0_r - 2 * dy_b + ch_r, x0_r - 2 * dx_b:x0_r - 2 * dx_b + cw_r]
                                        f2_r = gt[:, :, y0_r:y0_r + ch_r, x0_r:x0_r + cw_r]
                                        f4_r = gt[:, :, y0_r + 2 * dy_b:y0_r + 2 * dy_b + ch_r, x0_r + 2 * dx_b:x0_r + 2 * dx_b + cw_r]
                                        # 0) Cold baseline on exact same (F2, F4) pair (history=None)
                                        _, _, _, _, _, _, _, ms_b_cold = model(
                                            f2_r, f4_r, t, return_aux=True, return_ms=True,
                                        )
                                        prior_fwd = model.predict_d32_step(f0_r, f2_r, t)
                                        h32_r, w32_r = prior_fwd.shape[2], prior_fwd.shape[3]
                                        hp_ones = torch.ones((1, 1, h32_r, w32_r), device=dev, dtype=prior_fwd.dtype)
                                        # 1) Continuation: Pair 1 (F0,F2) -> Pair 2 (F2,F4)
                                        _, _, _, _, _, _, _, ms_b_roll = model(
                                            f2_r, f4_r, t, return_aux=True, return_ms=True,
                                            prev_flow32=prior_fwd, has_prev=hp_ones,
                                        )
                                        # 2) Sharp reversal: Pair 1 (F4,F2, opposite motion) -> Pair 2 (F2,F4)
                                        prior_rev = model.predict_d32_step(f4_r, f2_r, t)
                                        _, _, _, _, _, _, _, ms_b_rev = model(
                                            f2_r, f4_r, t, return_aux=True, return_ms=True,
                                            prev_flow32=prior_rev, has_prev=hp_ones,
                                        )
                                        # 3) Sudden stop: Pair 1 (F0,F2, moving) -> Pair 2 (F2,F2, static)
                                        _, _, _, _, _, _, _, ms_b_stop = model(
                                            f2_r, f2_r, t, return_aux=True, return_ms=True,
                                            prev_flow32=prior_fwd, has_prev=hp_ones,
                                        )
                            # Bidirectional EPE (M->A = +d, M->B = -d) on valid interior in full-res pixels
                            for li_b, pf_b in ((0, ms_b[0]), (3, ms_b[3])):
                                hl_b, wl_b = pf_b.shape[2], pf_b.shape[3]
                                sx_b, sy_b = float(cw_b) / float(wl_b), float(ch_b) / float(hl_b)
                                ua_b = pf_b[:, 0].float() * sx_b
                                va_b = pf_b[:, 1].float() * sy_b
                                ub_b = pf_b[:, 2].float() * sx_b
                                vb_b = pf_b[:, 3].float() * sy_b
                                m_x = int(math.ceil(abs(dx_b) / sx_b)) if dx_b != 0 else 0
                                m_y = int(math.ceil(abs(dy_b) / sy_b)) if dy_b != 0 else 0
                                if wl_b > 2 * m_x and hl_b > 2 * m_y:
                                    y_sl = slice(m_y, hl_b - m_y) if m_y > 0 else slice(None)
                                    x_sl = slice(m_x, wl_b - m_x) if m_x > 0 else slice(None)
                                    ua_b, va_b = ua_b[:, y_sl, x_sl], va_b[:, y_sl, x_sl]
                                    ub_b, vb_b = ub_b[:, y_sl, x_sl], vb_b[:, y_sl, x_sl]
                                epe_a = float(torch.sqrt((ua_b - float(dx_b)).pow(2) + (va_b - float(dy_b)).pow(2) + 1e-8).mean().item())
                                epe_b = float(torch.sqrt((ub_b + float(dx_b)).pow(2) + (vb_b + float(dy_b)).pow(2) + 1e-8).mean().item())
                                epe_bi = 0.5 * (epe_a + epe_b)
                                if li_b == 0:
                                    diag_pan_epe32 += epe_bi
                                else:
                                    diag_pan_epe4 += epe_bi
                                    diag_pan_epe4_a += epe_a
                                    diag_pan_epe4_b += epe_b
                            if ms_b_roll is not None:
                                def _calc_epe4(pf_m: torch.Tensor, tdx: float, tdy: float) -> float:
                                    hl_m, wl_m = pf_m.shape[2], pf_m.shape[3]
                                    sx_m, sy_m = float(cw_r) / float(wl_m), float(ch_r) / float(hl_m)
                                    ua_m, va_m = pf_m[:, 0].float() * sx_m, pf_m[:, 1].float() * sy_m
                                    ub_m, vb_m = pf_m[:, 2].float() * sx_m, pf_m[:, 3].float() * sy_m
                                    mx_m = int(math.ceil(abs(tdx) / sx_m)) if tdx != 0 else 0
                                    my_m = int(math.ceil(abs(tdy) / sy_m)) if tdy != 0 else 0
                                    if wl_m > 2 * mx_m and hl_m > 2 * my_m:
                                        ys_m = slice(my_m, hl_m - my_m) if my_m > 0 else slice(None)
                                        xs_m = slice(mx_m, wl_m - mx_m) if mx_m > 0 else slice(None)
                                        ua_m, va_m = ua_m[:, ys_m, xs_m], va_m[:, ys_m, xs_m]
                                        ub_m, vb_m = ub_m[:, ys_m, xs_m], vb_m[:, ys_m, xs_m]
                                    ea_m = float(torch.sqrt((ua_m - tdx).pow(2) + (va_m - tdy).pow(2) + 1e-8).mean().item())
                                    eb_m = float(torch.sqrt((ub_m + tdx).pow(2) + (vb_m + tdy).pow(2) + 1e-8).mean().item())
                                    return 0.5 * (ea_m + eb_m)
                                diag_pan_epe4_cold += _calc_epe4(ms_b_cold[3], float(dx_b), float(dy_b))
                                diag_pan_epe4_roll += _calc_epe4(ms_b_roll[3], float(dx_b), float(dy_b))
                                diag_pan_epe4_rev += _calc_epe4(ms_b_rev[3], float(dx_b), float(dy_b))
                                diag_pan_epe4_stop += _calc_epe4(ms_b_stop[3], 0.0, 0.0)
                                diag_roll_cnt += 1
                            diag_pan_cnt += 1
                if preview_batch is None:
                    preview_batch = (prev, pred, gt, cur)

        tr_avg = tr_loss.item() / len(train_dl)
        val_l1, val_mse = val_totals.tolist()
        val_avg = val_l1 / max(1, len(val_dl))
        mse_avg = max(1e-10, val_mse / max(1, len(val_dl)))
        psnr = 10.0 * math.log10(1.0 / mse_avg)
        dt = time.perf_counter() - t0

        ckpt_payload = {
            "state": model.state_dict(),
            "arch": args.arch,
            "base_ch": args.base_ch,
            "b2_mid": args.b2_mid,
            "scales": args.scales,
            "experts": args.experts,
        }
        is_best = val_avg < best_val
        if is_best:
            best_val = val_avg
            torch.save(ckpt_payload, args.out / "best.tmp")
            os.replace(args.out / "best.tmp", args.out / "best.pt")

        is_best_m = False
        cur_epe4 = diag_pan_epe4 / diag_pan_cnt if diag_pan_cnt > 0 else 1e9
        cur_epe4_cold = diag_pan_epe4_cold / diag_roll_cnt if diag_roll_cnt > 0 else cur_epe4
        cur_epe4_roll = diag_pan_epe4_roll / diag_roll_cnt if diag_roll_cnt > 0 else cur_epe4
        cur_epe4_rev  = diag_pan_epe4_rev  / diag_roll_cnt if diag_roll_cnt > 0 else cur_epe4
        cur_epe4_stop = diag_pan_epe4_stop / diag_roll_cnt if diag_roll_cnt > 0 else 0.0
        motion_score = (
            (0.35 * cur_epe4_cold + 0.35 * cur_epe4_roll + 0.20 * cur_epe4_rev + 0.10 * cur_epe4_stop)
            if args.arch == "fastnet_temp"
            else cur_epe4
        )
        if diag_pan_cnt > 0 and motion_score < best_epe4:
            best_epe4 = motion_score
            is_best_m = True
            torch.save(ckpt_payload, args.out / "best_motion.tmp")
            os.replace(args.out / "best_motion.tmp", args.out / "best_motion.pt")

        is_best_t = False
        if args.arch == "fastnet_temp" and diag_roll_cnt > 0:
            cold_ok = (baseline_cold >= 1e8) or (cur_epe4_cold <= baseline_cold * 1.02)
            psnr_ok = (baseline_psnr <= 0.0) or (psnr >= baseline_psnr - 0.05)
            gain_ok = (cur_epe4_roll < cur_epe4_cold)
            if cold_ok and psnr_ok and gain_ok and motion_score < best_temp_score:
                best_temp_score = motion_score
                is_best_t = True
                torch.save(ckpt_payload, args.out / "best_temporal.tmp")
                os.replace(args.out / "best_temporal.tmp", args.out / "best_temporal.pt")

        # Verify frozen weights remained bit-exact
        f_diff = 0.0
        if is_ft and args.arch == "fastnet_temp" and freeze_stage in (1, 2):
            f_diff = _check_frozen_diff(freeze_stage)
            if f_diff > 0.0:
                print(f"WARNING: frozen_max_abs_diff={f_diff:.6f} (expected 0.000000)!", flush=True)

        # Save lightweight weights-only per-epoch checkpoint (~260 KB for FastNet) + last.pt
        torch.save(ckpt_payload, args.out / f"ep{ep:02d}.tmp")
        os.replace(args.out / f"ep{ep:02d}.tmp", args.out / f"ep{ep:02d}.pt")
        torch.save(ckpt_payload, args.out / "last.tmp")
        os.replace(args.out / "last.tmp", args.out / "last.pt")

        # Atomic full resume checkpoint (optimizer, scaler, epoch, opt_step, best metrics, RNG states)
        resume_payload = {
            **ckpt_payload,
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": ep,
            "opt_step": opt_step,
            "lr": args.lr,
            "is_ft": is_ft,
            "warmup_steps": warmup_steps,
            "total_opt_steps": total_opt_steps,
            "best_val": best_val,
            "best_epe4": best_epe4,
            "best_temp_score": best_temp_score,
            "baseline_psnr": baseline_psnr,
            "baseline_cold": baseline_cold,
            "freeze_stage": freeze_stage,
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
        }
        torch.save(resume_payload, args.out / "resume.tmp")
        os.replace(args.out / "resume.tmp", args.out / "resume.pt")

        if preview_batch is not None and (ep == 1 or ep % 5 == 0 or is_best):
            save_preview(*preview_batch, args.out / f"preview_ep{ep:02d}.png")

        tags = []
        if is_best:
            tags.append("BEST")
        if is_best_m:
            tags.append("BEST-M")
        if is_best_t:
            tags.append("BEST-T")
        tag = f" [{' '.join(tags)}]" if tags else ""
        diag_str = ""
        if is_fastnet_arch and diag_warp_ab > 0.0:
            wdrop = diag_raw_ab / max(diag_warp_ab, 1e-6)
            msoft = 100.0 * diag_soft_num / max(diag_soft_den, 1.0)
            macc = 100.0 * diag_acc_num / max(diag_soft_den, 1.0)
            diag_str = f" | drop {wdrop:.2f}x | soft {msoft:.1f}% | macc {macc:.1f}%"
            if diag_pan_cnt > 0:
                epe32_v = diag_pan_epe32 / diag_pan_cnt
                epe4_a = diag_pan_epe4_a / diag_pan_cnt
                epe4_b = diag_pan_epe4_b / diag_pan_cnt
                diag_str += f" | epe32 {epe32_v:.1f} epe4 {cur_epe4:.1f} (A:{epe4_a:.1f}/B:{epe4_b:.1f})"
                if args.arch == "fastnet_temp" and diag_roll_cnt > 0:
                    epe4_roll = diag_pan_epe4_roll / diag_roll_cnt
                    epe4_rev = diag_pan_epe4_rev / diag_roll_cnt
                    epe4_stop = diag_pan_epe4_stop / diag_roll_cnt
                    epe4_cold = diag_pan_epe4_cold / diag_roll_cnt
                    t_gain = ((epe4_cold - epe4_roll) / max(epe4_cold, 1e-6)) * 100.0
                    diag_str += f" | cold {epe4_cold:.1f}->warm {epe4_roll:.1f} ({t_gain:+.1f}%) rev {epe4_rev:.1f} stop {epe4_stop:.1f}"
        fdiff_str = f" | fdiff {f_diff:.6f}" if (is_ft and args.arch == "fastnet_temp" and freeze_stage in (1, 2)) else ""
        print(
            f"epoch {ep:02d}/{args.epochs} | {dt:.1f}s | train_loss {tr_avg:.4f} | "
            f"val_l1 {val_avg:.4f} | val_psnr {psnr:.2f} dB{diag_str}{fdiff_str}{tag}",
            flush=True,
        )
        # Guarded staged unfreeze: NEVER unfreeze if temporal memory has not shown positive Cold->Warm gain
        if is_ft and args.arch == "fastnet_temp" and diag_roll_cnt > 0:
            psnr_guard = (baseline_psnr <= 0.0) or (psnr >= baseline_psnr - 0.05)
            gain_guard = (cur_epe4_roll < cur_epe4_cold)
            if freeze_stage == 1 and ep >= 2:
                if gain_guard and psnr_guard:
                    freeze_stage = 2
                    opt = _build_temp_optimizer(freeze_stage)
                    opt.register_step_post_hook(_on_opt_step)
                    set_step_lr(opt_step + 1)
                    print(f"[UNFREEZE] Ep {ep}: positive temporal gain confirmed -> advancing to Stage 2 (d32 unfrozen).", flush=True)
                else:
                    print(f"[FREEZE GUARD] Ep {ep}: keeping Stage 1 frozen (cold={cur_epe4_cold:.2f}, warm={cur_epe4_roll:.2f}, psnr={psnr:.2f}).", flush=True)
            elif freeze_stage == 2 and ep >= 4:
                if gain_guard and psnr_guard:
                    freeze_stage = 3
                    opt = _build_temp_optimizer(freeze_stage)
                    opt.register_step_post_hook(_on_opt_step)
                    set_step_lr(opt_step + 1)
                    print(f"[UNFREEZE] Ep {ep}: Stage 2 stable -> advancing to Stage 3 (full model low-LR fine-tune).", flush=True)
                else:
                    print(f"[FREEZE GUARD] Ep {ep}: keeping Stage 2 frozen (cold={cur_epe4_cold:.2f}, warm={cur_epe4_roll:.2f}, psnr={psnr:.2f}).", flush=True)

    if (args.out / "best.pt").exists():
        ckpt = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state"])
    # HLSL export is performed separately by the night runner.


if __name__ == "__main__":
    main()