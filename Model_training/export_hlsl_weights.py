#!/usr/bin/env python3
"""Export trained FlowScale / OSFG PyTorch checkpoint (best.pt) into a packed binary weight file.

Supports:
  - FSNW v12 experimental FastNet v5 (requires a new D3D12 runtime) and v8-v11
  - FSNW v3/v4/v5/v6 (FP32 vec4, legacy D3D11 cs_5_0 FlowMaskLite / FlowCorrSynth)
  - FSNW v7 (FP16 float16_t4 + 43-layer offset table + CRC32, D3D12 cs_6_2 FlowIFRNet)
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # Allows pure-NumPy unit testing of packing logic without torch


# ---------------------------------------------------------------------------
# Common 4-channel-aligned packing helpers
# ---------------------------------------------------------------------------

def pad_to_4(arr: np.ndarray, axis: int) -> np.ndarray:
    rem = arr.shape[axis] % 4
    if rem == 0:
        return arr
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (0, 4 - rem)
    return np.pad(arr, pad_w, mode="constant")


def pack_conv3x3(w: np.ndarray, b: np.ndarray, dtype=np.float32) -> np.ndarray:
    cout, cin, kh, kw = w.shape
    assert kh == 3 and kw == 3, f"Expected 3x3 conv, got {w.shape}"
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32), 1)
    in_slices = w_pad.shape[1] // 4
    w_vec = np.zeros((cout * in_slices * 9, 4), dtype=np.float32)
    for oc in range(cout):
        for islice in range(in_slices):
            for ky in range(3):
                for kx in range(3):
                    idx = (oc * in_slices + islice) * 9 + (ky * 3 + kx)
                    w_vec[idx] = w_pad[oc, islice * 4:(islice + 1) * 4, ky, kx]
    return np.concatenate([b_pad, w_vec], axis=0).astype(dtype)


def pack_dw3x3(w: np.ndarray, b: np.ndarray, dtype=np.float32) -> np.ndarray:
    cmid = w.shape[0]
    assert w.shape[1:] == (1, 3, 3), f"Expected depthwise 3x3, got {w.shape}"
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32).reshape(cmid, 9), 0)
    mid_slices = w_pad.shape[0] // 4
    w_vec = np.zeros((mid_slices * 9, 4), dtype=np.float32)
    for islice in range(mid_slices):
        for k in range(9):
            w_vec[islice * 9 + k] = w_pad[islice * 4:(islice + 1) * 4, k]
    return np.concatenate([b_pad, w_vec], axis=0).astype(dtype)


def pack_pw1x1(w: np.ndarray, b: np.ndarray, dtype=np.float32) -> np.ndarray:
    if w.ndim == 4:
        cout, cin, kh, kw = w.shape
        assert kh == 1 and kw == 1, f"Expected 1x1 conv, got {w.shape}"
        w2 = w.reshape(cout, cin)
    elif w.ndim == 2:
        cout, cin = w.shape
        w2 = w
    else:
        raise ValueError(f"Unsupported pw1x1/linear weight shape: {w.shape}")
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w2.astype(np.float32), 1)
    in_slices = w_pad.shape[1] // 4
    w_vec = np.zeros((cout * in_slices, 4), dtype=np.float32)
    for oc in range(cout):
        for islice in range(in_slices):
            w_vec[oc * in_slices + islice] = w_pad[oc, islice * 4:(islice + 1) * 4]
    return np.concatenate([b_pad, w_vec], axis=0).astype(dtype)


def pack_condconv1x1(w: np.ndarray, b: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Pack CondConv2d [K, cout, cin, 1, 1] + [K, cout] as K consecutive pack_pw1x1 slabs."""
    if w.ndim == 4:
        # Single-expert fallback (experts == 1 stored as nn.Conv2d)
        return pack_pw1x1(w, b, dtype=dtype)
    experts = w.shape[0]
    slabs = [pack_pw1x1(w[e], b[e], dtype=dtype) for e in range(experts)]
    return np.concatenate(slabs, axis=0)


# ---------------------------------------------------------------------------
# FSNW v7 (FlowIFRNet, D3D12 cs_6_2 FP16)
# ---------------------------------------------------------------------------

# Exact 43-layer order matching src/framegen/shaders_d3d12/ifrnet_common.hlsli
IFRNET_LAYERS: list[tuple[str, str, int, int]] = [
    # PyramidEncoder (11 layers: 0..10)
    ("enc.s1.0", "conv3x3", 3, 16),
    ("enc.s1.2", "dw3x3", 16, 16),
    ("enc.s1.3", "pw1x1", 16, 16),
    ("enc.s2.0", "conv3x3", 16, 24),
    ("enc.s2.2", "conv3x3", 24, 24),
    ("enc.s3.0", "conv3x3", 24, 32),
    ("enc.s3.2", "conv3x3", 32, 32),
    ("enc.s4.0", "conv3x3", 32, 48),
    ("enc.s4.2", "conv3x3", 48, 48),
    ("enc.s5.0", "conv3x3", 48, 48),
    ("enc.s5.2", "conv3x3", 48, 48),
    # FrameRouter (2 layers: 11..12; cout of layer 12 == experts)
    ("router.net.0", "linear", 144, 32),
    ("router.net.2", "linear", 32, -1),
    # Decoder d32 (6 layers: 13..18)
    ("d32.in_proj", "pw1x1", 133, 48),
    ("d32.dw", "dw3x3", 48, 48),
    ("d32.pw_moe", "cond1x1", 48, 48),
    ("d32.dw2", "dw3x3", 48, 48),
    ("d32.pw2", "pw1x1", 48, 48),
    ("d32.out_conv", "conv3x3", 48, 37),
    # Decoder d16 (6 layers: 19..24)
    ("d16.in_proj", "pw1x1", 143, 48),
    ("d16.dw", "dw3x3", 48, 48),
    ("d16.pw_moe", "cond1x1", 48, 48),
    ("d16.dw2", "dw3x3", 48, 48),
    ("d16.pw2", "pw1x1", 48, 48),
    ("d16.out_conv", "conv3x3", 48, 37),
    # Decoder d8 (6 layers: 25..30)
    ("d8.in_proj", "pw1x1", 102, 32),
    ("d8.dw", "dw3x3", 32, 32),
    ("d8.pw_moe", "cond1x1", 32, 32),
    ("d8.dw2", "dw3x3", 32, 32),
    ("d8.pw2", "pw1x1", 32, 32),
    ("d8.out_conv", "pw1x1", 32, 29),
    # Decoder d4 (6 layers: 31..36)
    ("d4.in_proj", "pw1x1", 78, 24),
    ("d4.dw", "dw3x3", 24, 24),
    ("d4.pw_moe", "cond1x1", 24, 24),
    ("d4.dw2", "dw3x3", 24, 24),
    ("d4.pw2", "pw1x1", 24, 24),
    ("d4.out_conv", "pw1x1", 24, 21),
    # Decoder d2 (6 layers: 37..42)
    ("d2.in_proj", "pw1x1", 54, 16),
    ("d2.dw", "dw3x3", 16, 16),
    ("d2.pw_moe", "cond1x1", 16, 16),
    ("d2.dw2", "dw3x3", 16, 16),
    ("d2.pw2", "pw1x1", 16, 16),
    ("d2.out_conv", "pw1x1", 16, 44),
]

assert len(IFRNET_LAYERS) == 43


def _to_np(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def export_ifrnet_v7(sd: dict[str, Any], experts: int, out: Path, fp16: bool = True) -> dict[str, Any]:
    """Export FlowIFRNet state_dict into FSNW v7 binary format.

    Binary layout (208-byte header + payload):
      Header (32 bytes = 8 x uint32):
        [0] magic          = b"FSNW"
        [1] version        = 7
        [2] arch_id        = 7 (FlowIFRNet)
        [3] experts        = K (1..8, default 4)
        [4] flags          = bit0: 1=FP16 (8B/vec4), 0=FP32 (16B/vec4)
        [5] total_vec4s    = N
        [6] crc32_payload  = zlib.crc32(payload_bytes) & 0xFFFFFFFF
        [7] num_layers     = 43
      Offset table (44 x uint32 = 176 bytes):
        offsets[0..42] = start vec4 index of each layer
        offsets[43]    = total_vec4s (sentinel end)
      Payload:
        N x 4 float16 (or float32) values, tightly packed, little-endian.
    """
    if not (1 <= experts <= 8):
        raise ValueError(f"Unsupported FlowIFRNet experts={experts}, expected 1..8")

    dtype = np.float16 if fp16 else np.float32
    chunks: list[np.ndarray] = []
    offsets: list[int] = []
    cursor = 0

    for name, kind, exp_cin, exp_cout in IFRNET_LAYERS:
        offsets.append(cursor)
        if kind == "cond1x1" and experts == 1 and f"{name}.conv.weight" in sd:
            w = _to_np(sd[f"{name}.conv.weight"])
            b = _to_np(sd[f"{name}.conv.bias"])
        else:
            w = _to_np(sd[f"{name}.weight"])
            b = _to_np(sd[f"{name}.bias"])

        target_cout = experts if exp_cout < 0 else exp_cout
        if kind == "conv3x3":
            assert w.shape == (target_cout, exp_cin, 3, 3), f"{name}: got {w.shape}, expected {(target_cout, exp_cin, 3, 3)}"
            packed = pack_conv3x3(w, b, dtype=dtype)
        elif kind == "dw3x3":
            assert w.shape == (target_cout, 1, 3, 3), f"{name}: got {w.shape}, expected {(target_cout, 1, 3, 3)}"
            packed = pack_dw3x3(w, b, dtype=dtype)
        elif kind in ("pw1x1", "linear"):
            if kind == "pw1x1":
                assert w.shape == (target_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
            else:
                assert w.shape == (target_cout, exp_cin), f"{name}: got {w.shape}"
            packed = pack_pw1x1(w, b, dtype=dtype)
        elif kind == "cond1x1":
            if experts > 1:
                assert w.shape == (experts, target_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
                assert b.shape == (experts, target_cout), f"{name}.bias: got {b.shape}"
            else:
                assert w.shape == (target_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
            packed = pack_condconv1x1(w, b, dtype=dtype)
        else:
            raise ValueError(f"Unknown layer kind: {kind}")

        if not np.isfinite(packed).all():
            raise ValueError(f"Non-finite weights after cast ({dtype}) in layer {name}")
        chunks.append(packed)
        cursor += packed.shape[0]

    offsets.append(cursor)  # sentinel end
    vec4s = np.concatenate(chunks, axis=0)
    assert vec4s.shape == (cursor, 4)
    payload = vec4s.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    flags = 1 if fp16 else 0

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<4s7I", b"FSNW", 7, 7, experts, flags, cursor, crc, len(IFRNET_LAYERS)))
        f.write(struct.pack(f"<{len(offsets)}I", *offsets))
        f.write(payload)

    kb = out.stat().st_size / 1024.0
    print(
        f"Exported {out} (FSNW v7 | FlowIFRNet | experts={experts} | "
        f"{'FP16' if fp16 else 'FP32'} | {cursor} vec4s | {kb:.1f} KB | crc32=0x{crc:08X})"
    )
    return {
        "version": 7,
        "experts": experts,
        "fp16": fp16,
        "total_vec4s": cursor,
        "crc32": crc,
        "offsets": offsets,
        "file_bytes": out.stat().st_size,
    }


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# FSNW v8 (FlowIFRNetLite — OSFG v3, D3D12 cs_6_2 FP16, 29 layers)
# ---------------------------------------------------------------------------

IFRNET_LITE_LAYERS: list[tuple[str, str, int, int]] = [
    # PyramidEncoderLite (8 layers: 0..7)
    ("enc.s1.0", "conv3x3", 3, 16),
    ("enc.s1.2", "conv3x3", 16, 24),
    ("enc.s2.0", "conv3x3", 24, 32),
    ("enc.s2.2", "conv3x3", 32, 32),
    ("enc.s3.0", "conv3x3", 32, 40),
    ("enc.s3.2", "conv3x3", 40, 40),
    ("enc.s4.0", "conv3x3", 40, 40),
    ("enc.s4.2", "conv3x3", 40, 40),
    # FrameRouter (2 layers: 8..9; cout of layer 9 == experts)
    ("router.net.0", "linear", 120, 32),
    ("router.net.2", "linear", 32, -1),
    # Decoder d32 (4 layers: 10..13)
    ("d32.in_proj", "pw1x1", 117, 40),
    ("d32.dw", "dw3x3", 40, 40),
    ("d32.pw_moe", "cond1x1", 40, 40),
    ("d32.out_conv", "conv3x3", 40, 29),
    # Decoder d16 (4 layers: 14..17)
    ("d16.in_proj", "pw1x1", 119, 32),
    ("d16.dw", "dw3x3", 32, 32),
    ("d16.pw_moe", "cond1x1", 32, 32),
    ("d16.out_conv", "conv3x3", 32, 29),
    # Decoder d8 (4 layers: 18..21)
    ("d8.in_proj", "pw1x1", 94, 24),
    ("d8.dw", "dw3x3", 24, 24),
    ("d8.pw_moe", "cond1x1", 24, 24),
    ("d8.out_conv", "pw1x1", 24, 21),
    # Decoder d4 (4 layers: 22..25)
    ("d4.in_proj", "pw1x1", 70, 20),
    ("d4.dw", "dw3x3", 20, 20),
    ("d4.pw_moe", "cond1x1", 20, 20),
    ("d4.out_conv", "pw1x1", 20, 21),
    # PostWarpSynthHead at 1/4 (3 layers: 26..28)
    ("synth.in_proj", "pw1x1", 30, 16),
    ("synth.dw", "dw3x3", 16, 16),
    ("synth.out_conv", "pw1x1", 16, 4),
]

assert len(IFRNET_LITE_LAYERS) == 29


def export_ifrnet_lite_v8(sd: dict[str, Any], experts: int, out: Path, fp16: bool = True) -> dict[str, Any]:
    """Export FlowIFRNetLite (v3) state_dict into FSNW v8 binary format (29-layer offset table + CRC32)."""
    if not (1 <= experts <= 8):
        raise ValueError(f"Unsupported FlowIFRNetLite experts={experts}, expected 1..8")

    dtype = np.float16 if fp16 else np.float32
    chunks: list[np.ndarray] = []
    offsets: list[int] = []
    cursor = 0

    for name, kind, exp_cin, exp_cout in IFRNET_LITE_LAYERS:
        offsets.append(cursor)
        if kind == "cond1x1" and experts == 1 and f"{name}.conv.weight" in sd:
            w = _to_np(sd[f"{name}.conv.weight"])
            b = _to_np(sd[f"{name}.conv.bias"])
        else:
            w = _to_np(sd[f"{name}.weight"])
            b = _to_np(sd[f"{name}.bias"])

        target_cout = experts if exp_cout < 0 else exp_cout
        if kind == "conv3x3":
            assert w.shape == (target_cout, exp_cin, 3, 3), f"{name}: got {w.shape}, expected {(target_cout, exp_cin, 3, 3)}"
            packed = pack_conv3x3(w, b, dtype=dtype)
        elif kind == "dw3x3":
            assert w.shape == (target_cout, 1, 3, 3), f"{name}: got {w.shape}, expected {(target_cout, 1, 3, 3)}"
            packed = pack_dw3x3(w, b, dtype=dtype)
        elif kind in ("pw1x1", "linear"):
            if kind == "pw1x1":
                assert w.shape == (target_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
            else:
                assert w.shape == (target_cout, exp_cin), f"{name}: got {w.shape}"
            packed = pack_pw1x1(w, b, dtype=dtype)
        elif kind == "cond1x1":
            if experts > 1:
                assert w.shape == (experts, target_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
                assert b.shape == (experts, target_cout), f"{name}.bias: got {b.shape}"
            else:
                assert w.shape == (target_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
            packed = pack_condconv1x1(w, b, dtype=dtype)
        else:
            raise ValueError(f"Unknown layer kind: {kind}")

        if not np.isfinite(packed).all():
            raise ValueError(f"Non-finite weights after cast ({dtype}) in layer {name}")
        chunks.append(packed)
        cursor += packed.shape[0]

    offsets.append(cursor)
    vec4s = np.concatenate(chunks, axis=0)
    assert vec4s.shape == (cursor, 4)
    payload = vec4s.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    flags = 1 if fp16 else 0

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<4s7I", b"FSNW", 8, 8, experts, flags, cursor, crc, len(IFRNET_LITE_LAYERS)))
        f.write(struct.pack(f"<{len(offsets)}I", *offsets))
        f.write(payload)

    kb = out.stat().st_size / 1024.0
    print(
        f"Exported {out} (FSNW v8 | FlowIFRNetLite | experts={experts} | "
        f"{'FP16' if fp16 else 'FP32'} | {cursor} vec4s | {kb:.1f} KB | crc32=0x{crc:08X})"
    )
    return {
        "version": 8,
        "experts": experts,
        "fp16": fp16,
        "total_vec4s": cursor,
        "crc32": crc,
        "offsets": offsets,
        "file_bytes": out.stat().st_size,
    }


def pack_conv4x4(w: np.ndarray, b: np.ndarray, dtype=np.float16) -> np.ndarray:
    """Pack Conv4x4 (cout, cin, 4, 4) + bias (cout,) into vec4s:
    [bias_vec4s (oslices), for oc in range(cout): for isl in range(islices): for k in range(16): vec4]."""
    cout, cin, kh, kw = w.shape
    assert kh == 4 and kw == 4
    oslices = (cout + 3) // 4
    islices = (cin + 3) // 4
    b_pad = np.zeros((oslices * 4,), dtype=np.float32)
    b_pad[:cout] = b.astype(np.float32)
    bias_v4 = b_pad.reshape(oslices, 4)

    w_pad = np.zeros((cout, islices * 4, 16), dtype=np.float32)
    w_pad[:, :cin, :] = w.astype(np.float32).reshape(cout, cin, 16)
    # shape: (cout, islices, 4, 16) -> transpose -> (cout, islices, 16, 4)
    w_v4 = w_pad.reshape(cout, islices, 4, 16).transpose(0, 1, 3, 2).reshape(-1, 4)
    return np.concatenate([bias_v4, w_v4], axis=0).astype(dtype)


FASTNET_V9_LAYERS: list[tuple[str, str, int, int]] = [
    # Encoder (3 layers)
    ("enc.s4",       "conv4x4",  3, 24),
    ("enc.s8",       "conv3x3", 24, 32),
    ("enc.s16",      "conv3x3", 32, 40),
    # Decoder d16 (4 layers)
    ("d16.in_proj",  "pw1x1",   99, 32),
    ("d16.dw",       "dw3x3",   32, 32),
    ("d16.pw",       "pw1x1",   32, 32),
    ("d16.out_conv", "conv3x3", 32, 21),
    # Decoder d8 (4 layers)
    ("d8.in_proj",   "pw1x1",   86, 32),
    ("d8.dw",        "dw3x3",   32, 32),
    ("d8.pw",        "pw1x1",   32, 32),
    ("d8.out_conv",  "pw1x1",   32, 21),
    # Decoder d4 (4 layers)
    ("d4.in_proj",   "pw1x1",   70, 24),
    ("d4.dw",        "dw3x3",   24, 24),
    ("d4.pw",        "pw1x1",   24, 24),
    ("d4.out_conv",  "pw1x1",   24, 21),
    # PostWarpSynthHead at 1/4 (3 layers)
    ("synth.in_proj",  "pw1x1", 30, 16),
    ("synth.dw",       "dw3x3", 16, 16),
    ("synth.out_conv", "pw1x1", 16,  4),
]


def export_fastnet_v9(sd: dict[str, Any], out: Path, fp16: bool = True) -> dict[str, Any]:
    """Export FlowFastNet (v4) state_dict into FSNW v9 binary format (18-layer offset table + CRC32)."""
    dtype = np.float16 if fp16 else np.float32
    chunks: list[np.ndarray] = []
    offsets: list[int] = []
    cursor = 0

    for name, kind, exp_cin, exp_cout in FASTNET_V9_LAYERS:
        offsets.append(cursor)
        w = _to_np(sd[f"{name}.weight"])
        b = _to_np(sd[f"{name}.bias"])
        if kind == "conv4x4":
            assert w.shape == (exp_cout, exp_cin, 4, 4), f"{name}: got {w.shape}"
            packed = pack_conv4x4(w, b, dtype=dtype)
        elif kind == "conv3x3":
            assert w.shape == (exp_cout, exp_cin, 3, 3), f"{name}: got {w.shape}"
            packed = pack_conv3x3(w, b, dtype=dtype)
        elif kind == "dw3x3":
            assert w.shape == (exp_cout, 1, 3, 3), f"{name}: got {w.shape}"
            packed = pack_dw3x3(w, b, dtype=dtype)
        elif kind == "pw1x1":
            assert w.shape == (exp_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
            packed = pack_pw1x1(w, b, dtype=dtype)
        else:
            raise ValueError(f"Unknown layer kind: {kind}")

        if not np.isfinite(packed).all():
            raise ValueError(f"Non-finite weights after cast ({dtype}) in layer {name}")
        chunks.append(packed)
        cursor += packed.shape[0]

    offsets.append(cursor)
    vec4s = np.concatenate(chunks, axis=0)
    assert vec4s.shape == (cursor, 4)
    payload = vec4s.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    flags = 1 if fp16 else 0

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<4s7I", b"FSNW", 9, 9, 1, flags, cursor, crc, len(FASTNET_V9_LAYERS)))
        f.write(struct.pack(f"<{len(offsets)}I", *offsets))
        f.write(payload)

    kb = out.stat().st_size / 1024.0
    print(
        f"Exported {out} (FSNW v9 | FlowFastNet | {'FP16' if fp16 else 'FP32'} | "
        f"{cursor} vec4s | {kb:.1f} KB | crc32=0x{crc:08X})"
    )
    return {
        "version": 9,
        "experts": 1,
        "fp16": fp16,
        "total_vec4s": cursor,
        "crc32": crc,
        "offsets": offsets,
        "file_bytes": out.stat().st_size,
    }

FASTNET_V10_LAYERS: list[tuple[str, str, int, int]] = [
    # Encoder (4 layers: 0..3)
    ("enc.s4",       "conv4x4",  3, 24),
    ("enc.s8",       "conv3x3", 24, 32),
    ("enc.s16",      "conv3x3", 32, 40),
    ("enc.s32",      "conv3x3", 40, 40),
    # Decoder d32 (4 layers: 4..7)
    ("d32.in_proj",  "pw1x1",  117, 32),
    ("d32.dw",       "dw3x3",   32, 32),
    ("d32.pw",       "pw1x1",   32, 32),
    ("d32.out_conv", "conv3x3", 32, 21),
    # Decoder d16 (4 layers: 8..11)
    ("d16.in_proj",  "pw1x1",  111, 32),
    ("d16.dw",       "dw3x3",   32, 32),
    ("d16.pw",       "pw1x1",   32, 32),
    ("d16.out_conv", "conv3x3", 32, 21),
    # Decoder d8 (4 layers: 12..15)
    ("d8.in_proj",   "pw1x1",   86, 32),
    ("d8.dw",        "dw3x3",   32, 32),
    ("d8.pw",        "pw1x1",   32, 32),
    ("d8.out_conv",  "pw1x1",   32, 21),
    # Decoder d4 (4 layers: 16..19)
    ("d4.in_proj",   "pw1x1",   70, 24),
    ("d4.dw",        "dw3x3",   24, 24),
    ("d4.pw",        "pw1x1",   24, 24),
    ("d4.out_conv",  "pw1x1",   24, 21),
    # PostWarpSynthHead at 1/4 (3 layers: 20..22)
    ("synth.in_proj",  "pw1x1", 30, 16),
    ("synth.dw",       "dw3x3", 16, 16),
    ("synth.out_conv", "pw1x1", 16,  4),
]

assert len(FASTNET_V10_LAYERS) == 23

# FSNW v11 (FlowFastNet v4.6 Temporal): identical 23 layers, d32.in_proj = 122ch (+4 prev_flow +1 has_prev)
FASTNET_V11_LAYERS: list[tuple[str, str, int, int]] = [
    (name, kind, 122 if name == "d32.in_proj" else cin, cout)
    for (name, kind, cin, cout) in FASTNET_V10_LAYERS
]
assert len(FASTNET_V11_LAYERS) == 23


def _export_fastnet_v10_or_v11(
    sd: dict[str, Any],
    out: Path,
    layers: list[tuple[str, str, int, int]],
    version: int,
    arch_label: str,
    fp16: bool = True,
) -> dict[str, Any]:
    dtype = np.float16 if fp16 else np.float32
    chunks: list[np.ndarray] = []
    offsets: list[int] = []
    cursor = 0

    for name, kind, exp_cin, exp_cout in layers:
        offsets.append(cursor)
        w = _to_np(sd[f"{name}.weight"])
        b = _to_np(sd[f"{name}.bias"])
        if kind == "conv4x4":
            assert w.shape == (exp_cout, exp_cin, 4, 4), f"{name}: got {w.shape}"
            packed = pack_conv4x4(w, b, dtype=dtype)
        elif kind == "conv3x3":
            assert w.shape == (exp_cout, exp_cin, 3, 3), f"{name}: got {w.shape}"
            packed = pack_conv3x3(w, b, dtype=dtype)
        elif kind == "dw3x3":
            assert w.shape == (exp_cout, 1, 3, 3), f"{name}: got {w.shape}"
            packed = pack_dw3x3(w, b, dtype=dtype)
        elif kind == "pw1x1":
            assert w.shape == (exp_cout, exp_cin, 1, 1), f"{name}: got {w.shape}"
            packed = pack_pw1x1(w, b, dtype=dtype)
        else:
            raise ValueError(f"Unknown layer kind: {kind}")

        if not np.isfinite(packed).all():
            raise ValueError(f"Non-finite weights after cast ({dtype}) in layer {name}")
        chunks.append(packed)
        cursor += packed.shape[0]

    offsets.append(cursor)
    vec4s = np.concatenate(chunks, axis=0)
    assert vec4s.shape == (cursor, 4)
    payload = vec4s.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    flags = 1 if fp16 else 0

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<4s7I", b"FSNW", version, version, 1, flags, cursor, crc, len(layers)))
        f.write(struct.pack(f"<{len(offsets)}I", *offsets))
        f.write(payload)

    kb = out.stat().st_size / 1024.0
    print(
        f"Exported {out} (FSNW v{version} | {arch_label} | {'FP16' if fp16 else 'FP32'} | "
        f"{cursor} vec4s | {kb:.1f} KB | crc32=0x{crc:08X})"
    )
    return {
        "version": version,
        "experts": 1,
        "fp16": fp16,
        "total_vec4s": cursor,
        "crc32": crc,
        "offsets": offsets,
        "file_bytes": out.stat().st_size,
    }


def export_fastnet_v10(sd: dict[str, Any], out: Path, fp16: bool = True) -> dict[str, Any]:
    """Export FlowFastNet v4.5 (with s32/d32) state_dict into FSNW v10 binary format (23-layer offset table + CRC32)."""
    return _export_fastnet_v10_or_v11(sd, out, FASTNET_V10_LAYERS, 10, "FlowFastNet v4.5", fp16=fp16)


def export_fastnet_v11(sd: dict[str, Any], out: Path, fp16: bool = True) -> dict[str, Any]:
    """Export FlowFastNet v4.6 Temporal state_dict into FSNW v11 binary format (23-layer offset table + CRC32)."""
    return _export_fastnet_v10_or_v11(sd, out, FASTNET_V11_LAYERS, 11, "FlowFastNet v4.6 Temporal", fp16=fp16)


# Legacy FSNW v3-v6 (FlowMaskLite / FlowCorrSynth)
# ---------------------------------------------------------------------------

def export_legacy(ckpt: dict, out: Path) -> None:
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

    chunks: list[np.ndarray] = []
    if arch in ("corr", "synth"):
        chunks.append(pack_conv3x3(_to_np(sd["enc.net.0.weight"]), _to_np(sd["enc.net.0.bias"])))
        chunks.append(pack_conv3x3(_to_np(sd["enc.net.2.weight"]), _to_np(sd["enc.net.2.bias"])))

    if scales == 6:
        prefixes = ("b32", "b16", "b8", "b4", "b2", "refine")
    elif scales == 5:
        prefixes = ("b16", "b8", "b4", "b2", "refine")
    elif scales == 4:
        prefixes = ("b8", "b4", "b2", "refine")
    else:
        prefixes = ("b4", "b2", "refine")

    if arch == "synth":
        prefixes = prefixes + ("synth",)

    for p in prefixes:
        chunks.append(pack_conv3x3(_to_np(sd[f"{p}.net.0.weight"]), _to_np(sd[f"{p}.net.0.bias"])))
        chunks.append(pack_dw3x3(_to_np(sd[f"{p}.net.2.weight"]), _to_np(sd[f"{p}.net.2.bias"])))
        chunks.append(pack_pw1x1(_to_np(sd[f"{p}.net.3.weight"]), _to_np(sd[f"{p}.net.3.bias"])))
        chunks.append(pack_conv3x3(_to_np(sd[f"{p}.net.5.weight"]), _to_np(sd[f"{p}.net.5.bias"])))

    vec4s = np.concatenate(chunks, axis=0).astype(np.float32)
    b32_in = int(sd["b32.net.0.weight"].shape[1]) if "b32.net.0.weight" in sd else 0
    if arch == "synth" and scales == 6 and b32_in not in (28, 46):
        raise ValueError(f"Unsupported b32 width {b32_in}. Runtime needs 28 (v5) or 46 (v6).")
    if not np.isfinite(vec4s).all():
        raise ValueError("Non-finite weights")
    if not (1 <= base_ch <= 32 and 1 <= b2_mid <= 32 and 3 <= scales <= 6):
        raise ValueError("Invalid FSNW header")

    def slices(c): return (c + 3) // 4
    def conv(i, o): return slices(o) + 9 * o * slices(i)
    def block(i, m, o): return conv(i, m) + 11 * slices(m) + m * slices(m) + conv(m, o)

    expected = (conv(3, 8) + conv(8, 8)) if has_enc else 0
    corr_in = 16 if has_enc else 0
    if scales == 6:
        expected += block(b32_in if b32_in else (28 if has_enc else 7), base_ch, 5)
    if scales >= 5:
        expected += block((12 + corr_in + 9) if (has_enc and scales == 6) else (12 + corr_in if scales > 5 else 7 + corr_in), base_ch, 5)
    if scales >= 4:
        expected += block(12 if scales > 4 else 7, base_ch, 5)
    expected += block(12 if scales > 3 else 7, base_ch, 5) + block(12, b2_mid, 5) + block(12, base_ch, 5)
    if arch == "synth":
        expected += block(13, base_ch, 4)
    if vec4s.shape[0] != expected:
        raise ValueError(f"FSNW count mismatch: got {vec4s.shape[0]}, expected {expected}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        version = 6 if (arch == "synth" and b32_in == 46) else (5 if arch == "synth" else (4 if arch == "corr" else 3))
        f.write(struct.pack("<4sIIII", b"FSNW", version, base_ch, b2_mid, scales))
        f.write(vec4s.tobytes())

    kb = out.stat().st_size / 1024.0
    print(f"Exported {out} (FSNW v{version} | arch={arch} | scales={scales} | {vec4s.shape[0]} vec4s | {kb:.1f} KB)")


def export_fastnet_v12(ckpt: dict, out: Path, fp16: bool = True):
    """Proposed FSNW v12. Layer IDs 0..22 match v10; 23,24 are router FCs for K=4.
    Stem always 6x6 stride 4 pad 1; four PW layers (6,10,14,18) use K contiguous
    expert slabs including per-expert bias. K=1 has no router. Offsets in vec4s.
    """
    import tempfile
    sd = ckpt["state"]
    k = int(ckpt["experts"])
    stem = int(ckpt["stem_kernel"])
    if k not in (1,4) or stem not in (4,6) or ckpt.get("v5_revision") != 1:
        raise ValueError("Unsupported fastnet_v5 revision, expert count or stem")
    layers = list(FASTNET_V10_LAYERS)
    if k > 1:
        layers += [("router.net.0","fc",120,32),("router.net.2","fc",32,k)]
    expected = {name+"."+suffix for name,*_ in layers for suffix in ("weight","bias")}
    if set(sd) != expected:
        raise ValueError(f"Incorrect state keys: {sorted(set(sd)^expected)}")
    dtype = np.float16 if fp16 else np.float32
    chunks, offsets = [], [0]
    for index,(name,kind,cin,cout) in enumerate(layers):
        w = _to_np(sd[name+".weight"]).astype(np.float32)
        b = _to_np(sd[name+".bias"]).astype(np.float32)
        def check(wshape, bshape=(cout,)):
            if w.shape != wshape or b.shape != bshape:
                raise ValueError(f"{name}: got {w.shape}, {b.shape}; expected {wshape}, {bshape}")
        if index == 0:
            check((24,3,stem,stem))
            if stem == 4:
                w = np.pad(w, ((0,0),(0,0),(1,1),(1,1)))
            # 6 bias vectors then [output_channel][ky][kx][RGB0].
            v = np.pad(w.transpose(0,2,3,1), ((0,0),(0,0),(0,0),(0,1)))
            chunk = np.concatenate([b.reshape(-1,4),v.reshape(-1,4)]).astype(dtype)
        elif index in (6,10,14,18) and k > 1:
            check((k,cout,cin,1,1),(k,cout))
            chunk = pack_condconv1x1(w,b,dtype=dtype)
        elif kind == "fc":
            check((cout,cin))
            chunk = pack_pw1x1(w,b,dtype=dtype)
        elif kind == "pw1x1":
            check((cout,cin,1,1))
            chunk = pack_pw1x1(w,b,dtype=dtype)
        elif kind == "dw3x3":
            check((cout,1,3,3))
            chunk = pack_dw3x3(w,b,dtype=dtype)
        elif kind == "conv3x3":
            check((cout,cin,3,3))
            chunk = pack_conv3x3(w,b,dtype=dtype)
        else:
            raise ValueError(kind)
        if not np.isfinite(chunk).all():
            raise ValueError(f"Nonfinite packed value at {name}")
        chunks.append(chunk)
        offsets.append(offsets[-1]+len(chunk))
    data = np.concatenate(chunks).astype("<f2" if fp16 else "<f4",copy=False).tobytes()
    crc = zlib.crc32(data) & 0xFFFFFFFF
    header = struct.pack("<4s7I", b"FSNW",12,12,k,int(fp16),offsets[-1],crc,len(layers))
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,delete=False) as tmp:
        tmp.write(header + struct.pack(f"<{len(offsets)}I",*offsets) + data)
    temp = Path(tmp.name)
    try:
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Exported {out} | FSNW v12 FP{16 if fp16 else 32} K={k} layers={len(layers)} CRC={crc:08x}. Requires a v12 runtime!")
    return dict(version=12,experts=k,offsets=offsets,crc32=crc)



MOTION_INSPECTOR_LAYERS: list[tuple[str, str, int, int]] = [
    ("inspector.enc.0",  "pw1x1", 24, 16),  # Layer 23
    ("inspector.enc.2",  "dw3x3", 16, 16),  # Layer 24 (pad=1, dil=1, linear)
    ("inspector.enc.3",  "dw3x3", 16, 16),  # Layer 25 (pad=2, dil=2, linear)
    ("inspector.enc.4",  "pw1x1", 16, 16),  # Layer 26 (LeakyReLU 0.1)
    ("inspector.head.0", "pw1x1", 32, 16),  # Layer 27 (LeakyReLU 0.1)
    ("inspector.head.2", "pw1x1", 16,  1),  # Layer 28 (raw logit)
]
assert len(MOTION_INSPECTOR_LAYERS) == 6


def export_motion_verify_v13(
    ckpt: dict,
    out: Path,
    fp16: bool = True,
    backbone_only: bool = False,
) -> dict[str, Any]:
    """Export MotionVerify V1.3 / V1.3.2 (MotionNet: FlowFastNetV5 K=1 + MotionInspector).

    When backbone_only=False (default):
      Writes FSNW v13 (29 layers = 23 backbone layers with 6x6 stem + 6 MotionInspector layers).
    When backbone_only=True:
      Writes FSNW v12 (23 backbone layers with 6x6 stem, K=1).
    """
    import tempfile

    sd = ckpt["state"]
    stem = int(ckpt.get("stem_kernel", sd["backbone.enc.s4.weight"].shape[-1]))
    if stem not in (4, 6):
        raise ValueError(f"Unsupported motion_verify stem_kernel={stem}; expected 4 or 6")

    bb_layers = [("backbone." + name, kind, cin, cout) for (name, kind, cin, cout) in FASTNET_V10_LAYERS]
    layers = bb_layers if backbone_only else (bb_layers + MOTION_INSPECTOR_LAYERS)
    version = 12 if backbone_only else 13
    dtype = np.float16 if fp16 else np.float32

    chunks: list[np.ndarray] = []
    offsets: list[int] = [0]
    for index, (name, kind, cin, cout) in enumerate(layers):
        if name + ".weight" not in sd or name + ".bias" not in sd:
            raise KeyError(f"Missing expected MotionVerify tensor: {name}.weight / .bias")
        w = _to_np(sd[name + ".weight"]).astype(np.float32)
        b = _to_np(sd[name + ".bias"]).astype(np.float32)

        def check(wshape, bshape=(cout,)):
            if w.shape != wshape or b.shape != bshape:
                raise ValueError(f"{name}: got {w.shape}, {b.shape}; expected {wshape}, {bshape}")

        if index == 0:
            check((24, 3, stem, stem))
            if stem == 4:
                w = np.pad(w, ((0, 0), (0, 0), (1, 1), (1, 1)))
            v = np.pad(w.transpose(0, 2, 3, 1), ((0, 0), (0, 0), (0, 0), (0, 1)))
            chunk = np.concatenate([b.reshape(-1, 4), v.reshape(-1, 4)]).astype(dtype)
        elif kind == "pw1x1":
            check((cout, cin, 1, 1))
            chunk = pack_pw1x1(w, b, dtype=dtype)
        elif kind == "dw3x3":
            check((cout, 1, 3, 3))
            chunk = pack_dw3x3(w, b, dtype=dtype)
        elif kind == "conv3x3":
            check((cout, cin, 3, 3))
            chunk = pack_conv3x3(w, b, dtype=dtype)
        else:
            raise ValueError(f"Unknown layer kind: {kind}")

        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite packed value at {name}")
        chunks.append(chunk)
        offsets.append(offsets[-1] + len(chunk))

    data = np.concatenate(chunks).astype("<f2" if fp16 else "<f4", copy=False).tobytes()
    crc = zlib.crc32(data) & 0xFFFFFFFF
    header = struct.pack("<4s7I", b"FSNW", version, version, 1, int(fp16), offsets[-1], crc, len(layers))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        tmp.write(header + struct.pack(f"<{len(offsets)}I", *offsets) + data)
    temp = Path(tmp.name)
    try:
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)

    kb = out.stat().st_size / 1024.0
    label = "FlowFastNet v5 (backbone-only)" if backbone_only else "MotionVerify V1.3.2"
    print(
        f"Exported {out} (FSNW v{version} | {label} | {'FP16' if fp16 else 'FP32'} | "
        f"layers={len(layers)} | {offsets[-1]} vec4s | {kb:.1f} KB | crc32=0x{crc:08X})"
    )
    return {
        "version": version,
        "experts": 1,
        "fp16": fp16,
        "total_vec4s": offsets[-1],
        "crc32": crc,
        "offsets": offsets,
        "file_bytes": out.stat().st_size,
    }


def export_checkpoint(ckpt: dict, out: Path, fp16: bool = True, backbone_only: bool = False) -> None:
    sd = ckpt["state"]
    is_motion_verify = (
        ckpt.get("arch") == "motion_verify_v13"
        or ("backbone.enc.s4.weight" in sd and "inspector.enc.0.weight" in sd)
    )
    if is_motion_verify:
        export_motion_verify_v13(ckpt, out, fp16=fp16, backbone_only=backbone_only)
        return

    if ckpt.get("arch") == "fastnet_v5":
        export_fastnet_v12(ckpt,out,fp16)
        return
    if "enc.s4.weight" in sd and ("router.net.0.weight" in sd or sd["enc.s4.weight"].shape[-1] == 6):
        raise ValueError("Missing fastnet_v5 metadata. Use the original training checkpoint.")
    is_fastnet_v11 = (
        ckpt.get("arch") == "fastnet_temp"
        or ("enc.s32.weight" in sd and "d32.in_proj.weight" in sd and int(sd["d32.in_proj.weight"].shape[1]) == 122)
    )
    if is_fastnet_v11:
        export_fastnet_v11(sd, out=out, fp16=fp16)
        return
    is_fastnet_v10 = "enc.s32.weight" in sd and "d32.pw.weight" in sd
    if is_fastnet_v10:
        export_fastnet_v10(sd, out=out, fp16=fp16)
        return
    is_fastnet = ckpt.get("arch") == "fastnet" or (
        "enc.s4.weight" in sd and "d16.pw.weight" in sd
    )
    if is_fastnet:
        export_fastnet_v9(sd, out=out, fp16=fp16)
        return
    is_ifrnet_lite = ckpt.get("arch") == "ifrnet_lite" or (
        "d32.in_proj.weight" in sd and "synth.in_proj.weight" in sd
    )
    is_ifrnet = ckpt.get("arch") == "ifrnet" or any(k.startswith("d32.in_proj.") for k in sd.keys())
    if is_ifrnet_lite:
        experts = int(ckpt.get("experts", sd["router.net.2.bias"].numel()))
        export_ifrnet_lite_v8(sd, experts=experts, out=out, fp16=fp16)
    elif is_ifrnet:
        experts = int(ckpt.get("experts", sd["router.net.2.bias"].numel()))
        export_ifrnet_v7(sd, experts=experts, out=out, fp16=fp16)
    else:
        export_legacy(ckpt, out)


def main() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to load .pt checkpoints.")
    ap = argparse.ArgumentParser(description="Export OSFG / FlowScale weights to FSNW binary format.")
    ap.add_argument("--ckpt", type=Path, default=Path("runs/ifrnet_v1/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("neural_hlsl_weights.bin"))
    ap.add_argument("--fp32", action="store_true", help="Export in FP32 instead of FP16 (debug only).")
    ap.add_argument("--backbone-only", action="store_true", help="For motion_verify_v13 checkpoints, export only the 23-layer backbone as FSNW v12.")
    args = ap.parse_args()

    if args.ckpt.resolve() == args.out.resolve() or args.out.suffix.lower() in (".pt",".pth"):
        ap.error("Choose a separate .bin file as output")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    export_checkpoint(ckpt, args.out, fp16=(not args.fp32), backbone_only=args.backbone_only)


if __name__ == "__main__":
    main()
