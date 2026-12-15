#!/usr/bin/env python3
"""Export trained FlowMaskLite (best.pt) weights into a float4-packed binary blob
for FlowScale's min16float/float4 HLSL compute shader pipeline (neural_flow.hlsl).

Supports any scales (3 or 4), base_ch, and b2_mid (auto-detected from checkpoint).

Usage:
    python export_hlsl_weights.py --ckpt runs\\flowmask\\best.pt --out neural_hlsl_weights.bin
"""

import argparse
import struct
from pathlib import Path
import numpy as np
import torch


def pad_to_4(arr: np.ndarray, axis: int) -> np.ndarray:
    n = arr.shape[axis]
    rem = n % 4
    if rem == 0:
        return arr
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (0, 4 - rem)
    return np.pad(arr, pad_w, mode="constant", constant_values=0.0)


def pack_conv3x3(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # w: [cout, cin, 3, 3], b: [cout] -> bias(outSlices*4) + w(cout * inSlices * 9 * 4)
    cout, cin, _, _ = w.shape
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32), 1)  # [cout, inSlices*4, 3, 3]
    in_slices = w_pad.shape[1] // 4
    # [cout, inSlices, 4, 9] -> [cout, inSlices, 9, 4]
    w_v4 = w_pad.reshape(cout, in_slices, 4, 9).transpose(0, 1, 3, 2).reshape(-1, 4)
    return np.concatenate([b_pad, w_v4], axis=0)


def pack_dw3x3(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # w: [cmid, 1, 3, 3], b: [cmid] -> bias(midSlices*4) + w(midSlices * 9 * 4)
    cmid = w.shape[0]
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32).reshape(cmid, 9), 0)  # [midSlices*4, 9]
    mid_slices = w_pad.shape[0] // 4
    # [midSlices, 4, 9] -> [midSlices, 9, 4]
    w_v4 = w_pad.reshape(mid_slices, 4, 9).transpose(0, 2, 1).reshape(-1, 4)
    return np.concatenate([b_pad, w_v4], axis=0)


def pack_pw1x1(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # w: [cout, cin, 1, 1], b: [cout] -> bias(outSlices*4) + w(cout * inSlices * 4)
    cout, cin, _, _ = w.shape
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32).reshape(cout, cin), 1)  # [cout, inSlices*4]
    w_v4 = w_pad.reshape(-1, 4)
    return np.concatenate([b_pad, w_v4], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/flowmask/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("neural_hlsl_weights.bin"))
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = ckpt["state"]
    has_b16 = any(k.startswith("b16.") for k in sd.keys())
    has_b8 = any(k.startswith("b8.") for k in sd.keys())
    scales = 5 if has_b16 else (4 if has_b8 else 3)
    base_ch = int(ckpt.get("base_ch", sd["refine.net.0.bias"].numel()))
    b2_mid = int(ckpt.get("b2_mid", sd["b2.net.0.bias"].numel()))
    if has_b16:
        prefixes = ("b16", "b8", "b4", "b2", "refine")
    elif has_b8:
        prefixes = ("b8", "b4", "b2", "refine")
    else:
        prefixes = ("b4", "b2", "refine")

    chunks = []
    for prefix in prefixes:
        def get(idx: int) -> tuple[np.ndarray, np.ndarray]:
            w = sd[f"{prefix}.net.{idx}.weight"].detach().cpu().float().numpy()
            b = sd[f"{prefix}.net.{idx}.bias"].detach().cpu().float().numpy()
            return w, b

        chunks.append(pack_conv3x3(*get(0)))
        chunks.append(pack_dw3x3(*get(2)))
        chunks.append(pack_pw1x1(*get(3)))
        chunks.append(pack_conv3x3(*get(5)))

    vec4s = np.concatenate(chunks, axis=0).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"FSNW")
        f.write(struct.pack("<IIIII", 3, scales, base_ch, b2_mid, int(vec4s.shape[0])))
        f.write(vec4s.tobytes())

    print(
        f"Exported FSNW v3 (scales={scales}, base_ch={base_ch}, b2_mid={b2_mid}, "
        f"{vec4s.shape[0]} float4s, {args.out.stat().st_size / 1024:.1f} KB) -> {args.out}"
    )


if __name__ == "__main__":
    main()