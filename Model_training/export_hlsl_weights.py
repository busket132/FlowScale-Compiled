#!/usr/bin/env python3
"""Export trained FlowScale PyTorch checkpoint (best.pt) into a packed binary weight file
for FlowScale's min16float/float4 HLSL compute shader pipeline (neural_flow.hlsl).

Supports FSNW v3/v4/v5/v6. v6 always uses 46 b32 channels in this runtime.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch


def pad_to_4(arr: np.ndarray, axis: int) -> np.ndarray:
    rem = arr.shape[axis] % 4
    if rem == 0:
        return arr
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (0, 4 - rem)
    return np.pad(arr, pad_w, mode="constant")


def pack_conv3x3(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    cout, cin, _, _ = w.shape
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
    return np.concatenate([b_pad, w_vec], axis=0)


def pack_dw3x3(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    cmid = w.shape[0]
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32).reshape(cmid, 9), 0)
    mid_slices = w_pad.shape[0] // 4
    w_vec = np.zeros((mid_slices * 9, 4), dtype=np.float32)
    for islice in range(mid_slices):
        for k in range(9):
            w_vec[islice * 9 + k] = w_pad[islice * 4:(islice + 1) * 4, k]
    return np.concatenate([b_pad, w_vec], axis=0)


def pack_pw1x1(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    cout, cin, _, _ = w.shape
    b_pad = pad_to_4(b.astype(np.float32), 0).reshape(-1, 4)
    w_pad = pad_to_4(w.astype(np.float32).reshape(cout, cin), 1)
    in_slices = w_pad.shape[1] // 4
    w_vec = np.zeros((cout * in_slices, 4), dtype=np.float32)
    for oc in range(cout):
        for islice in range(in_slices):
            w_vec[oc * in_slices + islice] = w_pad[oc, islice * 4:(islice + 1) * 4]
    return np.concatenate([b_pad, w_vec], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/flowmask/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("neural_hlsl_weights.bin"))
    args = ap.parse_args()

    export_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=True), args.out)


def export_checkpoint(ckpt: dict, out: Path) -> None:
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
        chunks.append(pack_conv3x3(sd["enc.net.0.weight"].numpy(), sd["enc.net.0.bias"].numpy()))
        chunks.append(pack_conv3x3(sd["enc.net.2.weight"].numpy(), sd["enc.net.2.bias"].numpy()))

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
        chunks.append(pack_conv3x3(sd[f"{p}.net.0.weight"].numpy(), sd[f"{p}.net.0.bias"].numpy()))
        chunks.append(pack_dw3x3(sd[f"{p}.net.2.weight"].numpy(), sd[f"{p}.net.2.bias"].numpy()))
        chunks.append(pack_pw1x1(sd[f"{p}.net.3.weight"].numpy(), sd[f"{p}.net.3.bias"].numpy()))
        chunks.append(pack_conv3x3(sd[f"{p}.net.5.weight"].numpy(), sd[f"{p}.net.5.bias"].numpy()))

    vec4s = np.concatenate(chunks, axis=0).astype(np.float32)
    b32_in = int(sd["b32.net.0.weight"].shape[1]) if "b32.net.0.weight" in sd else 0
    if arch == "synth" and scales == 6 and b32_in not in (28,46):
        raise ValueError(f"Unsupported b32 width {b32_in}. Runtime needs 28 (v5) or 46 (v6).")
    if not np.isfinite(vec4s).all():
        raise ValueError("Non-finite weights")
    if not (1 <= base_ch <= 32 and 1 <= b2_mid <= 32 and 3 <= scales <= 6):
        raise ValueError("Invalid FSNW header")
    def slices(c): return (c+3)//4
    def conv(i,o): return slices(o)+9*o*slices(i)
    def block(i,m,o):
        return conv(i,m)+11*slices(m)+m*slices(m)+conv(m,o)
    expected = (conv(3,8)+conv(8,8)) if has_enc else 0
    expected += block(b32_in or (28 if has_enc else 10),base_ch,5)
    expected += (scales-3)*block(27 if has_enc else 18,base_ch,5)
    expected += block(18,b2_mid,5)+block(12,base_ch,4)
    if has_synth: expected += block(24,base_ch,4)
    if len(vec4s)!=expected:
        raise ValueError(f"FSNW shape mismatch {len(vec4s)} != {expected}")
    is_v6 = arch == "synth" and scales == 6 and b32_in == 46
    version = 6 if is_v6 else (5 if arch == "synth" else (4 if arch == "corr" else 3))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"FSNW")
        f.write(struct.pack("<IIIII", version, scales, base_ch, b2_mid, int(vec4s.shape[0])))
        f.write(vec4s.astype("<f4", copy=False).tobytes())
    tmp.replace(out)

    print(
        f"Exported FSNW v{version} (arch={arch}, scales={scales}, base_ch={base_ch}, b2_mid={b2_mid}, "
        f"{vec4s.shape[0]} vec4s) -> {out} ({out.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
