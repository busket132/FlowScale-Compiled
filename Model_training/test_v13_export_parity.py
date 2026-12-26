#!/usr/bin/env python3
"""Numerical parity & binary export verification for FSNW v12/v13 (MotionVerify V1.3.2).

Verifies:
1. export_hlsl_weights.py exports arch='motion_verify_v13' into FSNW v13 (29 layers, CRC32)
   and --backbone-only into FSNW v12 (23 layers, CRC32).
2. Unpacked layer 0 (Conv6x6 stride=4 pad=1) matches PyTorch nn.Conv2d(3, 24, 6, stride=4, padding=1).
3. Unpacked layers 23..28 (MotionInspector) executed with the exact HLSL shader indexing
   from motion_verify.hlsl match PyTorch MotionInspector.forward to FP16 tolerance.
4. Shader entry point names match across compile_d3d12_shaders.ps1, HLSL files, and IfrNetD3D12.cpp.
"""
from __future__ import annotations

import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Model_training"))
import export_hlsl_weights as exp  # noqa: E402


def leaky_relu01(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, x, x * 0.1)


def read_fsnw(path: Path):
    raw = path.read_bytes()
    magic, ver, arch, experts, flags, total_vec4s, crc_exp, num_layers = struct.unpack_from("<4s7I", raw, 0)
    assert magic == b"FSNW"
    offsets = struct.unpack_from(f"<{num_layers + 1}I", raw, 32)
    payload_off = 32 + (num_layers + 1) * 4
    payload = raw[payload_off:]
    assert len(payload) == total_vec4s * 8, f"size mismatch: {len(payload)} vs {total_vec4s * 8}"
    crc_act = zlib.crc32(payload) & 0xFFFFFFFF
    assert crc_act == crc_exp, f"CRC mismatch: {crc_act:#x} vs {crc_exp:#x}"
    weights = np.frombuffer(payload, dtype="<f2").reshape(total_vec4s, 4).astype(np.float32)
    return {
        "version": ver,
        "arch": arch,
        "experts": experts,
        "flags": flags,
        "num_layers": num_layers,
        "offsets": offsets,
        "weights": weights,
    }


def simulate_hlsl_conv6x6s4(img_chw: np.ndarray, weights: np.ndarray, base: int) -> np.ndarray:
    """Exact simulation of CS_FastEnc_Conv6x6S4 in ifrnet_enc.hlsl."""
    _, H, W = img_chw.shape
    oh, ow = H // 4, W // 4
    out = np.zeros((24, oh, ow), dtype=np.float32)
    w_start = base + 6
    for y in range(oh):
        for x in range(ow):
            acc = np.zeros((6, 4), dtype=np.float32)
            for os_i in range(6):
                acc[os_i] = weights[base + os_i]
            sy0, sx0 = y * 4 - 1, x * 4 - 1
            for ky in range(6):
                sy = sy0 + ky
                if sy < 0 or sy >= H:
                    continue
                for kx in range(6):
                    sx = sx0 + kx
                    if sx < 0 or sx >= W:
                        continue
                    k = ky * 6 + kx
                    xv = np.array([img_chw[0, sy, sx], img_chw[1, sy, sx], img_chw[2, sy, sx], 0.0], dtype=np.float32)
                    for os_i in range(6):
                        oc_b = os_i * 4
                        for lane in range(4):
                            acc[os_i, lane] += float(np.dot(xv, weights[w_start + (oc_b + lane) * 36 + k]))
            out[:, y, x] = leaky_relu01(acc.reshape(24))
    return out


def simulate_hlsl_pw1x1(x_chw: np.ndarray, weights: np.ndarray, base: int, out_ch: int, act: bool) -> np.ndarray:
    c_in, H, W = x_chw.shape
    in_sl = (c_in + 3) // 4
    out_sl = (out_ch + 3) // 4
    x_pad = np.zeros((in_sl * 4, H, W), dtype=np.float32)
    x_pad[:c_in] = x_chw
    x_sl = x_pad.reshape(in_sl, 4, H, W)
    w_start = base + out_sl
    out = np.zeros((out_sl * 4, H, W), dtype=np.float32)
    for oc in range(out_ch):
        b = weights[base + oc // 4, oc % 4]
        acc = np.full((H, W), b, dtype=np.float32)
        row = w_start + oc * in_sl
        for isl in range(in_sl):
            wv = weights[row + isl]  # (4,)
            acc += np.tensordot(wv, x_sl[isl], axes=([0], [0]))
        out[oc] = leaky_relu01(acc) if act else acc
    return out[:out_ch]


def simulate_hlsl_dw3x3(x_chw: np.ndarray, weights: np.ndarray, base: int, dil: int) -> np.ndarray:
    C, H, W = x_chw.shape
    sl_n = C // 4
    w_start = base + sl_n
    out = np.zeros_like(x_chw)
    for sl in range(sl_n):
        b = weights[base + sl]  # (4,)
        acc = np.broadcast_to(b[:, None, None], (4, H, W)).copy()
        w_base = w_start + sl * 9
        for ky in (-1, 0, 1):
            for kx in (-1, 0, 1):
                k = (ky + 1) * 3 + (kx + 1)
                wv = weights[w_base + k][:, None, None]
                dy, dx = ky * dil, kx * dil
                shifted = np.zeros((4, H, W), dtype=np.float32)
                ys_src = slice(max(0, dy), min(H, H + dy))
                xs_src = slice(max(0, dx), min(W, W + dx))
                ys_dst = slice(max(0, -dy), min(H, H - dy))
                xs_dst = slice(max(0, -dx), min(W, W - dx))
                shifted[:, ys_dst, xs_dst] = x_chw[sl * 4:(sl + 1) * 4, ys_src, xs_src]
                acc += shifted * wv
        out[sl * 4:(sl + 1) * 4] = acc
    return out


def main() -> None:
    torch.manual_seed(42)

    # 1. Build synthetic MotionNet(6) state_dict with exact shapes
    sd = {}
    # Backbone (23 layers)
    sd["backbone.enc.s4.weight"] = torch.randn(24, 3, 6, 6) * 0.2
    sd["backbone.enc.s4.bias"] = torch.randn(24) * 0.1
    for name, kind, cin, cout in exp.FASTNET_V10_LAYERS[1:]:
        if kind == "conv3x3":
            sd[f"backbone.{name}.weight"] = torch.randn(cout, cin, 3, 3) * 0.1
        elif kind == "dw3x3":
            sd[f"backbone.{name}.weight"] = torch.randn(cout, 1, 3, 3) * 0.1
        elif kind == "pw1x1":
            sd[f"backbone.{name}.weight"] = torch.randn(cout, cin, 1, 1) * 0.1
        sd[f"backbone.{name}.bias"] = torch.randn(cout) * 0.05

    # MotionInspector (6 layers)
    enc = torch.nn.Sequential(
        torch.nn.Conv2d(24, 16, 1),
        torch.nn.LeakyReLU(0.1),
        torch.nn.Conv2d(16, 16, 3, padding=1, groups=16),
        torch.nn.Conv2d(16, 16, 3, padding=2, dilation=2, groups=16),
        torch.nn.Conv2d(16, 16, 1),
        torch.nn.LeakyReLU(0.1),
    )
    head = torch.nn.Sequential(
        torch.nn.Conv2d(32, 16, 1),
        torch.nn.LeakyReLU(0.1),
        torch.nn.Conv2d(16, 1, 1),
    )
    for k, v in enc.state_dict().items():
        sd[f"inspector.enc.{k}"] = v
    for k, v in head.state_dict().items():
        sd[f"inspector.head.{k}"] = v

    ckpt = {"arch": "motion_verify_v13", "stem_kernel": 6, "state": sd}

    with tempfile.TemporaryDirectory() as td:
        p13 = Path(td) / "v13.bin"
        p12 = Path(td) / "v12.bin"
        exp.export_checkpoint(ckpt, p13, fp16=True, backbone_only=False)
        exp.export_checkpoint(ckpt, p12, fp16=True, backbone_only=True)

        f13 = read_fsnw(p13)
        f12 = read_fsnw(p12)
        assert f13["version"] == 13 and f13["num_layers"] == 29
        assert f12["version"] == 12 and f12["num_layers"] == 23
        print("[PASS] 1. FSNW v13 (29 layers) & v12 (23 layers) binary headers, offsets & CRC32")

        # 2. Conv6x6S4 numerical parity
        img = torch.rand(1, 3, 16, 20)
        ref_s4 = F.leaky_relu(
            F.conv2d(img, sd["backbone.enc.s4.weight"], sd["backbone.enc.s4.bias"], stride=4, padding=1),
            0.1,
        )[0].numpy()
        hlsl_s4 = simulate_hlsl_conv6x6s4(img[0].numpy(), f13["weights"], f13["offsets"][0])
        err_s4 = float(np.max(np.abs(ref_s4 - hlsl_s4)))
        assert err_s4 < 5e-3, f"Conv6x6S4 mismatch: max_err={err_s4}"
        print(f"[PASS] 2. CS_FastEnc_Conv6x6S4 parity vs PyTorch Conv2d(6x6, s4, p1): max_abs_err={err_s4:.6f}")

        # 3. MotionInspector numerical parity (Enc + Dw1 + Dw2 + Pw + Head)
        feat0 = torch.randn(1, 24, 8, 10)
        feat1 = torch.randn(1, 24, 8, 10)
        with torch.no_grad():
            e0_ref = enc(feat0)
            e1_ref = enc(feat1)
            mean_ref = 0.5 * (e0_ref + e1_ref)
            s0_ref = head(torch.cat([e0_ref, e0_ref - mean_ref], dim=1))[0, 0].numpy()
            s1_ref = head(torch.cat([e1_ref, e1_ref - mean_ref], dim=1))[0, 0].numpy()

        def run_hlsl_enc(feat_chw):
            t0 = simulate_hlsl_pw1x1(feat_chw, f13["weights"], f13["offsets"][23], 16, act=True)
            t1 = simulate_hlsl_dw3x3(t0, f13["weights"], f13["offsets"][24], dil=1)
            t2 = simulate_hlsl_dw3x3(t1, f13["weights"], f13["offsets"][25], dil=2)
            return simulate_hlsl_pw1x1(t2, f13["weights"], f13["offsets"][26], 16, act=True)

        def run_hlsl_head(emb, mean_emb):
            rel = np.concatenate([emb, emb - mean_emb], axis=0)
            h0 = simulate_hlsl_pw1x1(rel, f13["weights"], f13["offsets"][27], 16, act=True)
            return simulate_hlsl_pw1x1(h0, f13["weights"], f13["offsets"][28], 1, act=False)[0]

        e0_hlsl = run_hlsl_enc(feat0[0].numpy())
        e1_hlsl = run_hlsl_enc(feat1[0].numpy())
        mean_hlsl = 0.5 * (e0_hlsl + e1_hlsl)
        s0_hlsl = run_hlsl_head(e0_hlsl, mean_hlsl)
        s1_hlsl = run_hlsl_head(e1_hlsl, mean_hlsl)

        err_emb = float(max(np.max(np.abs(e0_ref[0].numpy() - e0_hlsl)), np.max(np.abs(e1_ref[0].numpy() - e1_hlsl))))
        err_sc = float(max(np.max(np.abs(s0_ref - s0_hlsl)), np.max(np.abs(s1_ref - s1_hlsl))))
        assert err_emb < 5e-3, f"Inspector emb mismatch: {err_emb}"
        assert err_sc < 5e-3, f"Inspector score mismatch: {err_sc}"
        print(f"[PASS] 3. MotionInspector HLSL parity vs PyTorch: emb_err={err_emb:.6f}, score_err={err_sc:.6f}")

    # 4. Cross-check shader entry point names across PS1, HLSL, and C++
    ps1 = (REPO / "scripts/compile_d3d12_shaders.ps1").read_text(encoding="utf-8")
    enc_hlsl = (REPO / "src/framegen/shaders_d3d12/ifrnet_enc.hlsl").read_text(encoding="utf-8")
    mv_hlsl = (REPO / "src/framegen/shaders_d3d12/motion_verify.hlsl").read_text(encoding="utf-8")
    cpp = (REPO / "src/framegen/IfrNetD3D12.cpp").read_text(encoding="utf-8")
    for entry in [
        "CS_FastEnc_Conv6x6S4",
        "CS_MotionVerify_Enc",
        "CS_MotionVerify_Dw1",
        "CS_MotionVerify_Dw2Pw",
        "CS_MotionVerify_Select",
        "CS_MotionVerify_Warp",
    ]:
        assert entry in ps1, f"{entry} missing from compile_d3d12_shaders.ps1"
        assert f"{entry}.cso" in cpp, f"{entry}.cso missing from IfrNetD3D12.cpp"
        assert (f"void {entry}(" in enc_hlsl) or (f"void {entry}(" in mv_hlsl), f"{entry} missing from HLSL"
    print("[PASS] 4. All 6 new shader entry points consistent across HLSL, PS1, and IfrNetD3D12.cpp")
    print("ALL V13 EXPORT & NUMERICAL PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
