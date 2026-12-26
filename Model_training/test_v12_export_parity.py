#!/usr/bin/env python3
"""Behavior, numerical parity, negative-control, and static wiring tests for FlowScale FSNW v12 + XeOpt."""

from __future__ import annotations

import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "Model_training"))
import export_hlsl_weights as exp  # noqa: E402


def _make_v5_state(stem_kernel: int = 6, seed: int = 42) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for idx, (name, kind, cin, cout) in enumerate(exp.FASTNET_V10_LAYERS):
        if idx == 0:
            w = torch.randn((24, 3, stem_kernel, stem_kernel), generator=g) * 0.2
            b = torch.randn((24,), generator=g) * 0.05
        elif kind == "conv3x3":
            w = torch.randn((cout, cin, 3, 3), generator=g) * 0.1
            b = torch.randn((cout,), generator=g) * 0.02
        elif kind == "dw3x3":
            w = torch.randn((cout, 1, 3, 3), generator=g) * 0.1
            b = torch.randn((cout,), generator=g) * 0.02
        elif kind == "pw1x1":
            w = torch.randn((cout, cin, 1, 1), generator=g) * 0.1
            b = torch.randn((cout,), generator=g) * 0.02
        else:
            raise ValueError(kind)
        sd[f"{name}.weight"] = w
        sd[f"{name}.bias"] = b
    return sd


def _read_fsnw(path: Path):
    raw = path.read_bytes()
    magic, ver, arch, experts, flags, total_vec4s, crc_exp, num_layers = struct.unpack_from("<4s7I", raw, 0)
    assert magic == b"FSNW", f"Bad magic: {magic!r}"
    offsets = struct.unpack_from(f"<{num_layers + 1}I", raw, 32)
    payload_off = 32 + (num_layers + 1) * 4
    payload = raw[payload_off:]
    assert len(payload) == total_vec4s * 8, f"Payload mismatch: {len(payload)} vs {total_vec4s * 8}"
    crc_act = zlib.crc32(payload) & 0xFFFFFFFF
    assert crc_act == crc_exp, f"CRC mismatch: {crc_act:#x} vs {crc_exp:#x}"
    vec4s = np.frombuffer(payload, dtype="<f2").reshape(-1, 4)
    return dict(
        version=ver,
        arch=arch,
        experts=experts,
        flags=flags,
        total_vec4s=total_vec4s,
        crc=crc_act,
        num_layers=num_layers,
        offsets=offsets,
        vec4s=vec4s,
    )


def _simulate_slm_conv6x6s4(
    rgb_hwc: np.ndarray,
    weights_vec4: np.ndarray,
    layer0_offset: int,
    clamp_pad_bug: bool = False,
    fp32_accum: bool = False,
) -> np.ndarray:
    """Bit-accurate Python simulation of CS_FastEnc_Conv6x6S4 in fastnet_v12_stem.hlsl."""
    dt = np.float32 if fp32_accum else np.float16
    src_h, src_w, _ = rgb_hwc.shape
    dst_h, dst_w = src_h // 4, src_w // 4
    out = np.zeros((dst_h, dst_w, 24), dtype=dt)

    base = layer0_offset
    w_start = base + 6
    bias = weights_vec4[base : base + 6].astype(dt)  # (6, 4)
    # w_packed: (24, 36, 4)
    w_packed = weights_vec4[w_start : w_start + 24 * 36].reshape(24, 36, 4).astype(dt)

    gx_count = (dst_w + 7) // 8
    gy_count = (dst_h + 7) // 8

    for gy in range(gy_count):
        for gx in range(gx_count):
            group_ox = gx * 32 - 1
            group_oy = gy * 32 - 1
            # Cooperative 34x34 SLM tile load
            gs = np.zeros((34, 34, 4), dtype=dt)
            for ty in range(34):
                sy = group_oy + ty
                for tx in range(34):
                    sx = group_ox + tx
                    if sx < 0 or sy < 0 or sx >= src_w or sy >= src_h:
                        if clamp_pad_bug:
                            csx = min(max(sx, 0), src_w - 1)
                            csy = min(max(sy, 0), src_h - 1)
                            gs[ty, tx, :3] = rgb_hwc[csy, csx].astype(dt)
                        else:
                            gs[ty, tx, :] = 0.0
                    else:
                        gs[ty, tx, :3] = rgb_hwc[sy, sx].astype(dt)

            for gty in range(8):
                tid_y = gy * 8 + gty
                if tid_y >= dst_h:
                    continue
                ty0 = gty * 4
                for gtx in range(8):
                    tid_x = gx * 8 + gtx
                    if tid_x >= dst_w:
                        continue
                    tx0 = gtx * 4
                    acc = bias.reshape(24).copy()
                    for ky in range(6):
                        for kx in range(6):
                            k = ky * 6 + kx
                            xv = gs[ty0 + ky, tx0 + kx]  # (4,) fp16
                            # HLSL dot(float16_t4, float16_t4) accumulated into fp16
                            dots = np.sum(w_packed[:, k, :] * xv[None, :], axis=1, dtype=dt)
                            acc = (acc + dots).astype(dt)
                    # LeakyRelu01
                    out[tid_y, tid_x] = np.where(acc >= 0, acc, (acc * dt(0.1)).astype(dt))
    return out


def test_exports_and_parity() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1. motion_verify_v13 -> FSNW v12
        bb_sd = _make_v5_state(stem_kernel=6, seed=123)
        mv13_sd = {f"backbone.{k}": v for k, v in bb_sd.items()}
        mv13_sd["inspector.enc.0.weight"] = torch.randn(16, 10, 3, 3)
        mv13_sd["inspector.enc.0.bias"] = torch.randn(16)
        mv13_ckpt = {"arch": "motion_verify_v13", "stem_kernel": 6, "state": mv13_sd}
        out_mv13 = td_path / "mv13_as_v12.bin"
        exp.export_checkpoint(mv13_ckpt, out_mv13, fp16=True)
        info_mv13 = _read_fsnw(out_mv13)
        assert info_mv13["version"] == 12
        assert info_mv13["arch"] == 12
        assert info_mv13["experts"] == 1
        assert info_mv13["flags"] == 1
        assert info_mv13["num_layers"] == 23
        assert info_mv13["offsets"][1] - info_mv13["offsets"][0] == 6 + 24 * 36
        print(f"[PASS] motion_verify_v13 -> FSNW v12 (layers=23, vec4s={info_mv13['total_vec4s']}, CRC={info_mv13['crc']:08x})")

        # 2. fastnet_v5 (stem=6) -> FSNW v12 matches mv13 byte-for-byte
        v5_ckpt = {"arch": "fastnet_v5", "v5_revision": 1, "experts": 1, "stem_kernel": 6, "state": bb_sd}
        out_v5 = td_path / "v5_as_v12.bin"
        exp.export_checkpoint(v5_ckpt, out_v5, fp16=True)
        assert out_v5.read_bytes() == out_mv13.read_bytes(), "mv13 backbone export must match fastnet_v5 byte-for-byte"
        print("[PASS] fastnet_v5 -> FSNW v12 matches motion_verify_v13 backbone byte-for-byte")

        # 3. Numerical parity: SLM-tiled CS_FastEnc_Conv6x6S4 vs PyTorch Conv2d(3,24,6,s=4,p=1)+LeakyReLU(0.1)
        w_t = bb_sd["enc.s4.weight"]
        b_t = bb_sd["enc.s4.bias"]
        rng = np.random.default_rng(7)
        for h, w in [(64, 64), (127, 193), (36, 40)]:
            rgb = rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
            # Bias border pixels high to stress zero-padding!
            rgb[0, :, :] = 1.0
            rgb[-1, :, :] = 1.0
            rgb[:, 0, :] = 1.0
            rgb[:, -1, :] = 1.0

            x_t = torch.from_numpy(rgb.transpose(2, 0, 1)[None])
            ref = F.leaky_relu(F.conv2d(x_t, w_t, b_t, stride=4, padding=1), negative_slope=0.1)
            ref_hwc = ref[0].permute(1, 2, 0).numpy()

            # 3a. Exact FP16 HLSL simulation vs PyTorch FP32 (tolerance accounts for 108 FP16 MACs)
            hlsl_hwc = _simulate_slm_conv6x6s4(rgb, info_mv13["vec4s"], info_mv13["offsets"][0], clamp_pad_bug=False, fp32_accum=False)
            assert hlsl_hwc.shape == ref_hwc.shape, f"Shape mismatch: {hlsl_hwc.shape} vs {ref_hwc.shape}"
            diff = np.abs(hlsl_hwc.astype(np.float32) - ref_hwc)
            max_err = float(diff.max())
            mean_err = float(diff.mean())
            assert max_err < 1.5e-2, f"FP16 parity failed on {h}x{w}: max_err={max_err}"
            assert mean_err < 2e-3, f"FP16 mean parity failed on {h}x{w}: mean_err={mean_err}"

            # 3b. Exact FP32-accumulated check using exact packed FP32 weights -> proves zero indexing/border error (< 1e-5)
            w_f32_packed = np.concatenate([
                b_t.numpy().reshape(-1, 4),
                np.pad(w_t.numpy().transpose(0, 2, 3, 1), ((0, 0), (0, 0), (0, 0), (0, 1))).reshape(-1, 4),
            ]).astype(np.float32)
            slm_f32 = _simulate_slm_conv6x6s4(rgb, w_f32_packed, 0, clamp_pad_bug=False, fp32_accum=True)
            f32_err = float(np.abs(slm_f32 - ref_hwc).max())
            assert f32_err < 1e-5, f"FP32 exactness failed on {h}x{w}: max_err={f32_err}"
            print(f"[PASS] CS_FastEnc_Conv6x6S4 parity {h}x{w} -> {hlsl_hwc.shape[0]}x{hlsl_hwc.shape[1]}: fp16_max={max_err:.6f}, fp16_mean={mean_err:.6f}, fp32_exact={f32_err:.2e}")

        # 4. Negative control: clamp-padding bug MUST fail parity
        rgb_nc = np.ones((36, 40, 3), dtype=np.float32)
        ref_nc = F.leaky_relu(
            F.conv2d(torch.from_numpy(rgb_nc.transpose(2, 0, 1)[None]), w_t, b_t, stride=4, padding=1),
            negative_slope=0.1,
        )[0].permute(1, 2, 0).numpy()
        bad_hwc = _simulate_slm_conv6x6s4(rgb_nc, info_mv13["vec4s"], info_mv13["offsets"][0], clamp_pad_bug=True)
        nc_err = float(np.abs(bad_hwc.astype(np.float32) - ref_nc).max())
        assert nc_err > 5e-2, f"Negative control failed to catch clamp-pad bug: err={nc_err}"
        print(f"[PASS] Negative control caught clamp-pad border bug: max_err={nc_err:.4f} (> 0.05)")


def test_static_cpp_hlsl_wiring() -> None:
    hdr = (REPO_ROOT / "src/framegen/IfrNetD3D12.h").read_text(encoding="utf-8")
    cpp = (REPO_ROOT / "src/framegen/IfrNetD3D12.cpp").read_text(encoding="utf-8")
    ps1 = (REPO_ROOT / "scripts/compile_d3d12_shaders.ps1").read_text(encoding="utf-8")
    hlsl = (REPO_ROOT / "src/framegen/shaders_d3d12/fastnet_v12_stem.hlsl").read_text(encoding="utf-8")
    fg = (REPO_ROOT / "src/framegen/FrameGen.cpp").read_text(encoding="utf-8")

    # Parse enum PsoId
    m_enum = re.search(r"enum PsoId\s*:\s*uint32_t\s*\{(.*?)PSO_COUNT\s*\};", hdr, re.S)
    assert m_enum, "Could not find enum PsoId"
    pso_entries = [tok.strip().split("=")[0].strip() for tok in re.sub(r"//.*", "", m_enum.group(1)).split(",") if tok.strip()]
    idx_6x6 = pso_entries.index("PSO_ENC_FAST_CONV6X6S4")
    idx_xe = pso_entries.index("PSO_XE_D4_IN")
    assert idx_6x6 < idx_xe, "PSO_ENC_FAST_CONV6X6S4 must precede PSO_XE_D4_IN"

    # Parse kCsoNames
    m_cso = re.search(r"kCsoNames\[PSO_COUNT\]\s*=\s*\{(.*?)\};", cpp, re.S)
    assert m_cso, "Could not find kCsoNames"
    cso_names = re.findall(r'L"([^"]+)"', m_cso.group(1))
    assert len(cso_names) == len(pso_entries), f"kCsoNames len {len(cso_names)} != PSO_COUNT {len(pso_entries)}"
    assert cso_names[idx_6x6] == "CS_FastEnc_Conv6x6S4.cso", f"Mismatch at idx {idx_6x6}: {cso_names[idx_6x6]}"

    # Parse xeBits
    m_xe = re.search(r"xeBits\[\]\s*=\s*\{(.*?)\};", cpp, re.S)
    assert m_xe, "Could not find xeBits"
    xe_bits = re.findall(r"\d+u", m_xe.group(1))
    assert len(xe_bits) == len(pso_entries) - idx_xe, f"xeBits len {len(xe_bits)} != {len(pso_entries) - idx_xe}"

    # Verify compile script & HLSL barrier safety
    assert "fastnet_v12_stem.hlsl" in ps1 and "CS_FastEnc_Conv6x6S4" in ps1
    b_pos = hlsl.index("GroupMemoryBarrierWithGroupSync();")
    r_pos = hlsl.index("if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;")
    assert b_pos < r_pos, "GroupMemoryBarrierWithGroupSync must execute before thread-bounds early return!"

    # Verify IsXeOptCompatible() wiring and FrameGen.cpp version acceptance
    assert cpp.count("IsXeOptCompatible()") >= 7, f"Expected >=7 IsXeOptCompatible() call sites, got {cpp.count('IsXeOptCompatible()')}"
    assert "experts == 1u" in cpp
    assert "version == 12 || version == 13" in fg

    # Verify no leftover MotionVerify references in runtime
    for fname, content in [("IfrNetD3D12.h", hdr), ("IfrNetD3D12.cpp", cpp), ("FrameGen.cpp", fg)]:
        assert "MotionVerify" not in content and "PSO_MV_" not in content, f"Leftover MotionVerify in {fname}"

    print(f"[PASS] Static C++/HLSL wiring audit (PSO_COUNT={len(pso_entries)}, xeBits={len(xe_bits)}, barrier safe, 0 MotionVerify leftovers)")


if __name__ == "__main__":
    test_exports_and_parity()
    test_static_cpp_hlsl_wiring()
    print("ALL V12 + XEOPT TESTS PASSED!")
