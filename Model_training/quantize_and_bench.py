#!/usr/bin/env python3
"""Quantize FlowMaskLite ONNX (Mixed INT8 + FP32/FP16 tail), benchmark on Iris Xe / DirectML,
and render a visual comparison on the fastest-motion triplets.

Setup in .venv:
    pip install onnxruntime-directml

Usage:
    python quantize_and_bench.py --onnx runs\\flowmask\\neural_fg.onnx --data .\\dataset_triplets
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
import onnxruntime as ort


class TripletCalibReader(CalibrationDataReader):
    def __init__(self, triplet_dirs: list[Path], h: int, w: int):
        self.dirs = triplet_dirs
        self.h = h
        self.w = w
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.dirs):
            return None
        d = self.dirs[self.idx]
        self.idx += 1
        a = self._load(d / "frame0.png")
        b = self._load(d / "frame2.png")
        t = np.array([0.5], dtype=np.float32)
        return {"prev_frame": a, "cur_frame": b, "t": t}

    def _load(self, p: Path) -> np.ndarray:
        buf = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        return np.transpose(rgb, (2, 0, 1))[None, ...]


def find_tail_nodes_to_exclude(onnx_path: Path) -> list[str]:
    """Exclude final refine/flow output convs from INT8 quantization to preserve sub-pixel accuracy."""
    model = onnx.load(str(onnx_path))
    exclude = []
    for node in model.graph.node:
        name_l = node.name.lower()
        if any(k in name_l for k in ("refine", "grid", "gridsample")):
            exclude.append(node.name)
    # Also exclude the last 2 Conv nodes in graph order if names were stripped
    convs = [n.name for n in model.graph.node if n.op_type == "Conv"]
    for c in convs[-2:]:
        if c and c not in exclude:
            exclude.append(c)
    return exclude


def benchmark_model(onnx_path: Path, h: int, w: int, provider: str, iters: int = 50) -> tuple[float, float]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=[provider])
    a = np.random.rand(1, 3, h, w).astype(np.float32)
    b = np.random.rand(1, 3, h, w).astype(np.float32)
    t = np.array([0.5], dtype=np.float32)
    feed = {"prev_frame": a, "cur_frame": b, "t": t}

    for _ in range(10):
        sess.run(None, feed)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return float(arr.mean()), float(np.percentile(arr, 95))


def pick_fastest_triplets(all_dirs: list[Path], limit: int = 5) -> list[Path]:
    scored = []
    for d in all_dirs[:400]:
        f0 = cv2.imdecode(np.fromfile(str(d / "frame0.png"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        f2 = cv2.imdecode(np.fromfile(str(d / "frame2.png"), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        motion = float(np.mean(np.abs(f0.astype(np.float32) - f2.astype(np.float32))))
        scored.append((motion, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:limit]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=Path("runs/flowmask/neural_fg.onnx"))
    ap.add_argument("--data", type=Path, default=Path("dataset_triplets"))
    ap.add_argument("--calib-count", type=int, default=200)
    ap.add_argument("--h", type=int, default=360)
    ap.add_argument("--w", type=int, default=640)
    args = ap.parse_args()

    all_dirs = sorted(
        p.parent for p in args.data.glob("**/frame0.png")
        if (p.parent / "frame1.png").exists() and (p.parent / "frame2.png").exists()
    )
    assert all_dirs, f"No triplets found in {args.data}"

    int8_path = args.onnx.with_name(args.onnx.stem + "_int8_mixed.onnx")
    exclude = find_tail_nodes_to_exclude(args.onnx)
    print(f"Quantizing -> {int8_path} (excluding {len(exclude)} tail/grid nodes)...", flush=True)

    quantize_static(
        model_input=str(args.onnx),
        model_output=str(int8_path),
        calibration_data_reader=TripletCalibReader(all_dirs[:args.calib_count], args.h, args.w),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude,
    )
    print(f"Sizes: FP32={args.onnx.stat().st_size / 1024:.1f} KB | INT8-mixed={int8_path.stat().st_size / 1024:.1f} KB")

    avail = ort.get_available_providers()
    print("Available ORT providers:", avail)
    for ep in ("DmlExecutionProvider", "CPUExecutionProvider"):
        if ep not in avail:
            continue
        m_fp32, p95_fp32 = benchmark_model(args.onnx, args.h, args.w, ep)
        m_int8, p95_int8 = benchmark_model(int8_path, args.h, args.w, ep)
        print(f"[{ep}] FP32: mean={m_fp32:.2f} ms (p95={p95_fp32:.2f}) | INT8-mixed: mean={m_int8:.2f} ms (p95={p95_int8:.2f})")

    # Visual check on fastest-motion triplets
    fast_dirs = pick_fastest_triplets(all_dirs, limit=5)
    ep = "DmlExecutionProvider" if "DmlExecutionProvider" in avail else "CPUExecutionProvider"
    s_fp32 = ort.InferenceSession(str(args.onnx), providers=[ep])
    s_int8 = ort.InferenceSession(str(int8_path), providers=[ep])

    rows = []
    for d in fast_dirs:
        reader = TripletCalibReader([d], args.h, args.w)
        feed = reader.get_next()
        gt = cv2.resize(cv2.imdecode(np.fromfile(str(d / "frame1.png"), dtype=np.uint8), cv2.IMREAD_COLOR), (args.w, args.h))

        def to_bgr(out_t):
            img = np.clip(out_t[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        p_fp32 = to_bgr(s_fp32.run(None, feed)[0])
        p_int8 = to_bgr(s_int8.run(None, feed)[0])
        a_bgr = to_bgr(feed["prev_frame"])
        b_bgr = to_bgr(feed["cur_frame"])
        rows.append(np.hstack([a_bgr, p_fp32, p_int8, gt, b_bgr]))

    out_img = args.onnx.with_name("fast_motion_compare.png")
    cv2.imwrite(str(out_img), np.vstack(rows))
    print(f"Saved visual comparison (prev | FP32 | INT8-mixed | GT | cur) -> {out_img}")


if __name__ == "__main__":
    main()