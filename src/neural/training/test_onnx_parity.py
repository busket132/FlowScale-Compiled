#!/usr/bin/env python3
"""Test parity between PyTorch and ONNX models.

Verifies that exported ONNX model produces identical (or near-identical) results
to the original PyTorch model across various input conditions:
- Different frame sizes
- Different time values (t)
- Random input variations
- Numerical precision analysis

Usage:
    python test_onnx_parity.py --model runs/interp/best.pt --onnx models/neural_fg.onnx
    python test_onnx_parity.py --model runs/interp/best.pt --onnx models/neural_fg.onnx --verbose
"""
import argparse
import sys
from pathlib import Path
from typing import Tuple
import statistics

import torch
import torch.onnx
import numpy as np


def load_pytorch_model(model_path: Path, device: str = "cpu"):
    """Load PyTorch model for testing."""
    sys.path.insert(0, str(Path(__file__).parent))
    from train_interpolator import IFNetLite
    
    model = IFNetLite().to(device).eval()
    checkpoint = torch.load(model_path, map_location=device)
    if "state" in checkpoint:
        model.load_state_dict(checkpoint["state"])
    else:
        model.load_state_dict(checkpoint)
    
    return model


def load_onnx_session(onnx_path: Path):
    """Load ONNX Runtime session."""
    try:
        import onnxruntime as ort
        # Prefer CPU for consistent testing (unless GPU explicitly requested)
        return ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )
    except ImportError:
        raise RuntimeError("onnxruntime not installed. Install via: pip install onnxruntime")


def pytorch_inference(
    model,
    prev_frame: np.ndarray,
    cur_frame: np.ndarray,
    t: float,
    device: str = "cpu",
) -> np.ndarray:
    """Run PyTorch model inference."""
    with torch.no_grad():
        prev_t = torch.from_numpy(prev_frame).float().to(device)
        cur_t = torch.from_numpy(cur_frame).float().to(device)
        t_t = torch.tensor([t], dtype=torch.float32, device=device)
        
        output = model(prev_t, cur_t, t_t)
        return output.cpu().numpy()


def onnx_inference(
    session,
    prev_frame: np.ndarray,
    cur_frame: np.ndarray,
    t: float,
) -> np.ndarray:
    """Run ONNX Runtime inference."""
    inputs = {
        "prev_frame": prev_frame.astype(np.float32),
        "cur_frame": cur_frame.astype(np.float32),
        "t": np.array([t], dtype=np.float32),
    }
    outputs = session.run(None, inputs)
    return outputs[0]


def compute_metrics(pytorch_output: np.ndarray, onnx_output: np.ndarray) -> dict:
    """Compute numerical difference metrics."""
    diff = pytorch_output - onnx_output
    abs_diff = np.abs(diff)
    
    return {
        "mean_abs_error": float(np.mean(abs_diff)),
        "max_abs_error": float(np.max(abs_diff)),
        "std_error": float(np.std(abs_diff)),
        "mse": float(np.mean(diff ** 2)),
        "psnr": float(20 * np.log10(1.0 / np.sqrt(np.mean(diff ** 2) + 1e-8))),
        # Percentage of pixels with error > threshold
        "pct_error_gt_1e3": float(100 * np.mean(abs_diff > 1e-3)),
        "pct_error_gt_1e4": float(100 * np.mean(abs_diff > 1e-4)),
    }


class TestSuite:
    """Comprehensive ONNX parity test suite."""
    
    def __init__(
        self,
        pytorch_model,
        onnx_session,
        device: str = "cpu",
        verbose: bool = False,
    ):
        self.pytorch_model = pytorch_model
        self.onnx_session = onnx_session
        self.device = device
        self.verbose = verbose
        self.results = []
    
    def test_case(
        self,
        name: str,
        h: int,
        w: int,
        t: float,
        seed: int = 42,
    ) -> dict:
        """Run a single test case."""
        np.random.seed(seed)
        
        # Generate random inputs in [0, 1] range
        prev = np.random.randn(1, 3, h, w).astype(np.float32)
        cur = np.random.randn(1, 3, h, w).astype(np.float32)
        
        # Clip to reasonable range (network might not be trained on extreme values)
        prev = np.clip(prev, -1.0, 1.0)
        cur = np.clip(cur, -1.0, 1.0)
        
        # Run inference
        pytorch_out = pytorch_inference(self.pytorch_model, prev, cur, t, self.device)
        onnx_out = onnx_inference(self.onnx_session, prev, cur, t)
        
        # Compute metrics
        metrics = compute_metrics(pytorch_out, onnx_out)
        metrics["name"] = name
        metrics["shape"] = (h, w)
        metrics["t"] = t
        
        self.results.append(metrics)
        
        if self.verbose:
            print(f"\n{name}:")
            print(f"  Shape: 1x3x{h}x{w}, t={t:.2f}")
            print(f"  Mean error: {metrics['mean_abs_error']:.2e}")
            print(f"  Max error:  {metrics['max_abs_error']:.2e}")
            print(f"  Std error:  {metrics['std_error']:.2e}")
            print(f"  PSNR:       {metrics['psnr']:.2f} dB")
            print(f"  % pixels >1e-3: {metrics['pct_error_gt_1e3']:.2f}%")
        
        return metrics
    
    def run_all(self) -> bool:
        """Run comprehensive test suite."""
        print("Running ONNX parity tests...\n")
        
        # Test 1: Small spatial resolution
        self.test_case("Test 1: 64x64 @ t=0.5", h=64, w=64, t=0.5, seed=10)
        
        # Test 2: Medium spatial resolution
        self.test_case("Test 2: 256x256 @ t=0.3", h=256, w=256, t=0.3, seed=11)
        
        # Test 3: HD resolution
        self.test_case("Test 3: 720x480 @ t=0.7", h=720, w=480, t=0.7, seed=12)
        
        # Test 4: Different t values (edge cases)
        self.test_case("Test 4: 256x256 @ t=0.0 (prev)", h=256, w=256, t=0.0, seed=13)
        self.test_case("Test 5: 256x256 @ t=1.0 (cur)", h=256, w=256, t=1.0, seed=14)
        self.test_case("Test 6: 256x256 @ t=0.5 (mid)", h=256, w=256, t=0.5, seed=15)
        
        # Test 7: Non-square aspect ratios
        self.test_case("Test 7: 384x256 (3:2 ratio)", h=384, w=256, t=0.5, seed=16)
        self.test_case("Test 8: 256x384 (2:3 ratio)", h=256, w=384, t=0.5, seed=17)
        
        # Summary
        self.print_summary()
        
        # Check if all tests pass (error < 1e-3)
        max_errors = [r["max_abs_error"] for r in self.results]
        all_pass = all(err < 1e-3 for err in max_errors)
        
        return all_pass
    
    def print_summary(self):
        """Print summary of all test results."""
        if not self.results:
            print("No tests run.")
            return
        
        print("\n" + "=" * 80)
        print("PARITY TEST SUMMARY")
        print("=" * 80)
        
        # Statistics
        mean_errors = [r["mean_abs_error"] for r in self.results]
        max_errors = [r["max_abs_error"] for r in self.results]
        psnrs = [r["psnr"] for r in self.results]
        
        print(f"\nAcross {len(self.results)} test cases:")
        print(f"  Mean error:     {statistics.mean(mean_errors):.2e} ± {statistics.stdev(mean_errors) if len(mean_errors) > 1 else 0:.2e}")
        print(f"  Max error:      {statistics.mean(max_errors):.2e} (max: {max(max_errors):.2e})")
        print(f"  PSNR:           {statistics.mean(psnrs):.2f} dB ± {statistics.stdev(psnrs) if len(psnrs) > 1 else 0:.2f}")
        
        # Detailed table
        print(f"\n{'Test':<35} {'Shape':<12} {'t':<6} {'Mean Error':<15} {'Max Error':<15} {'PSNR':<10}")
        print("-" * 93)
        for r in self.results:
            print(
                f"{r['name']:<35} "
                f"{str(r['shape']):<12} "
                f"{r['t']:<6.2f} "
                f"{r['mean_abs_error']:<15.2e} "
                f"{r['max_abs_error']:<15.2e} "
                f"{r['psnr']:<10.2f}"
            )
        
        # Verdict
        max_all = max(max_errors)
        print("\n" + "=" * 80)
        if max_all < 1e-4:
            print("✓ PASS: Excellent parity (<1e-4 max error)")
            verdict = "EXCELLENT"
        elif max_all < 1e-3:
            print("✓ PASS: Good parity (<1e-3 max error)")
            verdict = "GOOD"
        elif max_all < 1e-2:
            print("⚠ WARN: Acceptable parity (<1e-2 max error)")
            verdict = "ACCEPTABLE"
        else:
            print("✗ FAIL: Poor parity (>1e-2 max error)")
            verdict = "POOR"
        
        print(f"Verdict: {verdict}")
        print("=" * 80)


def main():
    ap = argparse.ArgumentParser(
        description="Test numerical parity between PyTorch and ONNX models"
    )
    ap.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to PyTorch model (best.pt)",
    )
    ap.add_argument(
        "--onnx",
        type=Path,
        required=True,
        help="Path to ONNX model (neural_fg.onnx)",
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for PyTorch model (default: cuda if available)",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed results for each test",
    )
    args = ap.parse_args()
    
    print("=" * 80)
    print("ONNX Parity Test Suite")
    print("=" * 80)
    
    # Verify files exist
    if not args.model.exists():
        print(f"✗ PyTorch model not found: {args.model}")
        return 1
    if not args.onnx.exists():
        print(f"✗ ONNX model not found: {args.onnx}")
        return 1
    
    # Load models
    print(f"\nLoading PyTorch model from {args.model}...")
    try:
        pytorch_model = load_pytorch_model(args.model, device=args.device)
        print(f"✓ PyTorch model loaded on {args.device}")
    except Exception as e:
        print(f"✗ Failed to load PyTorch model: {e}")
        return 1
    
    print(f"\nLoading ONNX model from {args.onnx}...")
    try:
        onnx_session = load_onnx_session(args.onnx)
        print(f"✓ ONNX model loaded")
    except Exception as e:
        print(f"✗ Failed to load ONNX model: {e}")
        return 1
    
    # Run tests
    suite = TestSuite(
        pytorch_model,
        onnx_session,
        device=args.device,
        verbose=args.verbose,
    )
    
    if suite.run_all():
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
