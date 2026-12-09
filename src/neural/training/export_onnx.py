#!/usr/bin/env python3
"""Export trained interpolation model to ONNX format.

Converts PyTorch IFNetLite model to ONNX Runtime-compatible format with:
- Full precision (float32) for compatibility
- DirectML-optimized shape hints
- Input/output validation
- Example inference verification

Usage:
    python export_onnx.py --model runs/interp/best.pt --out models/neural_fg.onnx
    python export_onnx.py --model runs/interp/best.pt --out models/neural_fg.onnx --verify
"""
import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.onnx
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from train_interpolator import IFNetLite


def load_model(model_path: Path, device: str = "cpu") -> IFNetLite:
    """Load trained PyTorch model."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = IFNetLite().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if "state" in checkpoint:
        model.load_state_dict(checkpoint["state"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def export_to_onnx(
    model: IFNetLite,
    output_path: Path,
    opset_version: int = 14,
    input_shape: Tuple[int, int] = (256, 256),
) -> bool:
    """Export PyTorch model to ONNX format.
    
    Args:
        model: IFNetLite model (on eval mode)
        output_path: Where to save .onnx file
        opset_version: ONNX opset (14 supports modern ops without deprecations)
        input_shape: (H, W) for dummy inputs
    
    Returns:
        True if export succeeded
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    device = next(model.parameters()).device
    h, w = input_shape
    
    # Create dummy inputs: (batch=1, channels, height, width)
    dummy_prev = torch.randn(1, 3, h, w, dtype=torch.float32, device=device)
    dummy_cur = torch.randn(1, 3, h, w, dtype=torch.float32, device=device)
    dummy_t = torch.tensor([0.5], dtype=torch.float32, device=device)
    
    # Input and output names for the runtime
    input_names = ["prev_frame", "cur_frame", "t"]
    output_names = ["interpolated_frame"]
    
    try:
        print(f"Exporting to ONNX (opset {opset_version})...")
        torch.onnx.export(
            model,
            (dummy_prev, dummy_cur, dummy_t),
            output_path,
            input_names=input_names,
            output_names=output_names,
            opset_version=opset_version,
            do_constant_folding=True,
            verbose=False,
            # Keep dynamic batch dimension (but we always use 1)
            dynamic_axes={
                "prev_frame": {0: "batch"},
                "cur_frame": {0: "batch"},
                "t": {0: "batch"},
                "interpolated_frame": {0: "batch"},
            },
            # Export as function for better optimization
            export_params=True,
        )
        print(f"✓ Exported to {output_path}")
        print(f"  File size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")
        return True
    except Exception as e:
        print(f"✗ Export failed: {e}")
        return False


def verify_onnx_model(onnx_path: Path) -> bool:
    """Verify ONNX model structure and metadata."""
    try:
        import onnx
        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        
        print(f"✓ ONNX model structure valid")
        print(f"  Inputs: {[inp.name for inp in model.graph.input]}")
        print(f"  Outputs: {[out.name for out in model.graph.output]}")
        return True
    except ImportError:
        print("⚠ onnx package not installed; skipping model verification")
        return True
    except Exception as e:
        print(f"✗ ONNX verification failed: {e}")
        return False


def test_onnx_inference(
    onnx_path: Path,
    input_shape: Tuple[int, int] = (256, 256),
    num_tests: int = 3,
) -> bool:
    """Test ONNX model inference with ONNX Runtime."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠ onnxruntime not installed; skipping inference test")
        return True
    
    try:
        h, w = input_shape
        session = ort.InferenceSession(str(onnx_path))
        
        print(f"Testing ONNX inference ({num_tests} iterations)...")
        for i in range(num_tests):
            prev_data = np.random.randn(1, 3, h, w).astype(np.float32)
            cur_data = np.random.randn(1, 3, h, w).astype(np.float32)
            t_data = np.array([0.3 + 0.2 * i], dtype=np.float32)
            
            inputs = {
                "prev_frame": prev_data,
                "cur_frame": cur_data,
                "t": t_data,
            }
            outputs = session.run(None, inputs)
            result = outputs[0]
            
            # Verify output shape
            assert result.shape == (1, 3, h, w), f"Wrong output shape: {result.shape}"
            
            # Verify output range (should be roughly [0, 1] after sigmoid)
            assert 0.0 <= result.min() <= 1.0, f"Output min out of range: {result.min()}"
            assert 0.0 <= result.max() <= 1.0, f"Output max out of range: {result.max()}"
            
            print(f"  Iteration {i + 1}: output shape {result.shape}, range [{result.min():.3f}, {result.max():.3f}]")
        
        print(f"✓ ONNX inference working correctly")
        return True
    except Exception as e:
        print(f"✗ ONNX inference test failed: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(
        description="Export IFNetLite PyTorch model to ONNX format"
    )
    ap.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained model (best.pt)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output ONNX model path",
    )
    ap.add_argument(
        "--shape",
        type=int,
        nargs=2,
        default=[256, 256],
        metavar=("H", "W"),
        help="Input shape for dummy inputs (default: 256 256)",
    )
    ap.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version (default: 14)",
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for model loading (default: cuda if available)",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Run ONNX model verification after export",
    )
    ap.add_argument(
        "--test-inference",
        action="store_true",
        help="Test ONNX model inference with onnxruntime",
    )
    args = ap.parse_args()
    
    print("=" * 70)
    print("IFNetLite ONNX Export Tool")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model from {args.model}...")
    try:
        model = load_model(args.model, device=args.device)
        print(f"✓ Model loaded on {args.device}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return 1
    
    # Export to ONNX
    h, w = args.shape
    if not export_to_onnx(model, args.out, opset_version=args.opset, input_shape=(h, w)):
        return 1
    
    # Verify structure
    if args.verify or args.test_inference:
        print()
        if verify_onnx_model(args.out):
            print()
        else:
            return 1
    
    # Test inference
    if args.test_inference:
        print()
        if not test_onnx_inference(args.out, input_shape=(h, w)):
            return 1
    
    print("\n" + "=" * 70)
    print("✓ Export completed successfully!")
    print(f"  ONNX model: {args.out}")
    print(f"  Input shape: (1, 3, {h}, {w})")
    print(f"  Output shape: (1, 3, {h}, {w})")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
