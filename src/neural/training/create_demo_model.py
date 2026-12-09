#!/usr/bin/env python3
"""Create and export a compact demo model for testing LSFG pipeline.

This script:
1. Creates a minimal but functional IFNetLite variant
2. Trains it on synthetic data (no external dataset required)
3. Exports to ONNX format
4. Can be used immediately for C++ integration testing

The demo model is intentionally simple and not optimized for quality,
but demonstrates the full pipeline end-to-end.

Usage:
    python create_demo_model.py --epochs 10 --out demo_model.onnx
"""
import argparse
import sys
from pathlib import Path
from typing import Optional
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


class CompactFlowNet(nn.Module):
    """Minimal flow estimation network (1/4 the size of FlowNet)."""
    
    def __init__(self):
        super().__init__()
        
        def block(cin):
            return nn.Sequential(
                nn.Conv2d(cin, 32, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(32, 48, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(48, 2, 3, padding=1))
        
        # 2-level pyramid (not 4), smaller channels
        self.blocks = nn.ModuleList([block(9)] + [block(11)])
    
    def forward(self, a, b):
        flows, outs = [], []
        for lvl in range(2):
            if lvl > 0:
                a = F.avg_pool2d(a, 2)
                b = F.avg_pool2d(b, 2)
                flows = [F.avg_pool2d(f, 2) / 2 for f in flows]
            
            corr = torch.cat([a, b, (a - b).abs()], dim=1)
            f = self.blocks[lvl](corr) if lvl == 0 else None
            
            if lvl == 0:
                flows = [f]
            else:
                up = F.interpolate(flows[-1], size=a.shape[-2:], mode="bilinear", align_corners=True)
                flows.append(up + self.blocks[lvl](torch.cat([corr, up], dim=1)))
            
            outs.append(flows[-1])
        
        return outs


class CompactIFNet(nn.Module):
    """Minimal interpolation network for demo purposes."""
    
    def __init__(self):
        super().__init__()
        self.flownet = CompactFlowNet()
        
        # Smaller fusion network
        self.fusion = nn.Sequential(
            nn.Conv2d(3 * 2 + 2 + 1, 32, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 3, 3, padding=1))
    
    def forward(self, prev, cur, t: torch.Tensor):
        """Predict interpolated frame at position t ∈ [0, 1]."""
        flow = self.flownet(prev, cur)[-1]
        
        # Warp previous frame
        _, _, h, w = prev.shape
        gy, gx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=prev.device),
            torch.linspace(-1, 1, w, device=prev.device),
            indexing="ij")
        grid = torch.stack([
            gx + flow[:, 0] * 2 / (w - 1),
            gy + flow[:, 1] * 2 / (h - 1)
        ], dim=-1)
        w_prev = F.grid_sample(prev, grid, mode="bilinear", padding_mode="border", align_corners=True)
        
        # Blend
        t_map = t.view(-1, 1, 1, 1).expand_as(prev[:, :1])
        x = torch.cat([w_prev, cur, flow, t_map], dim=1)
        return torch.sigmoid(self.fusion(x))


def generate_synthetic_data(batch_size: int = 32, num_batches: int = 10, h: int = 128, w: int = 128):
    """Generate synthetic frame triplets for training."""
    for _ in range(num_batches):
        # Random frames (simulate natural image statistics)
        prev = torch.randn(batch_size, 3, h, w) * 0.5 + 0.5
        cur = torch.randn(batch_size, 3, h, w) * 0.5 + 0.5
        
        # Clamp to valid range
        prev = torch.clamp(prev, 0, 1)
        cur = torch.clamp(cur, 0, 1)
        
        # Ground truth: simple linear interpolation
        t = torch.rand(batch_size, 1)
        gt = prev * (1 - t) + cur * t
        
        yield prev, cur, t, gt


def train_demo_model(epochs: int = 10, device: str = "cpu", lr: float = 1e-3) -> nn.Module:
    """Train compact demo model on synthetic data."""
    model = CompactIFNet().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    
    print(f"Training compact demo model on {device}...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        num_batches = 0
        
        for prev, cur, t, gt in generate_synthetic_data(batch_size=16, num_batches=5, h=128, w=128):
            prev, cur, t, gt = prev.to(device), cur.to(device), t.to(device), gt.to(device)
            
            optimizer.zero_grad()
            pred = model(prev, cur, t)
            loss = criterion(pred, gt)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(1, num_batches)
        progress = "=" * (epoch * 50 // epochs)
        print(f"Epoch {epoch:2d}/{epochs} [{progress:<50}] Loss: {avg_loss:.4f}")
    
    print(f"✓ Training complete")
    return model


def export_demo_to_onnx(model: nn.Module, output_path: Path, h: int = 128, w: int = 128) -> bool:
    """Export trained demo model to ONNX."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    device = next(model.parameters()).device
    
    # Create dummy inputs
    dummy_prev = torch.randn(1, 3, h, w, device=device)
    dummy_cur = torch.randn(1, 3, h, w, device=device)
    dummy_t = torch.tensor([0.5], device=device)
    
    try:
        torch.onnx.export(
            model,
            (dummy_prev, dummy_cur, dummy_t),
            output_path,
            input_names=["prev_frame", "cur_frame", "t"],
            output_names=["interpolated_frame"],
            opset_version=14,
            do_constant_folding=True,
            dynamic_axes={
                "prev_frame": {0: "batch"},
                "cur_frame": {0: "batch"},
                "t": {0: "batch"},
                "interpolated_frame": {0: "batch"},
            },
        )
        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✓ Exported to {output_path} ({file_size_mb:.2f} MB)")
        return True
    except Exception as e:
        print(f"✗ Export failed: {e}")
        return False


def verify_demo_inference(model_path: Path, h: int = 128, w: int = 128) -> bool:
    """Quick verification of ONNX model inference."""
    try:
        import onnxruntime as ort
        import numpy as np
        
        session = ort.InferenceSession(str(model_path))
        
        # Test inference
        prev_data = np.random.randn(1, 3, h, w).astype(np.float32)
        cur_data = np.random.randn(1, 3, h, w).astype(np.float32)
        t_data = np.array([0.5], dtype=np.float32)
        
        inputs = {
            "prev_frame": prev_data,
            "cur_frame": cur_data,
            "t": t_data,
        }
        outputs = session.run(None, inputs)
        result = outputs[0]
        
        print(f"✓ Inference test passed")
        print(f"  Output shape: {result.shape}, range: [{result.min():.3f}, {result.max():.3f}]")
        return True
    except ImportError:
        print("⚠ onnxruntime not available; skipping verification")
        return True
    except Exception as e:
        print(f"✗ Verification failed: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(
        description="Create and export a compact demo ONNX model for LSFG testing"
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Training epochs (default: 10)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("demo_neural_fg.onnx"),
        help="Output ONNX model path (default: demo_neural_fg.onnx)",
    )
    ap.add_argument(
        "--shape",
        type=int,
        nargs=2,
        default=[128, 128],
        metavar=("H", "W"),
        help="Training/export shape (default: 128 128)",
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device (default: cuda if available)",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify model after export",
    )
    args = ap.parse_args()
    
    print("=" * 70)
    print("Compact Demo Model Builder")
    print("=" * 70)
    
    h, w = args.shape
    
    # Train
    print(f"\n1. Training model on synthetic data...")
    model = train_demo_model(epochs=args.epochs, device=args.device)
    
    # Export
    print(f"\n2. Exporting to ONNX...")
    if not export_demo_to_onnx(model, args.out, h=h, w=w):
        return 1
    
    # Verify
    if args.verify:
        print(f"\n3. Verifying model...")
        if not verify_demo_inference(args.out, h=h, w=w):
            return 1
    
    print("\n" + "=" * 70)
    print("✓ Demo model creation complete!")
    print(f"  ONNX model: {args.out}")
    print(f"  Input shape: (1, 3, {h}, {w})")
    print(f"  Output shape: (1, 3, {h}, {w})")
    print("\nUsage in C++:")
    print(f"  Copy {args.out} to bin/models/neural_fg.onnx")
    print("  Recompile with -DFS_WITH_NEURAL=ON")
    print("  Set FrameGen::Mode::Neural to use this model")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
