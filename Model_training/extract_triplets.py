"""Extract clean (frame_A, frame_GT, frame_B) triplets from 60/120fps videos for FlowScale training.

Optimized with cap.grab() frame skipping so unvisited frames are not decoded or resized.

Usage:
    python extract_triplets.py --input ".\\videos" --out ".\\dataset_triplets" --stride 12 --size 512 --max-per-video 1200
"""

import argparse
from pathlib import Path
import cv2
import numpy as np


def is_valid_triplet(f0: np.ndarray, f1: np.ndarray, f2: np.ndarray,
                     min_motion: float, max_cut: float) -> bool:
    d01 = float(np.mean(np.abs(f0.astype(np.float32) - f1.astype(np.float32)))) / 255.0
    d12 = float(np.mean(np.abs(f1.astype(np.float32) - f2.astype(np.float32)))) / 255.0
    d02 = float(np.mean(np.abs(f0.astype(np.float32) - f2.astype(np.float32)))) / 255.0
    if d02 < min_motion:
        return False
    if d01 > max_cut or d12 > max_cut or d02 > max_cut * 1.4:
        return False
    if min(d01, d12) < 0.25 * max(d01, d12):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to 60/120fps video file or folder of videos")
    ap.add_argument("--out", required=True, help="Output directory for triplet folders")
    ap.add_argument("--stride", type=int, default=12, help="Step between triplets in source frames")
    ap.add_argument("--gap", type=int, default=1, help="Frame step between A->GT->B (1 for 60->30fps, 2 for 120->30fps)")
    ap.add_argument("--size", type=int, default=512, help="Random crop size (0 = keep full resolution)")
    ap.add_argument("--resize-w", type=int, default=1280, help="Resize width before cropping (0 = native)")
    ap.add_argument("--resize-h", type=int, default=720, help="Resize height before cropping (0 = native)")
    ap.add_argument("--min-motion", type=float, default=0.008, help="Minimum mean L1 motion to keep")
    ap.add_argument("--max-cut", type=float, default=0.10, help="Maximum mean L1 before treating as scene cut / extreme jump")
    ap.add_argument("--max-triplets", type=int, default=6000, help="Stop after N total saved triplets")
    ap.add_argument("--max-per-video", type=int, default=1200, help="Max triplets to save from a single video (0 = unlimited)")
    args = ap.parse_args()

    in_path = Path(args.input)
    videos = [in_path] if in_path.is_file() else sorted(
        p for p in in_path.iterdir() if p.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov", ".webm"}
    )
    if not videos:
        print(f"No video files found in {in_path}", flush=True)
        return

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    saved = 0
    png_flags = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    need = 2 * args.gap + 1
    can_grab_skip = args.stride > 2 * args.gap

    for v_idx, vid in enumerate(videos, 1):
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            print(f"[{v_idx}/{len(videos)}] Skip unreadable: {vid.name}", flush=True)
            continue
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        print(f"[{v_idx}/{len(videos)}] Reading {vid.name} ({total_frames} frames, {fps:.1f} fps)...", flush=True)

        buf = []
        idx = 0
        vid_saved = 0
        while saved < args.max_triplets and (args.max_per_video <= 0 or vid_saved < args.max_per_video):
            if can_grab_skip:
                rem = idx % args.stride
                if rem not in (0, args.gap, 2 * args.gap):
                    if not cap.grab():
                        break
                    idx += 1
                    continue
                if not cap.grab():
                    break
                ok, frame = cap.retrieve()
                if not ok:
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break

            if args.resize_w > 0 and args.resize_h > 0:
                frame = cv2.resize(frame, (args.resize_w, args.resize_h), interpolation=cv2.INTER_AREA)
            buf.append(frame)
            if len(buf) > need:
                buf.pop(0)

            ready = (idx % args.stride == 2 * args.gap) if can_grab_skip else (idx % args.stride == 0)
            if len(buf) == need and ready:
                f0, f1, f2 = buf[0], buf[args.gap], buf[2 * args.gap]
                if is_valid_triplet(f0, f1, f2, args.min_motion, args.max_cut):
                    if args.size > 0 and f0.shape[0] >= args.size and f0.shape[1] >= args.size:
                        y0 = int(rng.integers(0, f0.shape[0] - args.size + 1))
                        x0 = int(rng.integers(0, f0.shape[1] - args.size + 1))
                        f0 = f0[y0:y0 + args.size, x0:x0 + args.size]
                        f1 = f1[y0:y0 + args.size, x0:x0 + args.size]
                        f2 = f2[y0:y0 + args.size, x0:x0 + args.size]
                    tdir = out_root / f"{saved:06d}"
                    tdir.mkdir(exist_ok=True)
                    cv2.imwrite(str(tdir / "frame0.png"), f0, png_flags)
                    cv2.imwrite(str(tdir / "frame1.png"), f1, png_flags)
                    cv2.imwrite(str(tdir / "frame2.png"), f2, png_flags)
                    saved += 1
                    vid_saved += 1
                    if saved % 100 == 0:
                        print(f"  saved {saved} total (video {vid_saved}, frame {idx}/{total_frames})", flush=True)
                if can_grab_skip:
                    buf.clear()
            idx += 1
        cap.release()
        print(f"  -> {vid.name}: +{vid_saved} triplets (total {saved})", flush=True)
        if saved >= args.max_triplets:
            break

    print(f"Done. Total triplets saved: {saved} -> {out_root}", flush=True)


if __name__ == "__main__":
    main()