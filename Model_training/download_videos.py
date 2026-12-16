#!/usr/bin/env python3
r"""Download 60 FPS gameplay/animation videos into .\videos for FlowScale triplet extraction.

Uses yt-dlp + imageio-ffmpeg directly in Python (avoids Windows/PowerShell UTF-8 path issues)
and downloads video-only 60 FPS SDR MP4 streams capped to --max-sec seconds per clip,
skipping --start-sec (or ?t=Ns in URL) so intros don't pollute the dataset.

Automatically uses .\cookies.txt if present in the current directory, enables Node/Deno
JS runtimes for YouTube n-challenge solving, and skips named clips already in --out.

Usage:
    pip install yt-dlp imageio-ffmpeg
    python download_videos.py --out .\videos
    python download_videos.py --out .\videos --start-sec 10 --max-sec 360
    python download_videos.py --urls "https://youtu.be/..." "https://youtu.be/..." --out .\videos
"""

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

DEFAULT_QUERIES = [
    ("big_buck_bunny_60fps", "https://www.youtube.com/watch?v=aqz-KE-bpKQ&t=5s"),
    ("cyberpunk_2077_60fps", "https://www.youtube.com/watch?v=9FRCMEQ7-fA&t=2s"),
    ("forza_horizon_5_60fps", "https://youtu.be/Y2E8wythLMw"),
    ("anime_3d_60fps", "https://www.youtube.com/watch?v=dv_G1OzoTO0"),
    ("titanfall_2_60fps", "https://www.youtube.com/watch?v=KfeipRwP8vo"),
    ("mirrors_edge_60fps", "https://www.youtube.com/watch?v=9Dbnww1L2q0"),
    ("ghost_runner_60fps", "https://www.youtube.com/watch?v=KAdYpKH8CXc"),
    ("rocket_league_60fps", "https://www.youtube.com/watch?v=pMzzjLmK_1M"),
]


def get_ffmpeg_path() -> str | None:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg
        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if not src.exists():
            return None
        if os.name == "nt" and src.name.lower() != "ffmpeg.exe":
            shim_dir = Path(tempfile.gettempdir()) / "flowscale_ffmpeg_bin"
            shim_dir.mkdir(parents=True, exist_ok=True)
            dst = shim_dir / "ffmpeg.exe"
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
            os.environ["PATH"] = str(shim_dir) + os.pathsep + os.environ.get("PATH", "")
            return str(dst)
        return str(src)
    except Exception:
        return None


def parse_url_start_sec(url: str) -> int:
    m = re.search(r"[?&]t=(\d+)s?", url)
    return int(m.group(1)) if m else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("videos"))
    ap.add_argument("--urls", nargs="*", default=None, help="Explicit video URLs")
    ap.add_argument("--file", type=Path, default=None, help="Text file with one URL per line")
    ap.add_argument("--height", type=int, default=1080, help="Max video height (default: 1080)")
    ap.add_argument("--min-fps", type=int, default=60, help="Strict minimum FPS (default: 60)")
    ap.add_argument("--start-sec", type=int, default=10, help="Skip first N seconds to avoid intros (default: 10)")
    ap.add_argument("--max-sec", type=int, default=360, help="Max seconds to download per video (0 = full)")
    ap.add_argument("--cookies-from-browser", type=str, default=None, help="Browser name for cookies (e.g. firefox, chrome, edge)")
    ap.add_argument("--cookies", type=Path, default=None, help="Path to Netscape cookies.txt file (auto-uses ./cookies.txt if present)")
    args = ap.parse_args()

    try:
        import yt_dlp
        from yt_dlp.utils import download_range_func
    except ImportError:
        print("yt-dlp not installed. Run: pip install yt-dlp imageio-ffmpeg", file=sys.stderr)
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_path()

    has_deno = shutil.which("deno") is not None
    has_node = shutil.which("node") is not None
    if not has_deno and not has_node:
        print(
            "Note: neither 'deno' nor 'node' found on PATH. If YouTube reports 'n challenge solving failed', "
            "run: winget install DenoLand.Deno",
            flush=True,
        )

    cookie_file = args.cookies
    if cookie_file is None and not args.cookies_from_browser:
        local_cookies = Path("cookies.txt")
        if local_cookies.exists():
            cookie_file = local_cookies
            print(f"Using cookies file: {cookie_file.resolve()}", flush=True)

    targets: list[tuple[str | None, str]] = []
    if args.file and args.file.exists():
        for line in args.file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                targets.append((None, line))
    if args.urls:
        for u in args.urls:
            targets.append((None, u))
    if not targets:
        targets = [(name, q) for name, q in DEFAULT_QUERIES]

    # Strict >= min-fps SDR stream; prefer H.264 (avc1) first so ffmpeg range cutting is fast & 8-bit SDR
    fmt = (
        f"bestvideo[vcodec^=avc1][fps>={args.min_fps}][height<={args.height}]/"
        f"bestvideo[dynamic_range=SDR][fps>={args.min_fps}][height<={args.height}][ext=mp4]/"
        f"bestvideo[dynamic_range=SDR][fps>={args.min_fps}][height<={args.height}]/"
        f"bestvideo[fps>={args.min_fps}][height<={args.height}]"
    )

    for idx, (name, url) in enumerate(targets, 1):
        if name:
            existing = args.out / f"{name}.mp4"
            if existing.exists() and existing.stat().st_size > 1_000_000:
                print(f"[{idx}/{len(targets)}] Skipping existing: {existing.name}", flush=True)
                continue

        start_sec = max(args.start_sec, parse_url_start_sec(url))
        end_sec = (start_sec + args.max_sec) if args.max_sec > 0 else float("inf")

        outtmpl = str(args.out / (f"{name}.%(ext)s" if name else "%(title).80s [%(id)s].%(ext)s"))
        ydl_opts = {
            "format": fmt,
            "outtmpl": outtmpl,
            "noplaylist": True,
            "merge_output_format": "mp4",
            "retries": 3,
            "quiet": False,
            "js_runtimes": {"deno": {}, "node": {}},
            "remote_components": ["ejs:github"],
        }
        if ffmpeg_exe:
            ydl_opts["ffmpeg_location"] = ffmpeg_exe
        if args.cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = (args.cookies_from_browser,)
        if cookie_file:
            ydl_opts["cookiefile"] = str(cookie_file)
        if start_sec > 0 or args.max_sec > 0:
            ydl_opts["download_ranges"] = download_range_func(None, [(start_sec, end_sec)])
            ydl_opts["force_keyframes_at_cuts"] = True

        print(f"[{idx}/{len(targets)}] Downloading ({start_sec}s..{end_sec if args.max_sec > 0 else 'end'}s, >={args.min_fps}fps): {url}", flush=True)
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            print(f"Warning: failed {url}: {exc}", file=sys.stderr)

    print(f"Done. Videos saved in {args.out.resolve()}")


if __name__ == "__main__":
    main()
