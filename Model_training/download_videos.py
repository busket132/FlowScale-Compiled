#!/usr/bin/env python3
"""Download 60 FPS gameplay/animation videos into .\\videos for FlowScale triplet extraction.

Uses yt-dlp + imageio-ffmpeg directly in Python (avoids Windows/PowerShell UTF-8 path issues)
and downloads video-only 60 FPS MP4 streams capped to --max-sec seconds per clip.

Automatically uses .\\cookies.txt if present in the current directory, enables Node/Deno
JS runtimes for YouTube n-challenge solving, and skips named clips already in --out.

Usage:
    pip install yt-dlp imageio-ffmpeg
    python download_videos.py --out .\\videos
    python download_videos.py --out .\\videos --cookies .\\cookies.txt
    python download_videos.py --out .\\videos --cookies-from-browser firefox
    python download_videos.py --urls "https://youtu.be/..." "https://youtu.be/..." --out .\\videos
"""

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_QUERIES = [
    ("big_buck_bunny_60fps", "ytsearch1:Big Buck Bunny 1080p 60fps blender"),
    ("cyberpunk_2077_60fps", "ytsearch1:Cyberpunk 2077 1080p 60fps no commentary gameplay"),
    ("doom_eternal_60fps", "ytsearch1:DOOM Eternal 1080p 60fps no commentary gameplay"),
    ("forza_horizon_5_60fps", "ytsearch1:Forza Horizon 5 1080p 60fps no commentary gameplay"),
    ("anime_3d_60fps", "ytsearch1:Genshin Impact 1080p 60fps combat no commentary"),
    # 3D/anime close-ups, fast camera turns & thin contours (60 FPS)
    ("zzz_anime_combat_60fps", "https://www.youtube.com/watch?v=RMKMHKh5g3M"),
    ("wuwa_anime_cutscenes_60fps", "https://www.youtube.com/watch?v=g0kwi1XGFNI"),
]


def get_ffmpeg_path() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("videos"))
    ap.add_argument("--urls", nargs="*", default=None, help="Explicit video URLs or ytsearch1: queries")
    ap.add_argument("--file", type=Path, default=None, help="Text file with one URL/query per line")
    ap.add_argument("--height", type=int, default=1080, help="Max video height (default: 1080)")
    ap.add_argument("--min-fps", type=int, default=50, help="Prefer streams with >= min-fps (default: 50)")
    ap.add_argument("--max-sec", type=int, default=180, help="Max seconds to download per video (0 = full)")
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

    # Prefer H.264 (avc1) first so ffmpeg range cutting is fast without slow AV1 CPU decode
    fmt = (
        f"bestvideo[vcodec^=avc1][fps>={args.min_fps}][height<={args.height}]/"
        f"bestvideo[fps>={args.min_fps}][height<={args.height}][ext=mp4]/"
        f"bestvideo[fps>={args.min_fps}][height<={args.height}]/"
        f"bestvideo[height<={args.height}][ext=mp4]/"
        f"best[height<={args.height}]"
    )

    for idx, (name, url) in enumerate(targets, 1):
        if name:
            existing = args.out / f"{name}.mp4"
            if existing.exists() and existing.stat().st_size > 1_000_000:
                print(f"[{idx}/{len(targets)}] Skipping existing: {existing.name}", flush=True)
                continue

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
        if args.max_sec > 0:
            ydl_opts["download_ranges"] = download_range_func(None, [(0, args.max_sec)])
            ydl_opts["force_keyframes_at_cuts"] = True

        print(f"[{idx}/{len(targets)}] Downloading: {url}", flush=True)
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            print(f"Warning: failed {url}: {exc}", file=sys.stderr)

    print(f"Done. Videos saved in {args.out.resolve()}")


if __name__ == "__main__":
    main()