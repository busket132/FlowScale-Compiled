"""Summarize logged profile EMA samples. One file per benchmark."""
import argparse
import re
from pathlib import Path
from statistics import mean

def report(path, skip):
    rows = []
    active = "?"
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        match = re.search(r"XeOpt .*?active=(\d+)", line)
        if match:
            active = match[1]
        if "IfrNetD3D12 profile (ms)" not in line:
            continue
        row = dict((key, float(val)) for key, val in re.findall(r"(\w+)=([0-9]+(?:\.\d+)?)", line))
        if all(row.get(key, 0) > 0 for key in ("enc", "dec", "warp", "total")):
            rows.append((active, row))
    if not rows:
        print(path.name, "no complete profiles")
    for mask in dict.fromkeys(m for m, _ in rows):
        group = [r for m, r in rows if m == mask][skip:]
        print(path.name, "active=" + mask, "n=" + str(len(group)), "mean of EMA (ms)")
        if group:
            print(" ".join(f"{key}={mean(r[key] for r in group):.3f}" for key in group[0]
                           if all(key in r for r in group)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip", type=int, default=0, help="drop first N complete profiles per mask")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip must be nonnegative")
    for path in args.logs:
        report(path, args.skip)
