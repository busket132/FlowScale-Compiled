"""FlowScale GPU Scheduling v1. Python 3.9+ on Windows, next to FlowScale.exe."""
import argparse
import csv
import datetime
import os
from pathlib import Path
import re
import statistics
import subprocess
import zipfile


def extract(text, mode):
    def one(pattern, source=text, default=None):
        match = re.search(pattern, source)
        return match[1] if match else default

    actual = one(r"GPU Scheduling v1 requested=\d+ active=(\d+)")
    mask = one(r"XeOpt v2 final active=(\d+)")
    gpu = one(r"D3D11 selected adapter ([^\r\n]+)", default="")
    settings = one(r"Activation #1 started: .*?exe=([^\r\n]+)", default="")
    summary = one(r"Activation #1 summary: ([^\r\n]+)", default="")
    flags = []
    if not gpu:
        flags.append("missingGPU")
    if actual != str(mode):
        flags.append("checkScheduler")
    if mask != "1223" or "restoring packed layout" in text:
        flags.append("checkXeOpt")
    if ("flow=2048x1152 -> out=2560x1440" not in text or
            "FG=x2 quality=Balanced pacing=Low latency" not in settings):
        flags.append("checkSettings")
    if len(re.findall(r"Activation #\d+ started",text)) != 1:
        flags.append("checkSessions")
    rows = []
    for line in text.splitlines():
        if "IfrNetD3D12 profile (ms)" in line:
            d = {k:float(v) for k,v in re.findall(r"(\w+)=([0-9.]+)",line)}
            if all(d.get(k,0)>0 for k in ("enc","dec","warp","total")):
                rows.append(d)
    if len(rows)>1:
        rows = rows[1:]
    seconds = float(one(r"^([0-9.]+) s", summary, 0))
    if not summary:
        flags.append("incomplete")
    if seconds < 55 or len(rows)<8:
        flags.append("short")
    r = dict(gpu=gpu,requested=mode,active=actual,mask=mask,seconds=seconds,profiles=len(rows))
    for k in ("enc","dec","warp","total"):
        r[k] = round(statistics.mean(x[k] for x in rows),3) if rows else None
    for k,pattern in (("capture",r"capture=\d+ \(([\d.]+)"),("source",r"consumed=\d+ \(([\d.]+)"),
                      ("output",r"output=\d+ \(([\d.]+)"),("low1",r"output=\d+ .*?1% low=([\d.]+)"),
                      ("p99",r"FT output [^=]+=[\d./]+/([\d.]+) ms"),
                      ("latency95",r"latency samples=\d+ p50/p95=[\d.]+/([\d.]+)"),
                      ("captureDrops",r"capture=\d+ .*?dropped=(\d+)"),
                      ("shed",r"output shed=(\d+)"),("failures",r"generation failures=(\d+)")):
        r[k] = one(pattern,summary)
    r["shedPerMin"] = round(60*int(r["shed"])/seconds,2) if seconds and r["shed"] else None
    waits = re.findall(r"allocator fence: calls=(\d+) over0.5ms=(\d+) avg=([\d.]+) max=([\d.]+)",text)
    calls = sum(int(w[0]) for w in waits)
    r["waitSlowPct"] = round(100*sum(int(w[1]) for w in waits)/calls,2) if calls else None
    r["waitMaxMs"] = max((float(w[3]) for w in waits), default=None)
    for k in ("deferrals","blockedMs","longestMs","presentedWhileBusy","deferred","copied","discarded",
              "slot95","late95","planned","PresentAccepted"):
        r[k] = one(r"\b"+k+r"=([0-9.]+)")
    if mode in (3,4) and r["deferred"] in (None,"0"):
        flags.append("noDeferredSamples")
    r["status"] = ",".join(flags) or "ok"
    return (settings,one(r"active from ([^\r\n]+)"),gpu),r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes",type=int,nargs="+",choices=range(5),default=[2,0,0,2])
    parser.add_argument("--auto",action="store_true",help="One run using application defaults")
    args = parser.parse_args()
    if args.auto:
        args.modes = [2]
    exe = Path(__file__).resolve().with_name("FlowScale.exe")
    if os.name!="nt" or not exe.is_file():
        raise SystemExit("Положи скрипт рядом с FlowScale.exe на Windows.")
    log = Path(os.environ["LOCALAPPDATA"])/"FlowScale"/"flowscale.log"
    dest = exe.parent/datetime.datetime.now().strftime("Scheduling_%Y%m%d_%H%M%S")
    dest.mkdir()
    if log.exists():
        (dest/"previous.log").write_bytes(log.read_bytes())
    print("Закрой FlowScale. Используй одну и ту же видеокарту, x2 Balanced Low latency, 1440p, 80%.")
    print("Каждый раз повтори одну сцену 60–90 с, останови генерацию и выйди из трея.")
    runs = []
    reference = None
    for i,mode in enumerate(args.modes,1):
        input(f"Прогон {i}/{len(args.modes)}, XeOpt 1223, планировщик {mode}. Enter > ")
        before = log.stat().st_mtime_ns if log.exists() else None
        env = os.environ.copy()
        if args.auto:
            env.pop("FLOWSCALE_XEOPT",None)
            env.pop("FLOWSCALE_GPU_SCHED",None)
        else:
            env.update(FLOWSCALE_XEOPT="1223",FLOWSCALE_GPU_SCHED=str(mode))
        result = subprocess.run([str(exe)],cwd=exe.parent,env=env)
        if not log.exists() or log.stat().st_mtime_ns==before:
            raise SystemExit("Нового лога нет. Полностью закрой старый FlowScale и повтори запуск.")
        raw = log.read_bytes()
        (dest/f"run{i}_sched{mode}.log").write_bytes(raw)
        key,r = extract(raw.decode("utf-8","replace"),mode)
        if reference is None and r["status"] in ("ok","short"):
            reference = key
        if reference and reference != key:
            r["status"] += ",configChanged"
        if result.returncode:
            r["status"] += ",exit"+str(result.returncode)
        runs.append(r)
        print(" | ".join(f"{k}={r[k]}" for k in ("active","source","output","low1","p99","shedPerMin","waitSlowPct","status")))
        with (dest/"summary.csv").open("w",newline="",encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file,fieldnames=r.keys())
            writer.writeheader()
            writer.writerows(runs)
        with zipfile.ZipFile(dest.with_suffix(".zip"),"w",zipfile.ZIP_DEFLATED) as z:
            for p in [*dest.glob("run*.log"),dest/"summary.csv"]:
                z.write(p,p.name)
        print(dest.with_suffix(".zip"))
if __name__=="__main__":
    main()
