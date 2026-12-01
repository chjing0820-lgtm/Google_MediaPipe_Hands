# -*- coding: utf-8 -*-
"""
延迟探针：量化"相机出帧 → 结果算完"和"相机出帧 → 画完"的分布
==============================================================

用法：

    .venv\\Scripts\\python.exe tools\\latency_probe.py --seconds 20
    .venv\\Scripts\\python.exe tools\\latency_probe.py --seconds 20 --ab     # runtime 开关 A/B

输出 p50 / p90 / p99 / max 四列。**判断"卡"要看 p99**：p50 只说明常态，
体感上的顿挫来自长尾（p99 与 max）。`runtime.high_perf=false` 是对照组。
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from hand_teleop import TeleopPipeline, load_config  # noqa: E402
from hand_teleop import winperf  # noqa: E402


def _pct(a, q):
    return float(np.percentile(a, q)) if a else 0.0


def run(cfg: dict, seconds: float, warm: int = 5) -> dict:
    pipe = TeleopPipeline(cfg)
    pipe.start()
    end = time.time() + seconds
    steps, lats, gaps = [], [], []
    last_ts = None
    n = 0
    try:
        while time.time() < end:
            t0 = time.perf_counter()
            step = pipe.step(draw=True)
            dt = (time.perf_counter() - t0) * 1000.0
            if step is None:
                continue
            n += 1
            now = time.time()
            if last_ts is not None:
                gaps.append((now - last_ts) * 1000.0)
            last_ts = now
            if n > warm:
                steps.append(dt)
                lats.append(max(0.0, (now - float(step.read_ts)) * 1000.0))
    finally:
        try:
            pipe.close()
        except Exception:
            pass
    return {"step": steps, "lat": lats, "gap": gaps}


def report(tag: str, r: dict) -> None:
    st, la, gp = r["step"], r["lat"], r["gap"]
    if not st:
        print(f"[{tag}] 无样本")
        return
    print(f"[{tag}] n={len(st)}  step p50={_pct(st,50):5.1f} p90={_pct(st,90):5.1f} "
          f"p99={_pct(st,99):5.1f} max={max(st):5.1f} ms  |  "
          f"fps={1000/statistics.median(st):4.1f}")
    gp99 = _pct(gp, 99)
    gmax = max(gp) if gp else 0.0
    print(f"{' ' * len(tag)}   lat  p50={_pct(la,50):5.1f} p90={_pct(la,90):5.1f} "
          f"p99={_pct(la,99):5.1f} max={max(la):5.1f} ms  |  "
          f"帧间隔 p99={gp99:5.1f} max={gmax:5.1f} ms")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--runtime", choices=["on", "off", "cfg"], default="cfg",
                    help="on=强制开启, off=强制关闭(对照组), cfg=按 config.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    base = load_config(args.config)
    base.setdefault("runtime", {})
    if args.runtime != "cfg":
        base["runtime"]["high_perf"] = (args.runtime == "on")
        base["runtime"]["bind_pcores"] = (args.runtime == "on")

    tag = args.label or f"runtime={args.runtime}"
    print(f"[{tag}] appy -> {winperf.apply(base)}")
    report(tag, run(base, args.seconds, warm=int(base.get("camera", {}).get("warmup_frames", 5)) + 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
