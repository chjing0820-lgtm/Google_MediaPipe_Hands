# -*- coding: utf-8 -*-
"""GUI 性能探针：分别统计 worker 端（采集/推理/求解）与主线程（渲染/JSON）耗时。

用法：
    .venv\\Scripts\\python.exe tools\\gui_perf.py --seconds 12
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import tkinter as tk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gui_app  # noqa: E402
from hand_teleop.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--source", choices=["camera", "synthetic"], default="camera")
    ap.add_argument("--preview-max", type=int, default=0, help="覆盖预览最大边长")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["source"]["type"] = args.source

    samples = {"step_ms": [], "render_ms": [], "json_ms": [], "poll_gap_ms": []}

    root = tk.Tk()
    app = gui_app.App(root, cfg)
    if args.preview_max:
        app._preview_max = args.preview_max

    orig_step = None
    orig_render = app._refresh_view
    orig_update = app._update_step

    def timed_render(step=None):
        t = time.perf_counter()
        orig_render(step)
        samples["render_ms"].append((time.perf_counter() - t) * 1000)

    def timed_update(step):
        t = time.perf_counter()
        orig_update(step)
        samples["json_ms"].append((time.perf_counter() - t) * 1000)

    app._refresh_view = timed_render
    app._update_step = timed_update

    # worker 端：包一层 pipeline.step
    def hook_worker():
        while app.worker is None or getattr(app.worker, "pipeline", None) is None:
            if app.worker is not None and app.worker.error:
                return
            time.sleep(0.05)
            if time.time() - t0 > 6:
                print(f"[hook] 未拿到 pipeline；worker.error={getattr(app.worker, 'error', '') if app.worker else 'no worker'}",
                      file=sys.stderr)
                return
        pipe = app.worker.pipeline
        orig = pipe.step

        def stepped():
            t = time.perf_counter()
            s = orig()
            samples["step_ms"].append((time.perf_counter() - t) * 1000)
            return s

        pipe.step = stepped

    import threading
    t0 = time.time()
    threading.Thread(target=hook_worker, daemon=True).start()

    def tick():
        samples["poll_gap_ms"].append(time.perf_counter())
        root.after(50, tick)

    def stop():
        root.destroy()

    root.after(300, app.start)
    root.after(500, tick)
    root.after(int(args.seconds * 1000), stop)
    root.mainloop()

    def stat(key):
        v = samples[key]
        if not v:
            return "n=0"
        return (f"n={len(v)} 中位={statistics.median(v):.1f}ms "
                f"p90={sorted(v)[int(len(v) * 0.9)]:.1f}ms max={max(v):.1f}ms")

    gaps = samples["poll_gap_ms"]
    if len(gaps) > 1:
        d = [(gaps[i + 1] - gaps[i]) * 1000 for i in range(len(gaps) - 1)]
        print(f"[poll 间隔] 中位={statistics.median(d):.1f}ms max={max(d):.1f}ms")
    print("[pipeline.step]", stat("step_ms"))
    print("[_update_step ]", stat("json_ms"))
    print("[_refresh_view]", stat("render_ms"))
    w = app.worker
    if w is not None:
        print(f"[worker] error={w.error!r} info={w.info.get('color') if isinstance(w.info, dict) else w.info}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
