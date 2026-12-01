# -*- coding: utf-8 -*-
r"""
手势稳定性实测（真机，需要把手放在镜头前）
==========================================

    python tools\stability_test.py --seconds 15
    python tools\stability_test.py --seconds 15 --laser 0      # A/B 关激光
    python tools\stability_test.py --seconds 15 --gesture ok   # 固定手型比对

流程：按提示保持某个手型，程序逐帧记录 gesture / hand_pose / 置信度 / 有效点数 /
深度来源，结束后打印：

  * 有效帧率、有效点分布
  * 手势切换次数、最长稳定时长（核心指标：越小越稳）
  * 同一手型下关节角的时间抖动（std）
  * 指尖外推 / 边缘修复的触发比例

结果同时写 `Log\stability_<时间戳>.jsonl`，可以对比不同配置。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hand_teleop import load_config                    # noqa: E402
from hand_teleop.pipeline import TeleopPipeline        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--laser", type=int, default=None, help="1=开 0=关，缺省用 config")
    ap.add_argument("--gesture", default="", help="提示语，例如 ok / fist / 5_finger")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--ik", choices=["on", "off"], default=None,
                    help="深度约束关节角求解 A/B（缺省用 config.json）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.laser is not None:
        cfg["camera"]["laser"]["enabled"] = bool(args.laser)
    if args.ik:
        cfg.setdefault("solver", {})["ik_refine"] = (args.ik == "on")
    cfg["source"]["type"] = "camera"

    pipe = TeleopPipeline(cfg, source="camera")
    info = pipe.start()
    print("相机:", info.get("color"), "| laser:", info.get("laser"))
    if args.gesture:
        print(f"请把手放进画面并保持「{args.gesture}」手势，{args.seconds:.0f} 秒…")
    else:
        print(f"请把手放进画面，{args.seconds:.0f} 秒内做几种常见手势…")

    rows = []
    t_end = time.time() + args.seconds
    try:
        while time.time() < t_end:
            step = pipe.step()
            if step is None:
                continue
            p = step.result.payload
            d = step.result.diag
            if not p:
                continue
            rows.append({
                "t": round(step.frame.timestamp_s, 3),
                "fps": round(step.fps, 1),
                "valid": p.get("valid_landmark_count"),
                "gesture": p.get("gesture"),
                "pose": (p.get("hand_pose") or {}).get("class"),
                "pose_conf": (p.get("hand_pose") or {}).get("confidence"),
                "pose_src": (p.get("hand_pose") or {}).get("source"),
                "status": p.get("status"),
                "temporal": d.get("depth_temporal"),
                "extrap": d.get("tip_extrapolated"),
                "relaxed": d.get("relaxed_points"),
                "quality_ok": d.get("depth_quality_ok"),
                "angles": p.get("finger_angles"),
            })
    finally:
        pipe.close()

    if not rows:
        print("[FAIL] 没有采集到帧（相机没起来？）")
        return 1

    ts = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(ROOT, "Log", f"stability_{ts}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = [r for r in rows if r["status"] == "ok"]
    print(f"\n采集 {len(rows)} 帧，status=ok {len(ok)} 帧（{len(ok)/len(rows):.0%}），"
          f"平均 {np.mean([r['fps'] for r in rows]):.1f} fps")

    valid = np.array([r["valid"] or 0 for r in rows])
    print(f"有效关键点: 中位 {np.median(valid):.0f} | <16 的帧占 "
          f"{np.mean(valid < 16):.0%} | 21 点帧占 {np.mean(valid == 21):.0%}")
    print(f"指尖外推触发帧占 {np.mean([(r['extrap'] or 0) > 0 for r in rows]):.0%}，"
          f"边缘修复帧占 {np.mean([(r['relaxed'] or 0) > 0 for r in rows]):.0%}")

    # 手势切换：只看 ok 且 valid==21 的帧，统计同一类别连续段
    seq = [r["pose"] for r in rows if r["status"] == "ok"]
    if seq:
        switches, run, longest, cur = 0, 1, 1, seq[0]
        for s in seq[1:]:
            if s == cur:
                run += 1
            else:
                switches += 1
                cur, run = s, 1
            longest = max(longest, run)
        print(f"\n手型序列（ok 帧）：{' -> '.join(sorted(set(seq)))}")
        print(f"切换次数 {switches} 次 / {len(seq)} 帧，最长稳定 {longest} 帧"
              f"（{(longest/30):.2f} s @30fps）")
        if len(seq):
            print(f"切换率 {switches/max(1,len(seq))*100:.1f}%  （<10% 视为稳定）")

    # 关节角抖动：只在 status=ok 且同一 pose 下统计 mcp
    if ok:
        for finger in ("index", "middle", "ring", "pinky", "thumb"):
            vals = [r["angles"][finger]["mcp"] for r in ok
                    if r["angles"] and r["angles"].get(finger)
                    and r["angles"][finger].get("mcp") is not None]
            if len(vals) > 5:
                print(f"{finger:<6} mcp 抖动 std={np.std(vals):5.2f}°  "
                      f"范围 {np.min(vals):.1f}–{np.max(vals):.1f}°")

    print(f"\n明细写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
