# -*- coding: utf-8 -*-
r"""
深度质量诊断（真机）
====================

    python tools\depth_quality.py --frames 90 --laser 1
    python tools\depth_quality.py --frames 90 --laser 0

分别跑一次，比较：
  * 非零深度占比（整个画面 / 中央 ROI）
  * 逐像素时间噪声 std / MAD（同一像素在 N 帧内的抖动）
  * 0.2–1.5 m 工作距离内的有效占比

激光开关会影响皮肤、白墙这类弱纹理表面的深度，是"手势不稳"的首要怀疑对象。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hand_teleop import load_config            # noqa: E402
from hand_teleop.camera import Gemini2Camera  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--laser", type=int, default=None, help="1=开 0=关；缺省用 config")
    ap.add_argument("--energy", type=int, default=None)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.laser is not None:
        cfg["camera"]["laser"]["enabled"] = bool(args.laser)
    if args.energy is not None:
        cfg["camera"]["laser"]["energy_level"] = int(args.energy)

    cam = Gemini2Camera(cfg)
    info = cam.start()
    print("相机:", info.get("color"), info.get("depth"), "| laser:", info.get("laser"))

    depths = []
    for _ in range(args.frames):
        fr = cam.read()
        if fr is None or fr.depth_m is None:
            continue
        depths.append(fr.depth_m.astype(np.float32))
    cam.close()
    if not depths:
        print("[FAIL] 一帧深度都没拿到")
        return 1

    arr = np.stack(depths)
    good = (arr > 0.2) & (arr < 1.5)
    h, w = arr.shape[1:]
    roi = good[:, h // 4:h * 3 // 4, w // 4:w * 3 // 4]

    print(f"frames={arr.shape[0]}  尺寸={w}x{h}")
    print(f"全图 0.2–1.5 m 有效占比 : {good.mean():.3f}")
    print(f"中央 ROI 有效占比        : {roi.mean():.3f}")

    allv = good.all(axis=0)
    if allv.any():
        d = arr[:, allv]
        std = d.std(axis=0)
        mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0)
        print(f"全程有效像素占比        : {allv.mean():.3f}")
        print(f"时间噪声 std  中位/95分 : {np.median(std)*1000:.2f} / {np.percentile(std,95)*1000:.2f} mm")
        print(f"时间噪声 MAD  中位/95分 : {np.median(mad)*1000:.2f} / {np.percentile(mad,95)*1000:.2f} mm")
        print(f"深度中位                : {np.median(d)*1000:.0f} mm")
    else:
        print("没有全程有效的像素（深度太不稳定）")

    # 边缘（手轮廓）位置的缺口比例：用梯度大的区域近似
    gx = np.abs(np.diff(good[-1].astype(np.uint8), axis=1)).mean()
    print(f"末帧有效/无效边界像素占比: {gx:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
