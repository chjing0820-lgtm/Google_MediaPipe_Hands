# -*- coding: utf-8 -*-
r"""
手势判据对比图（2D 旧判据 vs 3D 新判据）
=========================================

用真实手照片跑 MediaPipe，再按平面深度（0.60 m）解算，
把"旧 2D 伸指数"与"新 3D 几何判定"并排画在同一张图上。

    python tools\compare_gesture_2d_3d.py

输出：Log\gesture_2d_vs_3d.jpg
"""

from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hand_teleop import HandTeleopSolver, load_config
from hand_teleop.detector import MediaPipeHandDetector
from hand_teleop.gesture import _heuristic_probs
from hand_teleop.types import Intrinsics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
        (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
        (18, 19), (19, 20), (0, 17)]
SAMPLES = [("Log/hand_bench.jpg", "Open palm (5 fingers)"),
           ("Log/bench_peace.jpg", "Peace sign (2 fingers)"),
           ("Log/bench_point.jpg", "Index pointing (1 finger)"),
           ("Log/bench_thumb.jpg", "Thumbs up (1 finger)"),
           ("Log/bench_fist.jpg", "Fist (folded)")]


def letterbox(path: str) -> np.ndarray:
    img = cv2.imread(os.path.join(ROOT, path))
    h, w = img.shape[:2]
    s = 440.0 / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    frame = np.full((480, 640, 3), 255, np.uint8)
    y0, x0 = (480 - img.shape[0]) // 2, (640 - img.shape[1]) // 2
    frame[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return frame


def panel(cfg, intr, path: str, label: str):
    # 每个样本独立 detector + solver：VIDEO 模式会跨帧跟踪，混着跑会把上一张的判定带过来；
    # 不 close() 是为了避开 MediaPipe 退出时的联网上报（进程用 os._exit 结束）。
    det = MediaPipeHandDetector(cfg, base_dir=ROOT)
    solver = HandTeleopSolver(cfg)
    frame = letterbox(path)
    lm = det.detect(frame, time.time())
    if lm is None:
        print(f"[skip] {path} 未检测到手")
        return None
    pts = lm.points_px
    for a, b in CONN:
        cv2.line(frame, tuple(np.int32(pts[a])), tuple(np.int32(pts[b])), (0, 200, 255), 2)
    for q in pts:
        cv2.circle(frame, tuple(np.int32(q)), 4, (60, 220, 60), -1)

    depth = np.zeros((480, 640), np.float32)
    for k in range(21):
        u, v = int(round(pts[k, 0])), int(round(pts[k, 1]))
        depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = 0.60

    res = solver.solve(depth, pts, intr, None)
    old = _heuristic_probs(pts)[0]
    new = res.payload["gesture"]
    cv2.rectangle(frame, (0, 0), (640, 66), (0, 0, 0), -1)
    cv2.putText(frame, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"2D(old): {old}", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (120, 180, 255), 1)
    cv2.putText(frame, f"3D(new): {new}", (270, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (80, 255, 120), 2)
    print(f"{label:26s} 2D={old:<8s} 3D={new:<9s} status={res.payload['status']} "
          f"valid={res.payload['valid_landmark_count']}")
    return cv2.resize(frame, (480, 480))


def main() -> int:
    cfg = load_config(os.path.join(ROOT, "config.json"))
    intr = Intrinsics(fx=517.90, fy=517.76, cx=322.31, cy=241.84, width=640, height=480)
    panels = [p for p in (panel(cfg, intr, path, label) for path, label in SAMPLES)
              if p is not None]
    if not panels:
        print("没有可用样本")
        return 1
    out = np.hstack(panels)
    path = os.path.join(ROOT, "Log", "gesture_2d_vs_3d.jpg")
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("写出", path)
    return 0


if __name__ == "__main__":
    os._exit(main())
