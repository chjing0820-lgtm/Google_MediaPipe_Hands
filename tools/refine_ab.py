# -*- coding: utf-8 -*-
"""
RTMPose 二次回归 A/B
====================

抓同一批相机帧，分别让「MediaPipe 原始」与「MediaPipe + RTMPose 回归」跑一遍，
比较两件事：

1. **抖动**：手不动时 21 点的帧间标准差（越小越好，直接决定手势阈值要不要一直调）
2. **耗时**：单帧检测（含 refine）的 p50 / p99

用法：

    .venv\\Scripts\\python.exe tools\\refine_ab.py --frames 40
    .venv\\Scripts\\python.exe tools\\refine_ab.py --frames 40 --image Log\\some.jpg

注意：手要尽量保持不动，否则测的是"手的运动"不是"算法的抖动"。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from hand_teleop import load_config  # noqa: E402
from hand_teleop.camera import Gemini2Camera  # noqa: E402
from hand_teleop.detector import MediaPipeHandDetector  # noqa: E402


def grab(cfg, n):
    cam = Gemini2Camera(cfg)
    cam.start()
    frames = []
    guard = 0
    while len(frames) < n and guard < n * 8:
        guard += 1
        f = cam.read()
        if f is not None:
            frames.append(f.color_bgr.copy())
    cam.close()
    return frames


def run(det, frames, tag, ts0=1000.0):
    pts_seq, dts, miss = [], [], 0
    for i, img in enumerate(frames):
        t0 = time.perf_counter()
        lm = det.detect(img, ts0 + i * 0.033)
        dts.append((time.perf_counter() - t0) * 1000.0)
        if lm is None or lm.points_px is None:
            miss += 1
            continue
        pts_seq.append(np.asarray(lm.points_px, dtype=np.float64))
    if not pts_seq:
        print(f"[{tag}] 未检出任何手，miss={miss}")
        return None
    arr = np.stack(pts_seq)                      # (N,21,2)
    jitter = np.nanstd(arr, axis=0)              # 每点的帧间标准差
    mean_jit = float(np.nanmean(jitter))
    t = np.array(dts)
    print(f"[{tag}] n={len(pts_seq)}/{len(frames)} miss={miss}  "
          f"每点抖动中位={np.nanmedian(jitter):.2f}px 均值={mean_jit:.2f}px  "
          f"耗时 p50={np.median(t):.1f} p99={np.percentile(t,99):.1f} ms")
    return {"jitter": jitter, "mean": mean_jit, "p50": float(np.median(t)),
            "p99": float(np.percentile(t, 99)), "pts": arr}


def draw(frame, pts, path, color, title):
    img = frame.copy()
    for i, (x, y) in enumerate(pts):
        if np.isnan(x):
            continue
        cv2.circle(img, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
        cv2.putText(img, str(i), (int(x) + 4, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, color, 1, cv2.LINE_AA)
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(path, img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--image", default=None, help="不给就用相机抓帧")
    ap.add_argument("--out", default=os.path.join(ROOT, "Log"))
    args = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, "config.json"))

    if args.image:
        img = cv2.imread(args.image)
        frames = [img] * args.frames
    else:
        print("[INFO] 抓帧，请把手举在镜头前并保持不动…")
        frames = grab(cfg, args.frames)
    if not frames:
        print("[ERR] 没抓到帧")
        return 1

    base = MediaPipeHandDetector(cfg, base_dir=ROOT)
    ref_cfg = dict(cfg)
    ref_cfg["pose_refine"] = dict(cfg.get("pose_refine") or {}, enabled=True)
    ref = MediaPipeHandDetector(ref_cfg, base_dir=ROOT)
    if ref.refine is None:
        print(f"[ERR] RTMPose 未启用：{ref.refine_info}")
        return 1
    print("[INFO] refine =", ref.refine_info)

    a = run(base, frames, "MediaPipe")
    b = run(ref, frames, "MediaPipe+RTMPose")
    if a and b:
        print(f"\n抖动均值 {a['mean']:.2f}px → {b['mean']:.2f}px "
              f"（{(1 - b['mean'] / max(a['mean'], 1e-6)) * 100:+.0f}%）")
        print(f"耗时 p50 {a['p50']:.1f} → {b['p50']:.1f} ms，"
              f"p99 {a['p99']:.1f} → {b['p99']:.1f} ms")
        os.makedirs(args.out, exist_ok=True)
        draw(frames[0], a["pts"][0], os.path.join(args.out, "refine_mp.png"), (0, 255, 0),
             "MediaPipe")
        draw(frames[0], b["pts"][0], os.path.join(args.out, "refine_rtm.png"), (0, 200, 255),
             f"MediaPipe+RTMPose ({ref.refine.providers[0]})")
        print(f"[OK] 对比图：{args.out}\\refine_mp.png / refine_rtm.png")
    base.close()
    ref.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
