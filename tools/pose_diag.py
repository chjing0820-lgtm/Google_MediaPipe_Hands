# -*- coding: utf-8 -*-
"""手势错判诊断台：合成指定姿势 + 模拟"指缝采到背景深度"，对比判定是否翻车。

用法：
    .venv\\Scripts\\python.exe tools\\pose_diag.py
    .venv\\Scripts\\python.exe tools\\pose_diag.py --bg 0.12 --poses yeah,fist,index_up

为什么需要它：真机 Gemini 2 在蜷曲/遮挡的指缝处，5×5 邻域里没有手指像素，
中值会取到后面的背景（手 0.60 m、背景 0.72 m）。这会把 TIP 的 Z 拉远 10 cm 以上，
3D 判据里的 reach（|TIP-腕|/|MCP-腕|）随之虚高，蜷曲手指被误判成"伸直"，
于是 yeah→three_fingers、握拳→thumbs_up、食指→gun、OK→open_palm。
本脚本就是把这个工况显式造出来，量化"改之前 / 改之后"的判定差异。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand_teleop import HandTeleopSolver            # noqa: E402
from hand_teleop.config import load_config          # noqa: E402
from hand_teleop.synthetic import build_hand        # noqa: E402
from hand_teleop.handpose import classify_handpose  # noqa: E402

FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# curl_bias 是"乘到最大弯曲角"的系数：0.06 ≈ 伸直，1.0 ≈ 完全蜷曲
POSES = {
    "open_palm": {},
    "fist": {},
    "yeah": {"index": 0.06, "middle": 0.06},
    "index_up": {"index": 0.06},
    "ok_like": {"index": 0.55, "thumb": 0.25},
    "half": {},          # 半弯曲（合成源的默认姿态，用来对照改动前后的连续性）
    "ok": {"index": 0.60, "thumb": 0.30, "middle": 0.06, "ring": 0.06, "pinky": 0.06},
}
CURL = {"open_palm": 0.05, "fist": 1.0, "yeah": 1.0, "index_up": 1.0,
        "ok_like": 1.0, "half": 0.5, "ok": 1.0}


def render(pose: str, bg_extra: float, width: int = 640, height: int = 480,
           dist: float = 0.60, seed: int = 7):
    """返回 (depth_m, uv, intr, truth)。bg_extra>0 时把"蜷曲指"的 dip/tip 邻域写成背景深度。"""
    hand = build_hand(CURL[pose], POSES[pose])
    if pose == "ok":
        # 拇指尖捏到食指尖（合成模型无法直接表达对捏，这里手工把第 4 点拉过去）
        hand[4] = hand[8] + np.array([0.004, 0.004, 0.002])
    pts3d = hand + np.array([0.010, -0.030, dist])
    fx = fy = 600.0
    cx, cy = width / 2.0, height / 2.0
    uv = np.empty((21, 2), dtype=np.float64)
    uv[:, 0] = fx * pts3d[:, 0] / pts3d[:, 2] + cx
    uv[:, 1] = fy * pts3d[:, 1] / pts3d[:, 2] + cy

    rng = np.random.default_rng(seed)
    base = float(np.median(pts3d[:, 2]))
    depth = np.full((height, width), base + 0.06, dtype=np.float32)   # 背景比手远 6 cm
    for k in range(21):
        ui, vi = int(round(uv[k, 0])), int(round(uv[k, 1]))
        if not (2 <= ui < width - 2 and 2 <= vi < height - 2):
            continue
        z = float(pts3d[k, 2]) + rng.normal(0.0, 0.001)
        depth[vi - 2:vi + 3, ui - 2:ui + 3] = np.float32(z)

    if bg_extra > 0:
        # 蜷曲的手指：指尖埋在掌心后方/指缝里，邻域里几乎没有手指像素 → 采到背景
        for name, (mcp, pip, dip, tip) in FINGER_CHAINS.items():
            if POSES[pose].get(name, 1.0) >= 0.9:
                for k in (dip, tip):
                    ui, vi = int(round(uv[k, 0])), int(round(uv[k, 1]))
                    if 2 <= ui < width - 2 and 2 <= vi < height - 2:
                        depth[vi - 2:vi + 3, ui - 2:ui + 3] = np.float32(base + bg_extra)
    return depth, uv.astype(np.float32), (fx, fy, cx, cy, width, height), pts3d, hand


def run(pose: str, bg_extra: float, cfg: dict, dist: float = 0.60) -> dict:
    from hand_teleop.types import CameraFrame, Intrinsics, LandmarkResult
    depth, uv, intr, *_ = render(pose, bg_extra, dist=dist)
    I = Intrinsics(fx=intr[0], fy=intr[1], cx=intr[2], cy=intr[3],
                   width=intr[4], height=intr[5])
    frame = CameraFrame(color_bgr=np.zeros((intr[5], intr[4], 3), np.uint8),
                        depth_m=depth, intrinsics=I, timestamp_s=0.0, seq=1, hw_aligned=True)
    solver = HandTeleopSolver(cfg)
    r = solver.solve(frame.depth_m, uv, frame.intrinsics, None)
    p = r.payload
    hp = p.get("hand_pose") or {}
    det = (r.diag or {}).get("gesture_detail") or {}
    ext = [n for n in FINGER_CHAINS if det.get(n) and det[n]["extended"]]
    if not ext:
        ext = list(p.get("fingers") or [])
    fa = p.get("finger_angles") or {}
    ang_ok = sum(1 for n in FINGER_CHAINS
                 if (fa.get(n) or {}) and all(fa[n].get(j) is not None for j in ("mcp", "pip", "dip")))
    return {"gesture": p.get("gesture"), "pose": hp.get("class"),
            "conf": hp.get("confidence"),
            "ext": "/".join(ext), "ang_fingers": ang_ok,
            "detail": det, "valid": p.get("valid_points"), "diag": r.diag}


EXPECT = {   # 姿势 → 应得的语义类别（判对的标准）
    "open_palm": "open_palm", "fist": "fist", "yeah": "victory",
    "index_up": "pointing", "ok_like": "fist",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", type=str, default="yeah,fist,index_up,open_palm")
    ap.add_argument("--bg", type=float, nargs="+", default=[0.0, 0.12])
    ap.add_argument("--dist", type=float, default=0.60)
    ap.add_argument("--ik", choices=["on", "off"], default=None)
    ap.add_argument("--compare", action="store_true", help="交叉校验 2D 开/关 对照")
    args = ap.parse_args()

    base = load_config(None)
    base["source"]["type"] = "synthetic"
    base["depth"]["temporal_window"] = 0
    base["landmark_filter"]["enabled"] = False
    if args.ik:
        base["solver"]["ik_refine"] = args.ik == "on"

    poses = [p.strip() for p in args.poses.split(",") if p.strip()]
    modes = [(None, base)]
    if args.compare:
        modes = []
        for cross in (False, True):
            import copy
            c = copy.deepcopy(base)
            c["gesture3d"]["cross_2d"] = cross
            modes.append((cross, c))

    print(f"{'姿势':<10} {'背景':>5}  " + "  ".join(
        f"{('2D交叉=' + ('on' if m[0] else 'off')) if args.compare else '判定':<22}" for m in modes))
    wrong = {m[0]: 0 for m in modes}
    for pose in poses:
        for bg in args.bg:
            row = []
            for key, cfg in modes:
                out = run(pose, bg, cfg, dist=args.dist)
                ok = EXPECT.get(pose, "").replace("_", "") in str(out["pose"]).replace("_", "")
                row.append(f"{str(out['pose']):<16}{'OK' if ok else 'XX':>2} {out['conf'] or 0:.2f}  ")
                if bg > 0 and not ok:
                    wrong[key] += 1
            print(f"{pose:<10} {bg:>5.2f}  " + "  ".join(row))
    if args.compare:
        print(f"\n背景污染下判错：2D交叉 off = {wrong[False]} 例，on = {wrong[True]} 例")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
