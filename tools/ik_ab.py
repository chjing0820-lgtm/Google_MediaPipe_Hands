# -*- coding: utf-8 -*-
"""ik_refine A/B 基准：合成手 + 注入深度噪声，比较关节角误差与抖动。

用法：
    .venv\\Scripts\\python.exe tools\\ik_ab.py
    .venv\\Scripts\\python.exe tools\\ik_ab.py --sigma 3 5 8 --frames 30
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand_teleop import HandTeleopSolver  # noqa: E402
from hand_teleop.config import load_config  # noqa: E402
from hand_teleop.synthetic import SyntheticHandSource  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = ("mcp", "pip", "dip")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.0, 2.0, 5.0, 8.0, 12.0])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    base = load_config(None)
    base["source"]["type"] = "synthetic"
    base["depth"]["temporal_window"] = 0
    base["landmark_filter"]["enabled"] = False
    src = SyntheticHandSource(base)
    frame, lms = src.render(0.0)

    ref_cfg = copy.deepcopy(base)
    ref_cfg["solver"]["ik_refine"] = False
    ref = HandTeleopSolver(ref_cfg).solve(frame.depth_m, lms.points_px, frame.intrinsics, "5_finger")
    ref_ang = ref.payload["finger_angles"]

    print(f"{'噪声':>6} {'IK':>4} {'平均角误差':>10} {'middle pip 抖动':>14} {'生效指头':>8}")
    for sigma in args.sigma:
        for use_ik in (False, True):
            c = copy.deepcopy(base)
            c["solver"]["ik_refine"] = use_ik
            solver = HandTeleopSolver(c)
            rng = np.random.default_rng(args.seed)
            errs, ser, ikn = [], [], []
            for _ in range(args.frames):
                d = frame.depth_m + (rng.normal(0.0, sigma / 1000.0, frame.depth_m.shape).astype(np.float32)
                                     * (frame.depth_m > 0.0))
                r = solver.solve(d, lms.points_px, frame.intrinsics, "5_finger")
                ang = r.payload["finger_angles"]
                ikn.append(r.diag.get("ik_refined", 0))
                for f in FINGERS:
                    for j in JOINTS:
                        a, b = ang[f][j], ref_ang[f][j]
                        if a is not None and b is not None:
                            errs.append(abs(a - b))
                v = ang["middle"]["pip"]
                ser.append(np.nan if v is None else v)
            ser = np.array(ser, dtype=float)
            print(f"{sigma:>4.0f}mm {'on' if use_ik else 'off':>4} {np.mean(errs):>9.2f}° "
                  f"{np.nanstd(ser):>13.2f}° {np.mean(ikn):>7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
