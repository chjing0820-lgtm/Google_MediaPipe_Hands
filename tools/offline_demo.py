# -*- coding: utf-8 -*-
r"""
离线演示（不需要相机）
======================

    python tools\offline_demo.py

用合成手验证"深度→3D→关节角→腕部位姿→JSON"整条链路，并把叠加图存到 Log/。
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hand_teleop import (HandTeleopSolver, SyntheticHandSource, all_finger_angles,  # noqa: E402
                         load_config, validate_payload)
from hand_teleop.overlay import draw_overlay, draw_depth_preview  # noqa: E402


def main():
    cfg = load_config(os.path.join(ROOT, "config.json"))
    cfg["source"]["type"] = "synthetic"
    src = SyntheticHandSource(cfg)
    solver = HandTeleopSolver(cfg)
    out_dir = os.path.join(ROOT, "Log")
    os.makedirs(out_dir, exist_ok=True)

    for phase, gesture in ((0.0, "5_finger"), (1.1, "3_finger"), (2.3, "unknown")):
        frame, lms = src.render(phase)
        res = solver.solve(frame.depth_m, lms.points_px, frame.intrinsics, gesture)
        payload = res.payload
        errs = validate_payload(payload)
        print(f"\n=== phase={phase}s  gesture={gesture}  status={payload['status']}  "
              f"valid={payload['valid_landmark_count']}/21  schema={'OK' if not errs else errs} ===")
        print(json.dumps(payload, ensure_ascii=False, indent=2))

        ann = draw_overlay(frame.color_bgr, lms, payload, res.diag)
        cv2.imwrite(os.path.join(out_dir, f"offline_{gesture}_{phase:.1f}s.jpg"), ann)
        cv2.imwrite(os.path.join(out_dir, f"offline_depth_{gesture}_{phase:.1f}s.jpg"),
                    draw_depth_preview(frame.depth_m, cfg["depth"]["z_min"], cfg["depth"]["z_max"]))

        if gesture != "unknown":
            gt = src.last_gt
            gt_ang = all_finger_angles(gt)
            est3d = np.array([p["xyz"] for p in res.diag["points"]], dtype=float)
            print("真值 vs 解算（角度 deg）:")
            for name in ("thumb", "index", "middle", "ring", "pinky"):
                got, want = payload["finger_angles"][name], gt_ang[name]
                if got is None:
                    print(f"  {name:<7} 未输出（手势门控）")
                    continue
                print(f"  {name:<7} " + "  ".join(
                    f"{j}: {got[j]:5.1f} / {want[j]:5.1f}" for j in ("mcp", "pip", "dip")))
            print(f"  3D 最大误差：{np.linalg.norm(est3d - gt, axis=1).max() * 1000:.2f} mm")

    print(f"\n图片已写入：{out_dir}")


if __name__ == "__main__":
    main()
