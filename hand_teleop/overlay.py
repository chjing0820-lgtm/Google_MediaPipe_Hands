# -*- coding: utf-8 -*-
"""
可视化叠加
==========

画 21 关键点（绿 = 深度有效 / 红 = invalid）、骨链、指令手指角度、
腕部位姿与状态。OpenCV 的 Hershey 字体不支持中文，界面文字统一用英文缩写。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .types import LandmarkResult

HAND_BONES = ((0, 1), (1, 2), (2, 3), (3, 4),
              (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20),
              (0, 17))

FINGER_COLORS = {"thumb": (60, 200, 255), "index": (120, 255, 120),
                 "middle": (255, 200, 120), "ring": (220, 160, 255),
                 "pinky": (160, 255, 255)}
CHAIN_IDX = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
             "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def draw_overlay(img: np.ndarray, landmarks: Optional[LandmarkResult], payload: dict,
                 diag: dict, fps: float = 0.0) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    valid_flags = None
    repaired = set()
    if diag and diag.get("points"):
        valid_flags = [p["z"] is not None for p in diag["points"]]
        for i, p in enumerate(diag["points"]):
            s = str(p.get("src") or "exact")
            if s not in ("exact", "5x5"):
                repaired.add(i)

    if landmarks is not None:
        src_pts = np.asarray(landmarks.points_px, dtype=np.float32)[:, :2]
        finite = np.isfinite(src_pts).all(axis=1)
        pts = np.where(finite[:, None], np.round(np.nan_to_num(src_pts)),
                       np.zeros_like(src_pts)).astype(np.int32)
        for a, b in HAND_BONES:
            if not (finite[a] and finite[b]):
                continue
            cv2.line(out, tuple(pts[a]), tuple(pts[b]), (90, 90, 90), 2)
        for name, idx in CHAIN_IDX.items():
            col = FINGER_COLORS[name]
            for a, b in zip(idx[:-1], idx[1:]):
                if not (finite[a] and finite[b]):
                    continue
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), col, 3)
        for k in range(21):
            if not finite[k]:
                continue
            ok = True if valid_flags is None else bool(valid_flags[k])
            if ok and k in repaired:
                col = (255, 220, 0)          # 青色 = 边缘修复后取到的深度
            else:
                col = (0, 220, 0) if ok else (0, 0, 255)
            cv2.circle(out, tuple(pts[k]), 4, col, -1)
            if not ok:
                cv2.circle(out, tuple(pts[k]), 8, (0, 0, 255), 1)
        cv2.circle(out, tuple(pts[0]), 9, (255, 255, 255), 2)

    # ---- 左上角状态 ----
    hp = payload.get("hand_pose") or {}
    pose_cls = str(hp.get("class", "unknown"))
    pose_conf = float(hp.get("confidence", 0.0) or 0.0)
    lines = [
        f"pose: {pose_cls} ({pose_conf:.2f})   gesture: {payload.get('gesture')}",
        f"status: {payload.get('status')}   valid pts: {payload.get('valid_landmark_count')}/21   fps: {fps:.1f}",
    ]
    tail = []
    if (diag or {}).get("landmark_age_ms") is not None:
        tail.append(f"lm {float(diag['landmark_age_ms']):.0f}ms")
    if repaired:
        tail.append(f"repair {len(repaired)}")
    if tail:
        lines.append("   ".join(tail))
    pos = payload.get("wrist_pose", {}).get("position") or {}
    if pos.get("x") is not None:
        lines.append(f"wrist xyz: {pos['x']:+.3f} {pos['y']:+.3f} {pos['z']:.3f} m")
    else:
        lines.append("wrist xyz: null")
    intr = (diag or {}).get("intrinsics") or {}
    if intr:
        lines.append(f"fx={intr['fx']:.1f} fy={intr['fy']:.1f} "
                     f"cx={intr['cx']:.1f} cy={intr['cy']:.1f}")

    for i, s in enumerate(lines):
        y = 24 + i * 22
        cv2.putText(out, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

    # ---- 右下角手指角度 ----
    fa = payload.get("finger_angles") or {}
    ang_lines = []
    for name in ("thumb", "index", "middle", "ring", "pinky"):
        a = fa.get(name)
        if not a:
            ang_lines.append(f"{name:<6} --")
        else:
            parts = []
            for j in ("mcp", "pip", "dip"):
                v = a.get(j)
                parts.append("  -  " if v is None else f"{v:5.1f}")
            ang_lines.append(f"{name:<6} " + " ".join(parts))
    for i, s in enumerate(ang_lines):
        y = h - 16 - (len(ang_lines) - 1 - i) * 20
        cv2.putText(out, s, (w - 200, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, s, (w - 200, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)

    if payload.get("status") != "ok":
        msg = "NO VALID CONTROL OUTPUT" if payload.get("status") == "insufficient_depth" else "GESTURE UNKNOWN"
        cv2.putText(out, msg, (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, msg, (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 1, cv2.LINE_AA)
    return out


def draw_depth_preview(depth_m: np.ndarray, z_min: float = 0.2, z_max: float = 1.5) -> np.ndarray:
    d = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
    m = (d > 0) & (d >= z_min) & (d <= z_max)
    norm = np.zeros_like(d, dtype=np.float32)
    if m.any():
        norm[m] = 255.0 - (d[m] - z_min) / max(z_max - z_min, 1e-3) * 255.0
    img = cv2.applyColorMap(np.clip(norm, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[~m] = (20, 20, 20)
    return img
