# -*- coding: utf-8 -*-
"""
步骤 1：关键点深度查询
=====================

深度图已由 Gemini 2 硬件 D2C 对齐到彩色图，可直接用 (u, v) 取像素。

规则（与规范一致）：
* 只在 5×5 邻域内取值，邻域内"有效"定义为：非 0、有限、且落在 [z_min, z_max]
  （默认 0.2–1.5 m，这是灵巧手遥操作的工作距离）。
* 取有效值的**中位数**（抗飞点、抗边缘混深度）。
* 有效像素数 < 8 → 该关键点 invalid，Z = None。

这里不做任何坐标变换、不做插值、不做软件对齐。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def sample_depth_median(
    depth_m: np.ndarray,
    u: float,
    v: float,
    radius: int = 2,
    min_valid_pixels: int = 8,
    z_min: float = 0.2,
    z_max: float = 1.5,
) -> Tuple[Optional[float], int]:
    """返回 (Z 中位数 或 None, 邻域有效像素数)。"""
    if depth_m is None or depth_m.size == 0:
        return None, 0

    # 关键点坐标可能是 NaN / inf（检测器漏点、手工置 NaN、图元陈旧）。
    # int(round(nan)) 会直接抛 ValueError 把整帧带走，这里必须先挡掉。
    if not (np.isfinite(u) and np.isfinite(v)):
        return None, 0

    h, w = depth_m.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    if not (0 <= ui < w and 0 <= vi < h):
        return None, 0

    u0, u1 = max(0, ui - radius), min(w, ui + radius + 1)
    v0, v1 = max(0, vi - radius), min(h, vi + radius + 1)
    patch = depth_m[v0:v1, u0:u1]

    with np.errstate(invalid="ignore"):
        valid = patch[np.isfinite(patch) & (patch > 0.0)
                      & (patch >= z_min) & (patch <= z_max)]

    if valid.size < min_valid_pixels:
        return None, int(valid.size)
    return float(np.median(valid)), int(valid.size)


def sample_all_landmarks(
    depth_m: np.ndarray,
    points_px: np.ndarray,
    radius: int = 2,
    min_valid_pixels: int = 8,
    z_min: float = 0.2,
    z_max: float = 1.5,
):
    """对 21 个点逐个查询，返回 (Z 数组(nan 表示 invalid), 邻域有效数数组)。"""
    n = len(points_px)
    z = np.full(n, np.nan, dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)
    for k in range(n):
        zk, cnt = sample_depth_median(depth_m, points_px[k][0], points_px[k][1],
                                      radius, min_valid_pixels, z_min, z_max)
        counts[k] = cnt
        if zk is not None:
            z[k] = zk
    return z, counts
