# -*- coding: utf-8 -*-
"""
关键点时序滤波（One-Euro Filter）
=================================

MediaPipe 的 21 点在静止手上仍会逐帧抖动 1–3 px，3D 反投影后就是毫米级跳动，
手指伸直/蜷曲的判据在阈值附近来回翻——这是"手势不稳"的主因之一。

一欧元滤波（Casiez 2012）比固定 EMA 好用的地方：低速时强平滑、快速移动时几乎不滞后。
每帧对 21 点独立滤波；位移过大（换手/甩手）时自动重置，避免拖影。
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


class _OneEuro:
    __slots__ = ("x_prev", "dx_prev", "t_prev")

    def __init__(self) -> None:
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def filter(self, x: np.ndarray, t: float, min_cutoff: float, beta: float,
               d_cutoff: float, min_dt: float, max_dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None or self.t_prev is None or x.shape != self.x_prev.shape:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x
        dt = float(t - self.t_prev)
        if not math.isfinite(dt) or dt <= 0.0:
            dt = min_dt
        dt = float(np.clip(dt, min_dt, max_dt))
        self.t_prev = t

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = min_cutoff + beta * float(np.mean(np.abs(dx_hat)))
        a = self._alpha(max(1e-3, cutoff), dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


class LandmarkFilter:
    """21 个关键点像素坐标的滤波；tv 过大时重置（换手、快速挥动）。"""

    def __init__(self, cfg: Optional[dict] = None) -> None:
        c = cfg or {}
        self.enabled = bool(c.get("enabled", True))
        self.min_cutoff = float(c.get("min_cutoff", 1.0))
        self.beta = float(c.get("beta", 0.5))
        self.d_cutoff = float(c.get("d_cutoff", 1.0))
        self.min_dt = float(c.get("min_dt_s", 1.0 / 60.0))
        self.max_dt = float(c.get("max_dt_s", 0.2))
        self.reset_jump_px = float(c.get("reset_jump_px", 60.0))
        self._f = [_OneEuro() for _ in range(21)]
        self._last_raw: Optional[np.ndarray] = None

    def reset(self) -> None:
        for f in self._f:
            f.reset()
        self._last_raw = None

    def apply(self, pts: np.ndarray, t: float) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        if not self.enabled or pts.shape[0] != 21:
            return pts
        if self._last_raw is not None and self._last_raw.shape == pts.shape:
            d = float(np.max(np.linalg.norm(pts - self._last_raw, axis=1)))
            if d > self.reset_jump_px:      # 手整体跳了 → 重新开始，别把旧位置拖进来
                self.reset()
        self._last_raw = pts.copy()
        out = np.empty_like(pts)
        for k in range(21):
            out[k] = self._f[k].filter(pts[k], t, self.min_cutoff, self.beta,
                                       self.d_cutoff, self.min_dt, self.max_dt)
        return out
