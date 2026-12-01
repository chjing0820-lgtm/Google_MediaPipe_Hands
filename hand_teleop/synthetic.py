# -*- coding: utf-8 -*-
"""
合成数据源（无相机也能跑通全链路）
=================================

用参数化右手模型在 0.6 m 处生成：
* 21 个关键点的相机坐标（含弯曲、腕部小幅摆动）
* 由这 21 点投影得到的像素坐标
* 一张"关键点处深度精确"的合成深度图（5×5 邻域内写入真值 Z ± 1 mm 噪声）

因此 解算器 反投影回来的 3D 点应当与真值一致，关节角也应当与真值一致——
这也是 offline_demo / 单元测试的判据。合成深度图只用于验证数学链路，
真实部署必须用 Gemini 2 硬件对齐深度图。
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .types import CameraFrame, Intrinsics, LandmarkResult

# 各手指 (mcp→pip, pip→dip, dip→tip) 长度，单位 m
_PHALANX = {
    "index": (0.042, 0.025, 0.021),
    "middle": (0.046, 0.029, 0.022),
    "ring": (0.043, 0.027, 0.021),
    "pinky": (0.033, 0.020, 0.018),
}
_MCP = {
    "index": np.array([-0.030, 0.086, 0.0]),
    "middle": np.array([-0.005, 0.092, 0.0]),
    "ring": np.array([0.019, 0.084, 0.0]),
    "pinky": np.array([0.038, 0.068, 0.0]),
}
# 最大弯曲角（度）：MCP / PIP / DIP
_MAX_CURL = {"index": (80, 100, 65), "middle": (82, 102, 66),
             "ring": (78, 98, 64), "pinky": (75, 95, 60)}
_WRIST = np.array([0.0, 0.0, 0.0])
_THUMB_BASE = np.array([-0.026, 0.020, 0.004])
_THUMB_DIR = np.array([-0.034, 0.030, 0.014])
_THUMB_LEN = (0.038, 0.030, 0.024)
_THUMB_MAX = (55, 60, 50)


def _rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def build_hand(curl: float = 0.5, curl_bias: Optional[dict] = None) -> np.ndarray:
    """生成 21 点手部模型（手部局部坐标系，单位 m）。curl ∈ [0,1]。"""
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = _WRIST

    joints = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
              "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
    for name, idx in joints.items():
        mcp = _MCP[name]
        pts[idx[0]] = mcp
        a = np.array([b * curl for b in _MAX_CURL[name]], dtype=np.float64)
        if curl_bias and name in curl_bias:
            a = a * float(curl_bias[name])
        axis = np.array([1.0, 0.0, 0.0])
        d = _unit(mcp - _WRIST)
        d = _rot_x(-np.radians(a[0])) @ d
        pts[idx[1]] = mcp + _PHALANX[name][0] * d
        d = _rot_x(-np.radians(a[1])) @ d
        pts[idx[2]] = pts[idx[1]] + _PHALANX[name][1] * d
        d = _rot_x(-np.radians(a[2])) @ d
        pts[idx[3]] = pts[idx[2]] + _PHALANX[name][2] * d

    # 拇指：1 CMC → 2 MCP → 3 IP → 4 TIP
    pts[1] = _THUMB_BASE
    d = _unit(_THUMB_DIR)
    axis = _unit(np.cross(d, np.array([0.0, 0.0, 1.0])))
    thumb_curl = curl * float((curl_bias or {}).get("thumb", 1.0))
    a = [b * thumb_curl for b in _THUMB_MAX]
    pts[2] = pts[1] + _THUMB_LEN[0] * d
    d = _rot_x(0) @ d
    # 绕"掌心法向与拇指轴"的垂直轴弯曲，视觉上像拇指内收
    d = _axis_rotate(d, axis, -np.radians(a[1]))
    pts[3] = pts[2] + _THUMB_LEN[1] * d
    d = _axis_rotate(d, axis, -np.radians(a[2]))
    pts[4] = pts[3] + _THUMB_LEN[2] * d
    return pts


def _axis_rotate(v: np.ndarray, axis: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues 旋转：v 绕单位轴 axis 转 theta。"""
    k = _unit(axis)
    c, s = np.cos(theta), np.sin(theta)
    return v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1 - c)


class SyntheticHandSource:
    """接口与 Gemini2Camera 一致：start() / read() / close()。"""

    def __init__(self, cfg: dict, width: int = 640, height: int = 480, fps: int = 30):
        self.width, self.height = int(width), int(height)
        self.fps = int(fps)
        self.intrinsics = Intrinsics(fx=600.0, fy=600.0, cx=width / 2.0, cy=height / 2.0,
                                     width=width, height=height)
        src = cfg.get("source", {})
        self.speed = float(src.get("synthetic_speed", 1.0))
        self.invalid_indices = [int(i) for i in src.get("synthetic_invalid", [])]
        self._rng = np.random.default_rng(20261130)
        self._t0 = time.time()
        self._seq = 0
        self.last_gt: Optional[np.ndarray] = None

    def start(self) -> dict:
        return {"name": "Synthetic Hand", "sn": "SYN-001", "align": "HW_MODE(sim)"}

    def read(self) -> Tuple[CameraFrame, LandmarkResult]:
        return self.render((time.time() - self._t0) * self.speed)

    # ------------------------------------------------------------------
    def render(self, t: float) -> Tuple[CameraFrame, LandmarkResult]:
        """按相位 t（秒）渲染一帧，便于测试复现。"""
        curl = 0.5 + 0.3 * np.sin(1.2 * t)
        hand = build_hand(float(np.clip(curl, 0.05, 0.95)))

        R = (_rot_z(0.10 * np.sin(0.5 * t))
             @ _rot_y(0.12 * np.sin(0.7 * t))
             @ _rot_x(0.08 * np.sin(0.9 * t + 1.0)))
        T = np.array([0.010, -0.030, 0.600])
        pts3d = (R @ hand.T).T + T

        intr = self.intrinsics
        uv = np.empty((21, 2), dtype=np.float32)
        uv[:, 0] = intr.fx * pts3d[:, 0] / pts3d[:, 2] + intr.cx
        uv[:, 1] = intr.fy * pts3d[:, 1] / pts3d[:, 2] + intr.cy

        # 深度图：背景 0.6 m，关键点 5×5 邻域写入真值 + 1mm 噪声
        depth = np.full((self.height, self.width), 0.60, dtype=np.float32)
        for k in range(21):
            ui, vi = int(round(uv[k, 0])), int(round(uv[k, 1]))
            if not (2 <= ui < self.width - 2 and 2 <= vi < self.height - 2):
                continue
            z = float(pts3d[k, 2])
            if k in self.invalid_indices:
                patch = np.zeros((5, 5), dtype=np.float32)
            else:
                noise = self._rng.normal(0.0, 0.001, size=(5, 5))
                patch = (z + noise).astype(np.float32)
            depth[vi - 2:vi + 3, ui - 2:ui + 3] = patch

        color = self._render_color(uv, depth)
        self.last_gt = pts3d
        self._seq += 1
        frame = CameraFrame(color_bgr=color, depth_m=depth, intrinsics=intr,
                            timestamp_s=t, seq=self._seq, hw_aligned=True)
        return frame, LandmarkResult(points_px=uv, handedness="Right", score=1.0)

    def _render_color(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = (28, 28, 30)
        # 掌面
        palm = np.array([[uv[0], uv[5], uv[9], uv[13], uv[17]]], dtype=np.int32)
        cv2.fillConvexPoly(img, palm, (150, 175, 210))
        for chain in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                      (13, 14, 15, 16), (17, 18, 19, 20)):
            lw = 9
            for a, b in zip(chain[:-1], chain[1:]):
                cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), (150, 175, 210), lw)
            cv2.circle(img, tuple(np.int32(uv[chain[-1]])), 7, (160, 185, 220), -1)
        return img

    def close(self):
        pass
