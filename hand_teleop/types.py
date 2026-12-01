# -*- coding: utf-8 -*-
"""
基础数据结构
============

* Intrinsics   —— 彩色流内参（fx, fy, cx, cy + 分辨率）
* CameraFrame  —— 一帧"彩色图 + 已硬件对齐深度图(单位 m) + 该帧内参"
* LandmarkResult —— MediaPipe 21 点像素坐标 + 左右手 + 置信度
* TeleopResult —— 规范 JSON（payload）+ 调试信息（diag，不进 JSON）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

NUM_LANDMARKS = 21


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 0
    height: int = 0

    def as_dict(self) -> dict:
        return {"fx": round(self.fx, 4), "fy": round(self.fy, 4),
                "cx": round(self.cx, 4), "cy": round(self.cy, 4),
                "width": self.width, "height": self.height}

    def __str__(self) -> str:
        return (f"fx={self.fx:.2f} fy={self.fy:.2f} "
                f"cx={self.cx:.2f} cy={self.cy:.2f} ({self.width}x{self.height})")

    def is_valid(self) -> bool:
        return (np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
                and self.fx > 1e-6 and self.fy > 1e-6)


@dataclass
class CameraFrame:
    color_bgr: np.ndarray
    depth_m: np.ndarray           # float32，单位 m，与 color_bgr 同分辨率
    intrinsics: Intrinsics
    timestamp_s: float = 0.0
    seq: int = 0
    hw_aligned: bool = True

    def shapes_match(self) -> bool:
        return (self.color_bgr.shape[0] == self.depth_m.shape[0]
                and self.color_bgr.shape[1] == self.depth_m.shape[1])


@dataclass
class LandmarkResult:
    points_px: np.ndarray         # (21, 2) float32，彩色图像素坐标
    handedness: str = "Unknown"   # "Left" / "Right"
    score: float = 0.0
    canned: str = ""              # MediaPipe 官方 canned 手势类别（None/Unknown/Closed_Fist…）
    canned_score: float = 0.0     # 该 canned 类别的置信度
    world_3d: Optional[np.ndarray] = None  # (21, 3) float64，仅用于无噪手势分类，不参与遥操作 3D 反投影

    def __post_init__(self):
        self.points_px = np.asarray(self.points_px, dtype=np.float32).reshape(NUM_LANDMARKS, 2)
        if self.world_3d is not None:
            self.world_3d = np.asarray(self.world_3d, dtype=np.float64).reshape(NUM_LANDMARKS, 3)


@dataclass
class TeleopResult:
    payload: dict                 # 严格符合输出规范的 JSON
    diag: dict = field(default_factory=dict)   # 每点深度、邻域有效数、腕部基向量等

    def to_json(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.payload, ensure_ascii=False, indent=indent)
