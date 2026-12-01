# -*- coding: utf-8 -*-
"""
深度引导的前景聚焦与自适应 ROI（利用 Gemini 2 硬件 D2C 深度图）
==============================================================

Gemini 2 提供了与彩色图逐像素对齐的真实深度图（单位 m）。过去 MediaPipe
直接吃原始 RGB，背景里的人脸、桌椅、复杂纹理既拖慢推理又容易误检/抖动；
手在 0.7–1.2 m 时画面占比小，21 点精度也会下降。

本模块把深度信息前置到检测阶段，做两件可独立开关的事：
1. **背景软抑制（background_suppress）**：
   只把"深度有效且明确在前景范围之外（z > fg_max_z）"的像素向中性灰衰减。
   关键细节：
   - 深度为 0（无效/空洞）的像素**绝不涂黑**，避免把手指边缘或弱纹理皮肤切掉；
   - 前景掩码做形态学膨胀（默认 15 px），为手指轮廓留出安全边界；
   - 一旦锁定手部深度 z_hand，fg_max_z 自动收紧到 min(z_max, z_hand + fg_margin_m)，
     彻底屏蔽手后方的人体与杂物。
2. **深度自适应 ROI（depth_roi）**：
   利用手部真实 3D 深度 z_hand 与内参 fx，按物理手尺寸（默认 0.34 m）换算像素框大小，
   裁剪正方形 ROI 送给 MediaPipe，再将 21 点精确映射回原图坐标。
   使用指数平滑 + 迟滞更新 ROI 框，避免框体抖动干扰 MediaPipe VIDEO 跟踪器；
   一旦丢手立即回退全图搜索。
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .types import Intrinsics

DEFAULT_DEPTH_PREPROC = {
    "background_suppress": True,
    "fg_margin_m": 0.28,          # 锁定手后，前景截止深度 = z_hand + fg_margin_m
    "fg_dilate_px": 15,           # 前景保护膨胀半径（像素），防止切掉手指边缘
    "bg_blend": 0.80,             # 背景向中性灰(128)衰减比例，0=不处理，1=纯灰
    "roi_enabled": False,         # 自适应深度 ROI 裁剪（远距离手变小很有用）
    "roi_hand_size_m": 0.36,      # ROI 覆盖的物理尺寸（m）
    "roi_min_px": 224,            # ROI 最小边长
    "roi_smooth": 0.25,           # ROI 中心/尺寸 EMA 系数（稳住框体）
    "roi_deadband_px": 10.0,      # 移动小于此像素不更新 ROI，避免微抖
}


def suppress_background(
    color_bgr: np.ndarray,
    depth_m: Optional[np.ndarray],
    z_min: float = 0.2,
    z_max: float = 1.5,
    hand_z: Optional[float] = None,
    fg_margin_m: float = 0.28,
    dilate_px: int = 15,
    bg_blend: float = 0.80,
) -> Tuple[np.ndarray, float]:
    """
    利用对齐深度图柔化远景背景，保留前景手部及深度无效区域（保护手指轮廓）。

    返回 (处理后的 BGR 图像, 本帧使用的前景截止深度 fg_max_z)。
    """
    if color_bgr is None or depth_m is None or bg_blend <= 0.0:
        return color_bgr, float(z_max)
    if depth_m.shape[:2] != color_bgr.shape[:2]:
        return color_bgr, float(z_max)

    fg_max_z = float(z_max)
    if hand_z is not None and np.isfinite(hand_z) and z_min <= hand_z <= z_max:
        fg_max_z = min(float(z_max), float(hand_z) + float(fg_margin_m))

    # 明确属于背景的像素：深度有效，且大于 fg_max_z（或小于 z_min * 0.5 的近处噪点）
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        fg_mask = valid & (depth_m >= z_min) & (depth_m <= fg_max_z)
        definite_bg = valid & (depth_m > fg_max_z)

    if not definite_bg.any():
        return color_bgr, fg_max_z

    # 前景膨胀保护区：前景附近 dilate_px 像素内绝不抑制，保护手指轮廓与弱纹理边沿
    if dilate_px > 0 and fg_mask.any():
        # 在 1/4 分辨率做膨胀提速 ~10x（640×480 → 160×120，耗时 < 0.2 ms）
        h, w = fg_mask.shape
        sw, sh = max(1, w // 4), max(1, h // 4)
        small_fg = cv2.resize(fg_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        k = max(3, int(round(dilate_px / 2.0)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        small_fg = cv2.dilate(small_fg, kernel)
        protect = cv2.resize(small_fg, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        suppress_mask = definite_bg & (~protect)
    else:
        suppress_mask = definite_bg

    if not suppress_mask.any():
        return color_bgr, fg_max_z

    out = color_bgr.copy()
    alpha = float(np.clip(bg_blend, 0.0, 1.0))
    if alpha >= 0.99:
        out[suppress_mask] = 128
    else:
        # 向量化线性混灰：bg = (1 - alpha) * orig + alpha * 128
        inv = 1.0 - alpha
        bias = alpha * 128.0
        out[suppress_mask] = np.clip(
            out[suppress_mask].astype(np.float32) * inv + bias, 0, 255
        ).astype(np.uint8)
    return out, fg_max_z


class DepthHandROI:
    """
    基于手部 3D 深度的平滑正方形 ROI 跟踪器。
    跟踪到手时按物理尺度裁剪以提升远距离分辨率；丢手时自动回退全图。
    """

    def __init__(self, cfg: Optional[dict] = None) -> None:
        c = {**DEFAULT_DEPTH_PREPROC, **((cfg or {}).get("depth_preproc") or {})}
        self.enabled = bool(c["roi_enabled"])
        self.hand_size_m = float(c["roi_hand_size_m"])
        self.min_px = max(128, int(c["roi_min_px"]))
        self.smooth = float(np.clip(c["roi_smooth"], 0.05, 1.0))
        self.deadband = float(c["roi_deadband_px"])
        self._box: Optional[Tuple[float, float, float]] = None  # (cx, cy, side)
        self._miss = 0

    def reset(self) -> None:
        self._box = None
        self._miss = 0

    def update(
        self,
        pts_px: Optional[np.ndarray],
        hand_z: Optional[float],
        intr: Optional[Intrinsics],
        img_w: int,
        img_h: int,
    ) -> None:
        if not self.enabled or pts_px is None or len(pts_px) != 21:
            self._miss += 1
            if self._miss >= 3:
                self._box = None
            return

        self._miss = 0
        xs = pts_px[:, 0]
        ys = pts_px[:, 1]
        cx = float(0.5 * (xs.min() + xs.max()))
        cy = float(0.5 * (ys.min() + ys.max()))
        bbox_side = float(max(xs.max() - xs.min(), ys.max() - ys.min())) * 1.9

        if hand_z is not None and np.isfinite(hand_z) and hand_z > 0.15 and intr is not None and intr.fx > 1.0:
            phys_side = self.hand_size_m * float(intr.fx) / float(hand_z)
            target_side = max(bbox_side, phys_side)
        else:
            target_side = bbox_side

        max_side = float(min(img_w, img_h))
        target_side = float(np.clip(target_side, self.min_px, max_side))

        # 手已经占满画面的 75% 以上时，裁剪无收益，保持全图
        if target_side >= 0.80 * max_side:
            self._box = None
            return

        if self._box is None:
            self._box = (cx, cy, target_side)
            return

        ocx, ocy, oside = self._box
        if abs(cx - ocx) < self.deadband and abs(cy - ocy) < self.deadband and abs(target_side - oside) < self.deadband:
            return
        a = self.smooth
        self._box = (
            a * cx + (1.0 - a) * ocx,
            a * cy + (1.0 - a) * ocy,
            a * target_side + (1.0 - a) * oside,
        )

    def crop(self, color_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
        """返回 (送检图像, (x0, y0, x1, y1) 或 None 表示全图)。"""
        if not self.enabled or self._box is None:
            return color_bgr, None
        h, w = color_bgr.shape[:2]
        cx, cy, side = self._box
        s = int(round(min(side, w, h)))
        x0 = int(round(cx - s / 2.0))
        y0 = int(round(cy - s / 2.0))
        x0 = max(0, min(w - s, x0))
        y0 = max(0, min(h - s, y0))
        x1, y1 = x0 + s, y0 + s
        return color_bgr[y0:y1, x0:x1], (x0, y0, x1, y1)

    @staticmethod
    def remap_points(pts_px: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
        if roi is None:
            return pts_px
        x0, y0, _, _ = roi
        out = np.asarray(pts_px, dtype=np.float32).copy()
        out[:, 0] += float(x0)
        out[:, 1] += float(y0)
        return out
