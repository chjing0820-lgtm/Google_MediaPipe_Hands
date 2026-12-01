# -*- coding: utf-8 -*-
"""
端到端流水线
============

采集 → MediaPipe 21 点 → 手势分类 → 深度查询 → 3D 反投影 → 关节角 → 腕部位姿 → JSON

GUI 与 CLI 共用这一层，避免两套逻辑漂移。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .camera import Gemini2Camera
from .config import load_config
from .detector import AsyncHandDetector, MediaPipeHandDetector
from .gesture import create_classifier
from .overlay import draw_overlay
from .solver import HandTeleopSolver
from .synthetic import SyntheticHandSource
from .types import CameraFrame, LandmarkResult, TeleopResult

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class StepResult:
    frame: CameraFrame
    landmarks: Optional[LandmarkResult]
    gesture: str
    gesture_conf: float
    result: TeleopResult
    annotated: np.ndarray
    fps: float


class TeleopPipeline:
    def __init__(self, cfg: Optional[dict] = None, source: Optional[str] = None):
        self.cfg = cfg or load_config(None)
        src = source or self.cfg.get("source", {}).get("type", "camera")
        self.source_type = src
        self.source = (SyntheticHandSource(self.cfg) if src == "synthetic"
                       else Gemini2Camera(self.cfg))
        mp_cfg = self.cfg.get("mediapipe", {})
        self.use_async = bool(mp_cfg.get("async", True)) and src != "synthetic"
        self.detector = None
        if src != "synthetic":
            self.detector = (AsyncHandDetector(self.cfg, base_dir=ROOT_DIR) if self.use_async
                             else MediaPipeHandDetector(self.cfg, base_dir=ROOT_DIR))
        self.classifier = create_classifier(self.cfg)
        self.solver = HandTeleopSolver(self.cfg)
        self._t_prev = time.time()
        self._fps = 0.0
        self._fps_skip = 6          # 前几帧含启动/预热，不计入 fps 平滑

    # ------------------------------------------------------------------
    def start(self) -> dict:
        info = self.source.start()
        return info

    def close(self):
        try:
            self.source.close()
        except Exception:
            pass
        if self.detector is not None:
            self.detector.close()

    # ------------------------------------------------------------------
    def step(self) -> Optional[StepResult]:
        out = self.source.read()
        if out is None:
            return None
        if isinstance(out, tuple):
            frame, landmarks = out          # 合成数据源自带关键点
        else:
            frame, landmarks = out, None

        lm_age = 0.0
        if self.detector is not None:
            if self.use_async:
                self.detector.submit(frame.color_bgr, frame.timestamp_s)
                landmarks, lm_age, _ = self.detector.latest()
            else:
                landmarks = self.detector.detect(frame.color_bgr, frame.timestamp_s)

        gcfg = self.cfg["gesture"]
        gmode = gcfg.get("mode", "auto")
        engine = gcfg.get("engine", "geometry3d")
        if gmode == "manual":
            gesture, conf = str(gcfg["manual_class"]), 1.0
        elif landmarks is None:
            gesture, conf = "unknown", 0.0
        elif engine == "onnx" and getattr(self.classifier, "name", "") == "onnx":
            gesture, conf = self.classifier.classify_conf(frame.color_bgr, landmarks)
        else:
            # 3D 几何判定放在解算器里做（需要先反投影），这里传 None
            gesture, conf = None, 0.0

        if landmarks is None:
            result = self.solver.null_result(gesture or "unknown")
        else:
            result = self.solver.solve(frame.depth_m, landmarks.points_px,
                                       frame.intrinsics, gesture,
                                       canned=getattr(landmarks, "canned", ""),
                                       canned_score=float(getattr(landmarks, "canned_score", 0.0) or 0.0))
        if result.diag.get("gesture_conf") is not None and gesture is None:
            conf = float(result.diag["gesture_conf"])
        if self.use_async:
            result.diag["landmark_age_ms"] = round(float(lm_age), 1)
        annotated = draw_overlay(frame.color_bgr, landmarks, result.payload, result.diag, self._fps)

        now = time.time()
        dt = now - self._t_prev
        self._t_prev = now
        if self._fps_skip > 0:
            self._fps_skip -= 1
        elif dt > 1e-4:
            inst = 1.0 / dt
            self._fps = inst if self._fps <= 0 else 0.9 * self._fps + 0.1 * inst
        return StepResult(frame=frame, landmarks=landmarks, gesture=result.payload["gesture"],
                          gesture_conf=conf, result=result, annotated=annotated,
                          fps=self._fps)
