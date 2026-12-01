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
from .depth_roi import DEFAULT_DEPTH_PREPROC, DepthHandROI, suppress_background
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
    read_ts: float = 0.0       # 该帧从相机取到时的墙钟（用于端到端延迟显示）


class TeleopPipeline:
    def __init__(self, cfg: Optional[dict] = None, source=None):
        self.cfg = cfg or load_config(None)
        if source is not None and not isinstance(source, str):
            # 允许直接注入数据源对象（离线回放 / 测试用）
            self.source = source
            self.source_type = "custom"
            src = self.source_type
        else:
            src = source or self.cfg.get("source", {}).get("type", "camera")
            self.source_type = src
            self.source = (SyntheticHandSource(self.cfg) if src == "synthetic"
                           else Gemini2Camera(self.cfg))
        mp_cfg = self.cfg.get("mediapipe", {})
        self.use_async = bool(mp_cfg.get("async", True)) and src != "synthetic"
        self.detector = None
        if src != "synthetic":
            rc = self.cfg.get("pose_refine") or {}
            mode = str(rc.get("mode", "refine")).lower()
            if bool(rc.get("enabled", False)) and mode == "full":
                # 整条链路换成 RTMDet + RTMPose：不用 MediaPipe 了
                try:
                    from .rtmpose import RTMHandDetector
                    base_det = RTMHandDetector(self.cfg, base_dir=ROOT_DIR)
                except Exception as exc:
                    print(f"[WARN] RTMDet+RTMPose 后端不可用，回退 MediaPipe：{exc}")
                    base_det = MediaPipeHandDetector(self.cfg, base_dir=ROOT_DIR)
            else:
                base_det = MediaPipeHandDetector(self.cfg, base_dir=ROOT_DIR)
            self.detector = (AsyncHandDetector(self.cfg, base_dir=ROOT_DIR,
                                               base_detector=base_det) if self.use_async
                             else base_det)
        self.classifier = create_classifier(self.cfg)
        self.solver = HandTeleopSolver(self.cfg)
        self._dp = {**DEFAULT_DEPTH_PREPROC, **(self.cfg.get("depth_preproc") or {})}
        self._roi = DepthHandROI(self.cfg)
        self._hand_z: Optional[float] = None
        self._last_lm_seq: int = -1
        self._last_result: Optional[TeleopResult] = None
        self._last_conf: float = 0.0
        self._t_prev = time.time()
        self._fps = 0.0
        self._fps_skip = 6          # 前几帧含启动/预热，不计入 fps 平滑
        self._ts_hist: list = []    # 最近 60 帧的 (取帧时刻 - 设备时间戳)，取 min 作偏移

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
    def step(self, draw: bool = True) -> Optional[StepResult]:
        out = self.source.read()
        t_read = time.time()
        if out is None:
            return None
        if isinstance(out, tuple):
            frame, landmarks = out          # 合成数据源自带关键点
        else:
            frame, landmarks = out, None

        # 帧内容对应的"墙钟"：相机时间戳是设备时钟，与墙钟有一个未知常量偏移。
        # 用最近 60 帧里 (取帧时刻 - 设备时间戳) 的最小值当偏移，等价于"最快到达的那一帧
        # 的偏移"。于是 read_ts 表示这帧内容理论上最早可用时刻，now - read_ts 就是
        # 它比"最快情况"多等的时间 —— 即调度/传输抖动，与绝对延迟无关但能抓长尾。
        try:
            pt = float(frame.timestamp_s)
            d = t_read - pt
            self._ts_hist.append(d)
            if len(self._ts_hist) > 60:
                self._ts_hist.pop(0)
            frame_wall = pt + min(self._ts_hist)
        except Exception:
            frame_wall = t_read

        lm_age = 0.0
        lm_seq = -1
        solve_depth = frame.depth_m
        solve_intr = frame.intrinsics
        solve_ts = frame.timestamp_s
        fg_max_z = float(self.cfg["depth"]["z_max"])
        roi_box = None

        if self.detector is not None:
            # 深度前置利用：背景软抑制 + 可选深度自适应 ROI（保护手指轮廓，屏蔽远景干扰）
            det_img = frame.color_bgr
            if bool(self._dp.get("background_suppress", True)) and frame.depth_m is not None:
                det_img, fg_max_z = suppress_background(
                    det_img, frame.depth_m,
                    z_min=float(self.cfg["depth"]["z_min"]),
                    z_max=float(self.cfg["depth"]["z_max"]),
                    hand_z=self._hand_z,
                    fg_margin_m=float(self._dp.get("fg_margin_m", 0.28)),
                    dilate_px=int(self._dp.get("fg_dilate_px", 15)),
                    bg_blend=float(self._dp.get("bg_blend", 0.80)),
                )
            det_img, roi_box = self._roi.crop(det_img)

            if self.use_async:
                meta = (frame.depth_m, frame.intrinsics, frame.timestamp_s)
                self.detector.submit(det_img, frame.timestamp_s, meta=meta, roi=roi_box)
                landmarks, lm_age, lm_seq, matched = self.detector.latest_with_meta()
                if matched is not None:
                    solve_depth, solve_intr, solve_ts = matched
            else:
                landmarks = self.detector.detect(det_img, frame.timestamp_s)
                if landmarks is not None and roi_box is not None:
                    landmarks = LandmarkResult(
                        points_px=DepthHandROI.remap_points(landmarks.points_px, roi_box),
                        handedness=landmarks.handedness,
                        score=landmarks.score,
                        canned=landmarks.canned,
                        canned_score=landmarks.canned_score,
                        world_3d=landmarks.world_3d,
                    )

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

        # 异步推理尚未产出新关键点时，复用上次解算结果，避免用重复坐标污染一欧元滤波与投票窗口
        reuse_cached = (
            self.use_async
            and landmarks is not None
            and lm_seq == self._last_lm_seq
            and self._last_result is not None
            and gmode != "manual"
        )
        if landmarks is None:
            result = self.solver.null_result(gesture or "unknown")
            self._last_result = None
            self._last_lm_seq = -1
            self._hand_z = None
            self._roi.update(None, None, frame.intrinsics, frame.color_bgr.shape[1], frame.color_bgr.shape[0])
        elif reuse_cached:
            result = self._last_result
            conf = self._last_conf
        else:
            result = self.solver.solve(
                solve_depth, landmarks.points_px,
                solve_intr, gesture,
                canned=getattr(landmarks, "canned", ""),
                canned_score=float(getattr(landmarks, "canned_score", 0.0) or 0.0),
                t=solve_ts,
                world_3d=getattr(landmarks, "world_3d", None),
            )
            self._last_lm_seq = lm_seq
            self._last_result = result
            if result.diag.get("gesture_conf") is not None and gesture is None:
                conf = float(result.diag["gesture_conf"])
            self._last_conf = conf
            # 更新跟踪到的手部深度与 ROI 框（优先用全手有效点深度中值）
            zs = [p["z"] for p in (result.diag.get("points") or []) if p.get("z") is not None]
            self._hand_z = float(np.median(zs)) if zs else None
            self._roi.update(landmarks.points_px, self._hand_z, solve_intr,
                             frame.color_bgr.shape[1], frame.color_bgr.shape[0])

        if self.use_async:
            result.diag["landmark_age_ms"] = round(float(lm_age), 1)
        result.diag["fg_max_z"] = round(float(fg_max_z), 3)
        if roi_box is not None:
            result.diag["roi"] = list(roi_box)

        annotated = (draw_overlay(frame.color_bgr, landmarks, result.payload, result.diag, self._fps)
                     if draw else frame.color_bgr)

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
                          fps=self._fps, read_ts=frame_wall)
