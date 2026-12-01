# -*- coding: utf-8 -*-
"""
MediaPipe Hands 关键点检测
==========================

使用 MediaPipe Tasks 的 HandLandmarker（新 API，0.10.30+ / 1.x 通用），
模型文件放在 models/hand_landmarker.task（已随项目提供）。

只取 21 个关键点的 **像素坐标**（归一化坐标 × 图像宽高）。
MediaPipe 给出的 landmark.z / hand_world_landmarks 一律丢弃——那是相对坐标，
精度不足以做 3D 重建。规范要求唯一 Z 来源是 Gemini 2 硬件对齐深度图。
"""

from __future__ import annotations

import os
import time
from typing import Optional

import cv2
import numpy as np

from .types import LandmarkResult

DEFAULT_MODEL = os.path.join("models", "hand_landmarker.task")
DEFAULT_GESTURE_MODEL = os.path.join("models", "gesture_recognizer.task")


class MediaPipeHandDetector:
    """
    backend = "gesture"（默认）：MediaPipe GestureRecognizer —— 官方 canned 手势
    分类器 + 同一套 21 点（实测与 HandLandmarker 输出完全一致），等于"白送"
    18 类官方手势结果，耗时几乎相同。

    backend = "landmarker": 只用 HandLandmarker（旧链路，无 canned 结果）。
    """

    def __init__(self, cfg: dict, base_dir: Optional[str] = None):
        mp_cfg = cfg.get("mediapipe", {})
        self.max_hands = int(mp_cfg.get("max_hands", 1))
        self.min_det = float(mp_cfg.get("min_detection_confidence", 0.5))
        self.min_presence = float(mp_cfg.get("min_presence_confidence", 0.5))
        self.min_track = float(mp_cfg.get("min_tracking_confidence", 0.5))
        self.in_w = int(mp_cfg.get("input_width", 320) or 0)
        self.in_h = int(mp_cfg.get("input_height", 240) or 0)
        self.backend = str(mp_cfg.get("backend", "gesture") or "gesture").lower()

        model = str(mp_cfg.get("model_path") or DEFAULT_MODEL)
        if not os.path.isabs(model) and base_dir:
            model = os.path.join(base_dir, model)
        if not os.path.exists(model):
            raise FileNotFoundError(
                f"找不到 MediaPipe 模型：{model}\n"
                "请从 https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task 下载到 models/ 目录")

        ge_model = str(mp_cfg.get("gesture_model_path") or DEFAULT_GESTURE_MODEL)
        if not os.path.isabs(ge_model) and base_dir:
            ge_model = os.path.join(base_dir, ge_model)

        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        base = mp_tasks.BaseOptions
        if self.backend == "gesture" and os.path.exists(ge_model):
            opts = vision.GestureRecognizerOptions(
                base_options=base(model_asset_path=ge_model),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.max_hands,
                min_hand_detection_confidence=self.min_det,
                min_hand_presence_confidence=self.min_presence,
                min_tracking_confidence=self.min_track,
            )
            self._gesture = vision.GestureRecognizer.create_from_options(opts)
            self._landmarker = None
        else:
            if self.backend == "gesture":
                print(f"[WARN] 未找到 {ge_model}，回退 HandLandmarker（无 canned 手势）")
            opts = vision.HandLandmarkerOptions(
                base_options=base(model_asset_path=model),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.max_hands,
                min_hand_detection_confidence=self.min_det,
                min_hand_presence_confidence=self.min_presence,
                min_tracking_confidence=self.min_track,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(opts)
            self._gesture = None
        self._last_ts_ms = 0

    def _prepare(self, color_bgr: np.ndarray):
        """
        缩放检测输入。保持长宽比做 letterbox（补黑边），而不是直接拉伸——
        非 4:3 输入被拉伸后官方手势分类器会明显变差（实测 Open_Palm/Victory 都掉到 None）。
        返回 (small, back) ，back(nx, ny) 把归一化坐标映射回原图。
        """
        h, w = color_bgr.shape[:2]
        iw, ih = self.in_w, self.in_h
        if iw <= 0 or ih <= 0 or (w == iw and h == ih):
            return color_bgr, (lambda nx, ny: (nx * w, ny * h))
        scale = min(iw / float(w), ih / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        small = np.zeros((ih, iw, 3), dtype=color_bgr.dtype)
        pad_x, pad_y = (iw - nw) // 2, (ih - nh) // 2
        small[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
            color_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        return small, (lambda nx, ny: ((nx * iw - pad_x) / scale, (ny * ih - pad_y) / scale))

    def detect(self, color_bgr: np.ndarray, timestamp_s: Optional[float] = None) -> Optional[LandmarkResult]:
        if color_bgr is None:
            return None
        h, w = color_bgr.shape[:2]

        # 降采样检测：MediaPipe 的手部 landmark 模型以裁剪区域为输入，
        # 320×240 足够稳定，耗时约减半；归一化坐标再映射回原图（含 letterbox 黑边补偿）。
        small, back = self._prepare(color_bgr)

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # 时间戳必须单调递增（毫秒）
        ts_ms = int((timestamp_s * 1000.0) if timestamp_s else time.time() * 1000.0)
        ts_ms = max(ts_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        if self._gesture is not None:
            res = self._gesture.recognize_for_video(mp_img, ts_ms)
        else:
            res = self._landmarker.detect_for_video(mp_img, ts_ms)
        if not res.hand_landmarks:
            return None

        lm = res.hand_landmarks[0]
        pts = np.array([back(p.x, p.y) for p in lm], dtype=np.float32)
        label, score = "Unknown", 0.0
        if res.handedness:
            cats = res.handedness[0]
            if cats:
                label, score = str(cats[0].category_name), float(cats[0].score)

        canned, canned_score = "", 0.0
        if self._gesture is not None and getattr(res, "gestures", None):
            gs = res.gestures[0]
            if gs:
                canned = str(gs[0].category_name)
                canned_score = float(gs[0].score)
        world_3d = None
        if getattr(res, "hand_world_landmarks", None):
            wlm = res.hand_world_landmarks[0]
            if len(wlm) == 21:
                world_3d = np.array([[p.x, p.y, p.z] for p in wlm], dtype=np.float64)
        return LandmarkResult(points_px=pts, handedness=label, score=score,
                              canned=canned, canned_score=canned_score,
                              world_3d=world_3d)

    def close(self):
        for obj in (self._gesture, self._landmarker):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass


class AsyncHandDetector:
    """
    异步关键点检测：推理跑在独立线程，主循环只提交最新帧、取最新结果。

    MediaPipe 手部 landmark 模型在 CPU 上单帧约 50–70 ms，同步调用会把整条
    流水线（含相机取帧、Tkinter 刷新）一起拖到 ~15 fps。改成"丢帧推理"后，
    相机与界面保持 30 fps，控制部分使用最近一次结果（延迟约一帧推理时间）。
    """

    def __init__(self, cfg: dict, base_dir: str):
        import threading
        self.cfg = cfg
        self._sync = MediaPipeHandDetector(cfg, base_dir=base_dir)
        mp_cfg = cfg.get("mediapipe", {})
        self.max_stale_ms = float(mp_cfg.get("max_landmark_age_ms", 150.0))
        self._threading = threading
        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._pending: Optional[tuple] = None
        self._latest: Optional[LandmarkResult] = None
        self._latest_meta = None
        self._latest_ts = 0.0
        self._frame_no = 0
        self._result_no = 0
        self._err: Optional[str] = None
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="mp-hand", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    def _loop(self):
        # 推理线程绑 P-core 并提优先级（大小核平台上避免被调度到 E-core 导致偶发长尾）
        try:
            from . import winperf
            self._perf = winperf.bind_thread_pcores(self.cfg)
        except Exception:
            self._perf = {}
        while self._run:
            with self._lock:
                if self._pending is None:
                    self._new_frame.wait(timeout=0.05)
                    continue
                bgr, ts, seq, meta, roi = self._pending
                self._pending = None
            try:
                res = self._sync.detect(bgr, ts)
                if res is not None and roi is not None:
                    x0, y0, _, _ = roi
                    pts = res.points_px.copy()
                    pts[:, 0] += float(x0)
                    pts[:, 1] += float(y0)
                    res = LandmarkResult(
                        points_px=pts,
                        handedness=res.handedness,
                        score=res.score,
                        canned=res.canned,
                        canned_score=res.canned_score,
                        world_3d=res.world_3d,
                    )
                with self._lock:
                    self._latest = res
                    self._latest_meta = meta
                    self._latest_ts = time.time()
                    self._result_no = seq
                    self._err = None
            except Exception as exc:      # 线程内异常不传播，记录后在主循环降级
                with self._lock:
                    self._err = str(exc)
                    self._latest = None
                    self._latest_meta = None

    # ------------------------------------------------------------------
    def submit(self, color_bgr: np.ndarray, timestamp_s: Optional[float] = None,
               meta=None, roi: Optional[tuple] = None) -> None:
        """提交一帧（旧帧直接丢弃，只保留最新）。meta 可携带同帧 depth_m/intrinsics 确保时空对齐。"""
        with self._lock:
            self._frame_no += 1
            self._pending = (color_bgr, timestamp_s, self._frame_no, meta, roi)
            self._new_frame.notify()

    def latest(self) -> tuple:
        """返回 (landmarks|None, age_ms, seq)。age 超阈值视为无手。"""
        lm, age, seq, _meta = self.latest_with_meta()
        return lm, age, seq

    def latest_with_meta(self) -> tuple:
        """返回 (landmarks|None, age_ms, seq, meta)。meta 为该结果对应的原始帧上下文。"""
        with self._lock:
            age = (time.time() - self._latest_ts) * 1000.0 if self._latest_ts else 1e9
            if self._latest is None or age > self.max_stale_ms:
                return None, age, self._result_no, None
            return self._latest, age, self._result_no, self._latest_meta

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._err

    def close(self):
        self._run = False
        with self._lock:
            self._new_frame.notify_all()
        try:
            self._thread.join(timeout=1.5)
        except Exception:
            pass
        self._sync.close()
