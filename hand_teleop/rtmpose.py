# -*- coding: utf-8 -*-
"""
RTMPose 手部关键点回归（v1.6，可选后端）
========================================

为什么用它：MediaPipe 的 landmark 模型在 CPU 上单帧 8–9 ms，输出的是"回归出来的
坐标"，抖动大；本项目前几个版本一直在用阈值（直线度、reach、拇指外展度）去补它
的不稳。RTMPose 是 heatmap/SimCC 结构，21 点是逐个峰点取出来的，抖动小得多，
在 COCO-WholeBody-Hand 上 PCK@0.2 ≈ 0.815。用 4060 Ti 跑 ONNX，单帧 1–2 ms。

坐标定义：COCO-WholeBody-Hand 的 21 点顺序 = 0 腕、1–4 拇指、5–8 食指、
9–12 中指、13–16 无名指、17–20 小指，**与 MediaPipe Hands 完全一致**，
所以可以在流水线里原地替换，下游（深度采样、IK、手势判定）一行都不用改。

工作方式：**不做检测，只做 refine**。检测仍由 MediaPipe 负责（它对手掌的
鲁棒性很好），拿它输出的 21 点算一个手部 ROI（正方形、按 pad_ratio 外扩），
把 ROI 裁出来送 RTMPose 回归，再把结果映射回原图坐标。这样既保留 MediaPipe
的检测稳定性，又换掉抖动最大的那一段回归。
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

# RTMPose 官方预处理（ImageNet 统计量，BGR 顺序）
_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)
# RTMDet 是 mmdeploy 导出的 mmdet 模型，输入为 BGR，均值按 BGR 排列
_MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32).reshape(1, 1, 3)
_STD_BGR = np.array([57.375, 57.12, 58.395], dtype=np.float32).reshape(1, 1, 3)
_NUM_KP = 21


class RTMHandDetector:
    """
    只用 RTMDet + RTMPose 的手部检测器，接口与 MediaPipeHandDetector 对齐
    （`detect(bgr, ts) -> LandmarkResult | None`、`close()`），可直接替换。

    代价：没有 MediaPipe 的 canned 官方手势（Open_Palm 那些）。本项目的手势
    判定走 geometry3d（深度 + 21 点），不依赖 canned，所以可以整条换掉。
    """

    def __init__(self, cfg: dict, base_dir: Optional[str] = None):
        rc = cfg.get("pose_refine", {}) or {}
        det_m = str(rc.get("det_model") or "")
        pose_m = str(rc.get("model") or "")
        if det_m and not os.path.isabs(det_m) and base_dir:
            det_m = os.path.join(base_dir, det_m)
        if pose_m and not os.path.isabs(pose_m) and base_dir:
            pose_m = os.path.join(base_dir, pose_m)
        self.pipe = RTMHandPipeline(
            det_m, pose_m, device=str(rc.get("device", "auto")),
            pad_ratio=float(rc.get("pad_ratio", 1.25)),
            score_min=float(rc.get("score_min", 0.30)))
        self.info = self.pipe.describe()
        print(f"[INFO] 手部后端 = RTMDet+RTMPose：{self.info}")
        self._last_ts_ms = 0

    def detect(self, color_bgr: np.ndarray, timestamp_s: Optional[float] = None):
        from .types import LandmarkResult
        if color_bgr is None:
            return None
        pts, sc, box = self.pipe.infer(color_bgr)
        if pts is None:
            return None
        # 左右手：用腕(0)→中指根(9) 与 腕(0)→拇指(1) 的叉积符号判断
        try:
            v1 = pts[9] - pts[0]
            v2 = pts[1] - pts[0]
            hand = "Left" if (v1[0] * v2[1] - v1[1] * v2[0]) < 0 else "Right"
        except Exception:
            hand = "Unknown"
        score = float(np.nanmean(sc)) if sc is not None else 0.0
        return LandmarkResult(points_px=pts, handedness=hand, score=score,
                              canned="", canned_score=0.0, world_3d=None)

    def close(self):
        pass


class RTMDetHand:
    """
    手部检测（RTMDet-nano，hand 数据集，320×320，AP 76.0）。
    输出一个覆盖整只手的框 —— 这正是 RTMPose 训练时吃的 ROI 分布，
    比"用 MediaPipe 关键点反推 ROI"可靠得多（蜷曲手型不会把框缩到掌心）。
    """

    def __init__(self, model_path: str, device: str = "auto", input_size=(320, 320),
                 score_thr: float = 0.30, num_threads: int = 2):
        import onnxruntime as ort
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"RTMDet 模型不存在: {model_path}")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = int(num_threads)
        self.providers = _providers(device)
        self.sess = ort.InferenceSession(model_path, so, providers=self.providers)
        self.providers = self.sess.get_providers()
        self.input_name = self.sess.get_inputs()[0].name
        self.size = int(input_size[0])
        self.score_thr = float(score_thr)

    def _letterbox(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        s = self.size
        scale = min(s / float(w), s / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        canvas = np.zeros((s, s, 3), dtype=np.uint8)
        px, py = (s - nw) // 2, (s - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, scale, px, py

    def detect(self, bgr: np.ndarray):
        """返回 (x1,y1,x2,y2,score) 或 None（原图坐标，取分数最高的框）。"""
        if bgr is None or bgr.size == 0:
            return None
        canvas, scale, px, py = self._letterbox(bgr)
        # RTMDet 的 ONNX（mmdeploy 导出）吃 BGR，归一化均值也是 BGR 顺序；
        # 这里千万不能用 RGB，否则通道错配、框会明显偏小甚至检不到。
        rgb = canvas.astype(np.float32)
        rgb = (rgb - _MEAN_BGR) / _STD_BGR
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
        dets, _labels = self.sess.run(None, {self.input_name: inp})
        if dets is None or len(dets) == 0:
            return None
        d = dets[0]
        if d.ndim != 2 or d.shape[0] == 0:
            return None
        d = d[np.argsort(-d[:, 4])]
        best = d[0]
        if float(best[4]) < self.score_thr:
            return None
        x1 = (float(best[0]) - px) / scale
        y1 = (float(best[1]) - py) / scale
        x2 = (float(best[2]) - px) / scale
        y2 = (float(best[3]) - py) / scale
        h, w = bgr.shape[:2]
        return (max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2), float(best[4]))

    def describe(self) -> str:
        return f"RTMDet-nano hand [{self.providers[0] if self.providers else '?'}]"


class RTMHandPipeline:
    """检测（RTMDet）→ 回归（RTMPose）的完整手部链路。"""

    def __init__(self, det_model: str, pose_model: str, device: str = "auto",
                 det_input=(320, 320), pose_input=(256, 256), pad_ratio: float = 1.25,
                 score_min: float = 0.30):
        self.det = RTMDetHand(det_model, device=device, input_size=det_input)
        self.pose = RTMPoseHand(pose_model, device=device, input_size=pose_input)
        self.pad_ratio = float(pad_ratio)
        self.score_min = float(score_min)

    def infer(self, bgr: np.ndarray):
        """
        返回 (pts (21,2) 原图坐标, scores (21,), box (x1,y1,x2,y2,score)) 或 (None,None,None)
        """
        box = self.det.detect(bgr)
        if box is None:
            return None, None, None
        x1, y1, x2, y2, s = box
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(x2 - x1, y2 - y1) * self.pad_ratio
        pts, sc = self.pose.infer_box(bgr, (cx, cy, side), score_min=self.score_min)
        if pts is None:
            return None, None, box
        return pts, sc, box

    def describe(self) -> str:
        return f"{self.det.describe()} + {self.pose.describe()}"


def _preload_cuda_dlls() -> list:
    """
    把 pip 装的 nvidia-*-cu12 运行库目录加进 DLL 搜索路径。

    Windows 上 onnxruntime_providers_cuda.dll 是延迟加载的，直接 import 时不会报错，
    真正创建 session 时才去找 cudart / cublas / cudnn / cufft，找不到就
    `error 126` 然后**静默回落到 CPU**——表现是"明明装了 GPU 版却还是慢"。
    这里按 site-packages/nvidia/*/bin 把它们全部登记进去。
    """
    if sys.platform != "win32":
        return []
    try:
        base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            ".venv", "Lib", "site-packages", "nvidia")
        if not os.path.isdir(base):
            import site
            for sp in site.getsitepackages() + [site.getusersitepackages()]:
                cand = os.path.join(sp, "nvidia")
                if os.path.isdir(cand):
                    base = cand
                    break
        dirs = [d for d in __import__("glob").glob(os.path.join(base, "*", "bin"))
                if os.path.isdir(d)]
        for d in dirs:
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
        if dirs:
            os.environ["PATH"] = ";".join(dirs) + ";" + os.environ.get("PATH", "")
        return dirs
    except Exception:
        return []


_CUDA_DIRS = _preload_cuda_dlls()


def _providers(device: str) -> list:
    """device: auto / cuda / cpu。auto 优先 CUDA，失败回落 CPU。"""
    try:
        import onnxruntime as ort
    except Exception:
        return []
    avail = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class RTMPoseHand:
    """把 RGB/BGR 手部 ROI 回归成 21 个关键点（原图坐标）。"""

    def __init__(self, model_path: str, device: str = "auto", input_size=(256, 256),
                 num_threads: int = 2):
        import onnxruntime as ort
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"RTMPose 模型不存在: {model_path}")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = int(num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.providers = _providers(device)
        self.sess = ort.InferenceSession(model_path, so, providers=self.providers)
        self.providers = self.sess.get_providers()      # 实际生效的
        self.input_name = self.sess.get_inputs()[0].name
        self.w, self.h = int(input_size[0]), int(input_size[1])
        # SimCC：输出长度 = 输入边长 × split_ratio
        out_shape = self.sess.get_outputs()[0].shape
        self.simcc_w = int(out_shape[-1]) if isinstance(out_shape[-1], int) else self.w * 2
        self.simcc_h = int(self.sess.get_outputs()[1].shape[-1]) \
            if isinstance(self.sess.get_outputs()[1].shape[-1], int) else self.h * 2
        self._last_ms = 0.0

    # ------------------------------------------------------------------
    def _roi_from_points(self, pts: np.ndarray, pad: float, img_w: int, img_h: int):
        """由 21 点算一个覆盖整只手的正方形 ROI，返回 (x0, y0, side)。"""
        xs, ys = pts[:, 0], pts[:, 1]
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        side = max(x1 - x0, y1 - y0) * float(pad)
        side = max(side, 32.0)
        # 贴边时整体平移而不是缩小，保证手不被裁掉
        left = cx - side * 0.5
        top = cy - side * 0.5
        left = min(max(left, 0.0), max(0.0, img_w - side) if side < img_w else 0.0)
        top = min(max(top, 0.0), max(0.0, img_h - side) if side < img_h else 0.0)
        return left, top, side

    def infer(self, bgr: np.ndarray, points_px: np.ndarray,
              pad_ratio: float = 1.25, score_min: float = 0.30
              ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        参数：
            bgr        : 原图（BGR，H×W×3）
            points_px  : MediaPipe 的 21 点 (21,2)，用于估 ROI
        返回：
            (pts_new (21,2) 原图坐标, scores (21,))
            失败返回 (None, None)
        """
        h, w = bgr.shape[:2]
        if points_px is None or len(points_px) < _NUM_KP:
            return None, None
        pts = np.asarray(points_px, dtype=np.float32)[: _NUM_KP, :2]
        x0, y0, side = self._roi_from_points(pts, pad_ratio, w, h)
        return self.infer_box(bgr, (x0 + side * 0.5, y0 + side * 0.5, side), score_min)

    def infer_box(self, bgr: np.ndarray, box: Tuple[float, float, float],
                  score_min: float = 0.30
                  ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """按正方形 ROI (cx, cy, side) 直接回归；检测框来自 RTMDet 时用这个入口。"""
        import time
        h, w = bgr.shape[:2]
        cx, cy, side = float(box[0]), float(box[1]), float(box[2])
        side = max(side, 32.0)
        x0 = min(max(cx - side * 0.5, 0.0), max(0.0, w - side) if side < w else 0.0)
        y0 = min(max(cy - side * 0.5, 0.0), max(0.0, h - side) if side < h else 0.0)

        # ---- 裁剪 + 预处理 ----
        x0i, y0i, si = int(round(x0)), int(round(y0)), int(round(side))
        x1i, y1i = min(w, x0i + si), min(h, y0i + si)
        patch = bgr[y0i:y1i, x0i:x1i]
        if patch.size == 0:
            return None, None
        resized = cv2.resize(patch, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - _MEAN) / _STD
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

        # ---- 推理 ----
        t0 = time.perf_counter()
        simcc_x, simcc_y = self.sess.run(None, {self.input_name: inp})
        self._last_ms = (time.perf_counter() - t0) * 1000.0

        # ---- SimCC 解码：取峰值位置，再按 split_ratio 折回输入坐标系 ----
        sx = simcc_x[0]                          # (21, 512)
        sy = simcc_y[0]                          # (21, 512)
        kx = np.argmax(sx, axis=1).astype(np.float32) * (self.w / float(sx.shape[1]))
        ky = np.argmax(sy, axis=1).astype(np.float32) * (self.h / float(sy.shape[1]))
        score = (sx.max(axis=1) + sy.max(axis=1)) * 0.5

        # ---- 映射回原图（用实际裁剪的宽高，避免取整误差）----
        cw, ch = float(x1i - x0i), float(y1i - y0i)
        px = x0i + kx / float(self.w) * cw
        py = y0i + ky / float(self.h) * ch
        pts_new = np.stack([px, py], axis=1).astype(np.float32)

        ok = score >= float(score_min)
        pts_new[~ok] = np.nan                   # 低置信点置 NaN，交给下游按"缺深度"处理
        return pts_new, score.astype(np.float32)

    # ------------------------------------------------------------------
    @property
    def last_ms(self) -> float:
        return self._last_ms

    def describe(self) -> str:
        return f"RTMPose hand5 [{self.providers[0] if self.providers else '?'}]"
