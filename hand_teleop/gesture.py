# -*- coding: utf-8 -*-
"""
手势分类
========

输入：RGB 图 + 21 关键点像素坐标 → 输出 gesture_class。

两种实现：
1. OnnxGestureClassifier —— 生产用。加载训练好的 ONNX 模型，输入为
   "以腕部为原点、最大半径归一化"的 21×3 关键点（z 填 0，共 63 维），
   输出 5 类 softmax。模型文件放到 models/ 下，config 里填路径即可。
2. HeuristicGestureClassifier —— 无模型时的几何回退，用 2D 关节角判断
   手指伸展数量，再映射成 {2,3,4,5}_finger。仅用于打通链路和录制数据集，
   精度不能替代训练网络。

类别定义（与规范一致）：2_finger / 3_finger / 4_finger / 5_finger / unknown，
数字 = 参与抓取的手指数（拇指参与计数）。少于 2 根 → unknown。
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

from .kinematics import FINGER_CHAINS, joint_angle
from .types import LandmarkResult

GESTURE_CLASSES = ("2_finger", "3_finger", "4_finger", "5_finger", "unknown")

DEFAULT_GESTURE3D = {
    "extend_straightness": 0.90,   # 直线度 ≥ 该值 → 伸直（拇指只用这一条）
    "extend_curl_deg": 60.0,       # 且 PIP/DIP 平均弯曲 ≤ 该值
    "extend_reach_ratio": 1.45,    # 或：指尖距腕 / 指根距腕 ≥ 该值
    "reach_min_straightness": 0.80,
    "fold_straightness": 0.72,
    "fold_curl_deg": 75.0,
    "min_extended": 2,
}


def _heuristic_probs(points_px: np.ndarray) -> Tuple[str, float]:
    """2D 关节角 → 伸展手指数 → 类别。返回 (class, 粗略置信度)。"""
    pts = np.asarray(points_px, dtype=np.float64)
    wrist = pts[0]
    extended = 0
    curls = []
    for name, chain in FINGER_CHAINS.items():
        q = [pts[i] for i in chain]
        a_pip = joint_angle(q[0], q[1], q[2])      # 2D 投影角（像素坐标）
        a_dip = joint_angle(q[1], q[2], q[3])
        vals = [v for v in (a_pip, a_dip) if v is not None]
        if not vals:
            continue
        curl = float(np.median(vals))
        curls.append(curl)
        reach = float(np.linalg.norm(q[3] - wrist) / max(np.linalg.norm(q[1] - wrist), 1e-6))
        if curl < 45.0 and reach > 1.35:
            extended += 1

    if 2 <= extended <= 5:
        # 置信度：伸展/蜷曲越"干净"，越高
        if curls:
            margin = float(np.mean([abs(c - 60.0) for c in curls])) / 60.0
        else:
            margin = 0.0
        return f"{extended}_finger", float(np.clip(0.5 + 0.5 * margin, 0.0, 1.0))
    return "unknown", 0.2


class HeuristicGestureClassifier:
    """2D 几何回退（无 3D 点时的兜底，精度有限，只在拿不到深度时用）。"""

    name = "heuristic"

    def classify_conf(self, color_bgr: np.ndarray, landmarks: LandmarkResult) -> Tuple[str, float]:
        if landmarks is None:
            return "unknown", 0.0
        return _heuristic_probs(landmarks.points_px)

    def classify(self, color_bgr: np.ndarray, landmarks: LandmarkResult) -> str:
        return self.classify_conf(color_bgr, landmarks)[0]


# ---------------------------------------------------------------------------
# 3D 几何手势判定（主用）
# ---------------------------------------------------------------------------

def _finger_state_3d(points3d: np.ndarray, chain, cfg3d: dict,
                     wrist: Optional[np.ndarray] = None, is_thumb: bool = False) -> Optional[dict]:
    """
    用相机坐标系 3D 点判断单指是否伸直。

    两个互补判据（都不依赖 2D 投影，手掌前倾/后仰不会误判）：
    * straightness = |TIP − 指根| / 三节长度之和，伸直 ≈1，蜷曲 ≈0.5–0.7；
    * reach = |TIP − 腕| / |指根 − 腕|，伸直 ≈1.8–2.0，蜷曲 ≈1.0（尺度无关）。

    判定：straightness ≥ 阈值，或 reach ≥ 阈值且 straightness 不过低。
    拇指的距腕比值恒偏大、无区分度，只用 straightness。
    """
    p0, p1, p2, p3 = (points3d[i] for i in chain)
    if not all(np.isfinite(p).all() for p in (p0, p1, p2, p3)):
        return None

    seg = [float(np.linalg.norm(b - a)) for a, b in ((p0, p1), (p1, p2), (p2, p3))]
    total = sum(seg)
    if total < 1e-6:
        return None
    straightness = float(np.linalg.norm(p3 - p0) / total)

    a_pip = joint_angle(p0, p1, p2)
    a_dip = joint_angle(p1, p2, p3)
    curls = [v for v in (a_pip, a_dip) if v is not None]
    if not curls:
        return None
    curl = float(np.mean(curls))

    reach = None
    if (wrist is not None and not is_thumb and np.isfinite(wrist).all()):
        d_mcp = float(np.linalg.norm(p0 - wrist))
        if d_mcp > 1e-6:
            reach = float(np.linalg.norm(p3 - wrist) / d_mcp)

    ext_straight = (straightness >= float(cfg3d["extend_straightness"])
                    and curl <= float(cfg3d["extend_curl_deg"]))
    ext_reach = (reach is not None
                 and reach >= float(cfg3d.get("extend_reach_ratio", 1.45))
                 and straightness >= float(cfg3d.get("reach_min_straightness", 0.80)))
    extended = bool(ext_straight or ext_reach)

    folded = (straightness <= float(cfg3d["fold_straightness"])
              or curl >= float(cfg3d["fold_curl_deg"]))
    decisiveness = min(1.0, abs(straightness - 0.5 * (float(cfg3d["extend_straightness"])
                                                      + float(cfg3d["fold_straightness"])))
                       / 0.18)
    return {"straightness": straightness, "curl": curl, "reach": reach,
            "extended": extended, "folded": bool(folded),
            "decisiveness": float(decisiveness)}


def finger_detail(points3d: np.ndarray, cfg: dict) -> dict:
    """五指伸直/蜷曲明细（3D 判据）。供 {n}_finger 与 handpose 共用，避免重复计算。"""
    cfg3d = cfg.get("gesture3d", DEFAULT_GESTURE3D)
    wrist = points3d[0]
    detail = {}
    for name, chain in FINGER_CHAINS.items():
        detail[name] = _finger_state_3d(points3d, chain, cfg3d, wrist=wrist,
                                        is_thumb=(name == "thumb"))
    return detail


def classify_from_points3d(points3d: np.ndarray, cfg: dict,
                           detail: Optional[dict] = None) -> Tuple[str, float, dict]:
    """
    3D 手势判定：统计伸直的手指数（拇指参与），2–5 → `{n}_finger`。

    规范只定义了 2–5 指；本模块额外支持"只伸一根指"→ `1_finger`（`gesture.allow_single_finger`
    控制，默认开）：恰好一根伸直、其余四指至少 3 根判为蜷曲，不限定是哪一根
    （食指指人、拇指点赞、单独伸中指/无名指/小指都可以）。
    """
    cfg3d = cfg.get("gesture3d", DEFAULT_GESTURE3D)
    detail = detail if detail is not None else finger_detail(points3d, cfg)
    extended_n = 0
    decided = 0
    dec_sum = 0.0

    for name in FINGER_CHAINS:
        st = detail.get(name)
        if st is None:
            continue
        decided += 1
        dec_sum += st["decisiveness"]
        if st["extended"]:
            extended_n += 1

    min_ext = int(cfg3d.get("min_extended", 2))
    if decided >= 3 and extended_n >= min_ext:
        conf = float(np.clip(dec_sum / decided, 0.3, 1.0))
        return f"{extended_n}_finger", conf, detail

    allow_single = bool((cfg.get("gesture") or {}).get("allow_single_finger", True))
    if allow_single and extended_n == 1 and decided >= 4:
        only = [n for n, st in detail.items() if st and st["extended"]]
        if len(only) == 1:
            name = only[0]
            # 单指判据：恰好一根伸直，且其余四指中至少 3 根判为蜷曲
            folded_others = sum(1 for n in FINGER_CHAINS
                                if n != name and detail.get(n) and detail[n]["folded"])
            if folded_others >= 3:
                conf = float(np.clip(detail[name]["decisiveness"], 0.3, 1.0))
                return "1_finger", conf, detail
    return "unknown", 0.2, detail


class OnnxGestureClassifier:
    """ONNX 分类网络包装（onnxruntime 延迟导入，未安装不影响其它功能）。"""

    name = "onnx"

    def __init__(self, model_path: str, min_prob: float = 0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX 模型不存在：{model_path}")
        import onnxruntime as ort   # noqa: F401
        self._sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0]
        self._input_name = self._input.name
        self._expect_dim = int(self._input.shape[-1]) if isinstance(self._input.shape[-1], int) else 63
        self.min_prob = float(min_prob)

    def _features(self, points_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_px, dtype=np.float32) - np.asarray(points_px[0], dtype=np.float32)
        scale = float(np.max(np.linalg.norm(pts, axis=1))) or 1.0
        pts = pts / scale
        feat = np.zeros((21, 3), dtype=np.float32)
        feat[:, :2] = pts
        vec = feat.reshape(-1)
        if self._expect_dim == 42:
            vec = feat[:, :2].reshape(-1)
        return vec.reshape(1, -1)

    def classify_conf(self, color_bgr: np.ndarray, landmarks: LandmarkResult) -> Tuple[str, float]:
        if landmarks is None:
            return "unknown", 0.0
        logits = np.asarray(self._sess.run(None, {self._input_name: self._features(landmarks.points_px)})[0],
                            dtype=np.float64).reshape(-1)
        if logits.size != len(GESTURE_CLASSES):
            raise ValueError(f"模型输出维度 {logits.size} 与 {len(GESTURE_CLASSES)} 类不符")
        if logits.min() < 0 or not np.isclose(logits.sum(), 1.0, atol=1e-3):
            logits = np.exp(logits - logits.max())
            logits = logits / logits.sum()
        idx = int(np.argmax(logits))
        prob = float(logits[idx])
        return (GESTURE_CLASSES[idx] if prob >= self.min_prob else "unknown"), prob

    def classify(self, color_bgr: np.ndarray, landmarks: LandmarkResult) -> str:
        return self.classify_conf(color_bgr, landmarks)[0]


def create_classifier(cfg: dict):
    """按 config.gesture 决定返回 ONNX 还是几何回退。"""
    g = cfg.get("gesture", {})
    model = str(g.get("onnx_model", "") or "").strip()
    if model:
        try:
            return OnnxGestureClassifier(model)
        except Exception as e:      # onnxruntime 未装 / 模型损坏 → 回退并说明
            print(f"[WARN] ONNX 手势模型加载失败（{e}），先用几何回退")
    return HeuristicGestureClassifier()
