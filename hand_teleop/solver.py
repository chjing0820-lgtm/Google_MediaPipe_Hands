# -*- coding: utf-8 -*-
"""
遥操作解算主流水线
==================

把一帧 (RGB, 对齐深度图, 21 关键点像素, 内参, 手势) 转成规范 JSON：

    solve(depth_m, landmarks_px, intrinsics, gesture=None) -> TeleopResult

严格按规范五步执行，不做软件对齐、不使用 MediaPipe 的 landmark.z。

两处工程增强（都可关，关掉即回到严格版本）：
1. 边缘深度修复（`depth.edge_repair`）：手在画面里很近时，腕点/指节常落在
   手部轮廓边缘，5×5 内有效深度不足 8 个像素 → 原本整条腕部链路作废。
   修复方式只做"换采样位置"——沿指向手掌质心的方向挪 2/4/6/8 px，或退回
   7×7；拿到的仍是真实深度像素，且要求与全手深度中值相差 < 0.12 m。
2. 3D 手势判定（`gesture=None` 时）：不再用 2D 投影角，改用 3D 指节直线度
   与 3D 关节角，手掌前倾/后仰不会误判。
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Dict, Optional, Tuple

import numpy as np

from .depth_sampler import sample_all_landmarks, sample_depth_median
from .gesture import classify_from_points3d, finger_detail
from .handpose import (POSE_CLASSES, POSE_FINGERS, allowed_fingers, classify_handpose,
                       pose_label)
from .kinematics import (FINGER_CHAINS, FINGER_ORDER, WRIST, all_finger_angles,
                         backproject, wrist_pose)
from .types import Intrinsics, LandmarkResult, TeleopResult

# 步骤 4：手势 → 需要输出控制指令的手指
GESTURE_FINGERS = {
    "1_finger": ("index",),
    "2_finger": ("thumb", "index"),
    "3_finger": ("thumb", "index", "middle"),
    "4_finger": ("thumb", "index", "middle", "ring"),
    "5_finger": ("thumb", "index", "middle", "ring", "pinky"),
    "unknown": (),
}
# 语义手势（手掌/握拳/OK/剪刀手…）也允许走手动指定
GESTURE_FINGERS.update({k: v for k, v in POSE_FINGERS.items() if v})

VALID_STATUS = ("ok", "gesture_unknown", "insufficient_depth")
VALID_GESTURES = ("1_finger", "2_finger", "3_finger", "4_finger", "5_finger", "unknown") \
    + tuple(p for p in POSE_CLASSES if p != "unknown")


class TemporalSmoother:
    """关节角与腕部位置的 EMA 平滑（可选）。invalid 帧会重置对应通道。"""

    def __init__(self, alpha: float = 0.5):
        self.alpha = float(np.clip(alpha, 0.05, 0.95))
        self._angles: Dict[str, dict] = {}
        self._pos: Optional[np.ndarray] = None
        self._rot: Optional[np.ndarray] = None

    def reset(self):
        self._angles.clear()
        self._pos = None
        self._rot = None

    def smooth_angles(self, finger_angles: dict) -> dict:
        out = {}
        for name, ang in finger_angles.items():
            if ang is None:
                out[name] = None
                self._angles.pop(name, None)
                continue
            prev = self._angles.get(name)
            item = {}
            for j in ("mcp", "pip", "dip"):
                val = ang.get(j)
                old = prev.get(j) if prev else None
                if val is None:
                    item[j] = None
                elif old is None:
                    item[j] = float(val)
                else:
                    item[j] = self.alpha * float(val) + (1.0 - self.alpha) * float(old)
            self._angles[name] = item
            out[name] = item
        return out

    def smooth_position(self, pos: Optional[dict]) -> Optional[dict]:
        if pos is None:
            self._pos = None
            return None
        cur = np.array([pos["x"], pos["y"], pos["z"]], dtype=np.float64)
        if self._pos is None:
            self._pos = cur
        else:
            self._pos = self.alpha * cur + (1.0 - self.alpha) * self._pos
        return {"x": float(self._pos[0]), "y": float(self._pos[1]), "z": float(self._pos[2])}


class HandTeleopSolver:
    """一帧一次的无状态解算（平滑器与手势投票是内部唯一的跨帧状态）。"""

    def __init__(self, cfg: Optional[dict] = None):
        from .config import load_config
        self.cfg = cfg or load_config(None)
        sm = self.cfg.get("smoothing", {})
        self._smoother = TemporalSmoother(sm.get("alpha", 0.5)) if sm.get("enabled") else None
        self._pd = int(self.cfg["output"]["position_decimals"])
        self._ad = int(self.cfg["output"]["angle_decimals"])
        win = max(1, int(self.cfg.get("gesture", {}).get("temporal_window", 5)))
        self._ghist: "deque[str]" = deque(maxlen=win)
        self._gstable = "unknown"
        self._phist: "deque[str]" = deque(maxlen=win)
        self._pstable = "unknown"
        self._gwin = win
        self._pose_on = bool((self.cfg.get("handpose") or {}).get("enabled", True))

    # ------------------------------------------------------------------
    # 步骤 1：深度查询（含边缘修复）
    # ------------------------------------------------------------------
    def _sample_landmarks(self, depth_m: np.ndarray, pts: np.ndarray):
        dcfg = self.cfg["depth"]
        z, counts = sample_all_landmarks(
            depth_m, pts,
            radius=int(dcfg["patch_radius"]),
            min_valid_pixels=int(dcfg["min_valid_pixels"]),
            z_min=float(dcfg["z_min"]),
            z_max=float(dcfg["z_max"]),
        )
        used_uv = pts.astype(np.float64).copy()
        src = ["exact"] * 21
        relaxed = 0

        if not bool(dcfg.get("edge_repair", True)):
            return z, counts, used_uv, src, relaxed

        valid = np.isfinite(z)
        if not valid.any():
            return z, counts, used_uv, src, relaxed
        ref_z = float(np.median(z[valid]))
        centroid = pts[valid].mean(axis=0)
        tol = float(dcfg.get("edge_repair_tol_m", 0.12))
        step = max(1, int(dcfg.get("repair_step_px", 2)))
        max_shift = max(step, int(dcfg.get("repair_max_shift_px", 8)))
        repair_radius = int(dcfg.get("repair_radius", 3))

        # 需要处理：完全 invalid 的；以及深度与整手中值明显不符的（边缘混入背景）
        targets = [k for k in range(21)
                   if (not valid[k]) or abs(float(z[k]) - ref_z) > tol]

        for k in targets:
            d = centroid - pts[k]
            nd = float(np.linalg.norm(d))
            if nd < 1e-6:
                continue
            d = d / nd
            best = None
            for s in range(step, max_shift + 1, step):
                cand = pts[k] + s * d
                zk, cnt = sample_depth_median(
                    depth_m, cand[0], cand[1],
                    int(dcfg["patch_radius"]), int(dcfg["min_valid_pixels"]),
                    float(dcfg["z_min"]), float(dcfg["z_max"]))
                if zk is not None and abs(zk - ref_z) <= tol:
                    best = (zk, cnt, cand, f"shift{s}")
                    break
            if best is None:      # 退回 7×7
                zk, cnt = sample_depth_median(
                    depth_m, pts[k][0], pts[k][1], repair_radius,
                    int(dcfg["min_valid_pixels"]),
                    float(dcfg["z_min"]), float(dcfg["z_max"]))
                if zk is not None and abs(zk - ref_z) <= tol:
                    best = (zk, cnt, pts[k].astype(np.float64), "r7")
            if best is not None:
                z[k], counts[k], used_uv[k], src[k] = best
                relaxed += 1
            elif valid[k]:
                src[k] = "suspect"      # 保留原值，但标记与整手深度不一致
        return z, counts, used_uv, src, relaxed

    # ------------------------------------------------------------------
    def _stabilize_gesture(self, raw: str) -> str:
        """多数投票：连续窗口内同一类别过半才切换，避免逐帧抖动。"""
        self._ghist.append(raw)
        need = min(len(self._ghist), max(2, self._gwin // 2 + 1))
        best, cnt = Counter(self._ghist).most_common(1)[0]
        if cnt >= need:
            self._gstable = best
        return self._gstable

    def _stabilize_pose(self, raw: str) -> str:
        """语义手势同样做多数投票（窗口与 gesture 一致）。"""
        self._phist.append(raw)
        need = min(len(self._phist), max(2, self._gwin // 2 + 1))
        best, cnt = Counter(self._phist).most_common(1)[0]
        if cnt >= need:
            self._pstable = best
        return self._pstable

    # ------------------------------------------------------------------
    def solve(self, depth_m: np.ndarray, landmarks_px: np.ndarray,
              intrinsics: Intrinsics, gesture: Optional[str] = None,
              canned: Optional[str] = None, canned_score: float = 0.0) -> TeleopResult:
        t0 = time.perf_counter()
        if gesture is not None and gesture not in VALID_GESTURES:
            gesture = "unknown"

        pts = np.asarray(landmarks_px, dtype=np.float64).reshape(-1, 2)
        if len(pts) != 21:
            raise ValueError(f"需要 21 个关键点，收到 {len(pts)} 个")
        if not intrinsics.is_valid():
            raise ValueError("相机内参无效，无法反投影")

        # ---- 步骤 1：深度查询（5×5 中值，0.2–1.5 m；必要时边缘修复） ----
        z, counts, used_uv, src, relaxed = self._sample_landmarks(depth_m, pts)
        valid_mask = np.isfinite(z) & (z > 0)
        valid_count = int(valid_mask.sum())

        # ---- 步骤 2：反投影（用实际采样的像素，修复点取挪位后的坐标） ----
        p3 = np.full((21, 3), np.nan, dtype=np.float64)
        for k in range(21):
            if valid_mask[k]:
                p3[k] = backproject(used_uv[k][0], used_uv[k][1], z[k],
                                    intrinsics.fx, intrinsics.fy,
                                    intrinsics.cx, intrinsics.cy)

        # ---- 步骤 3：五指关节角（invalid → None） ----
        angles = all_finger_angles(p3)

        # ---- 手势：3D 指节几何（主）+ 官方 canned 分类器（辅） ----
        g_conf = 1.0
        g_raw = gesture
        g_detail: dict = {}
        pose_info = {"pose": "unknown", "confidence": 0.0, "extended": [], "folded": [],
                     "pinch_ratio": None, "reason": "manual", "source": "none",
                     "canned": canned, "canned_score": canned_score}
        pose_cls = "unknown"
        if gesture is None:
            g_detail = finger_detail(p3, self.cfg)
            legacy_raw, legacy_conf, _ = classify_from_points3d(p3, self.cfg, detail=g_detail)
            if self._pose_on:
                pose_info = classify_handpose(p3, pts, g_detail, self.cfg,
                                              canned=canned, canned_score=canned_score)
            pose_cls = self._stabilize_pose(pose_info["pose"])
            if pose_cls != "unknown" and legacy_raw != "unknown":
                g_raw = legacy_raw      # 能映射到规范 {n}_finger 时仍输出规范类别（兼容老下游）
            elif pose_cls != "unknown":
                g_raw = pose_cls        # 握拳/OK/捏合等规范外类别直接输出语义名
            else:
                g_raw = "unknown"
            gesture = self._stabilize_gesture(g_raw)
            g_conf = float(pose_info["confidence"]) if pose_cls != "unknown" else float(legacy_conf)
        else:
            self._ghist.clear()
            self._gstable = gesture
            self._phist.clear()
            pose_cls = gesture if gesture in POSE_CLASSES else "unknown"
            self._pstable = pose_cls
            pose_info["pose"] = pose_cls

        # ---- 步骤 4：手势门控 ----
        # 语义手势（OK/握拳/剪刀手…）优先，它比"伸了几根指"更精确；
        # 1_finger 保留动态分支；外部手动指定时按 GESTURE_FINGERS 表。
        single: list = []
        if pose_cls != "unknown" and self._pose_on:
            allowed = (allowed_fingers(pose_cls, pose_info.get("extended"))
                       or GESTURE_FINGERS.get(gesture, ()))
        elif gesture == "1_finger":
            single = [n for n, st in (g_detail or {}).items()
                      if isinstance(st, dict) and st.get("extended") and n in FINGER_ORDER]
            allowed = tuple(single) or tuple(FINGER_ORDER)
        else:
            allowed = GESTURE_FINGERS.get(gesture, ())
        finger_out = {name: (angles[name] if name in allowed else None)
                      for name in FINGER_ORDER}

        # ---- 步骤 5：腕部 6D 位姿 ----
        pose = wrist_pose(p3, degenerate_sin=float(self.cfg["solver"]["degenerate_sin"]))

        # ---- 状态：ok 表示"机械臂跟随 + 至少一路手指指令"都可用 ----
        has_any_angle = any(
            finger_out[name] is not None
            and any(finger_out[name].get(j) is not None for j in ("mcp", "pip", "dip"))
            for name in allowed
        )
        if gesture == "unknown":
            status = "gesture_unknown"
        elif valid_count == 0 or pose is None or not has_any_angle:
            status = "insufficient_depth"
        else:
            status = "ok"

        # ---- 可选平滑（只影响输出数值，不影响 valid/状态判定） ----
        if self._smoother is not None and status == "ok":
            finger_out = self._smoother.smooth_angles(finger_out)
            if pose is not None:
                pose = {"position": self._smoother.smooth_position(pose["position"]),
                        "rotation_4x4": pose["rotation_4x4"]}

        # ---- 组装 JSON 规范 ----
        pos_out = None
        rot_out = None
        if pose is not None:
            p = pose["position"]
            pos_out = {"x": self._r(p["x"], self._pd),
                       "y": self._r(p["y"], self._pd),
                       "z": self._r(p["z"], self._pd)}
            rot_out = [[self._r(v, 6) for v in row] for row in pose["rotation_4x4"]]

        payload = {
            "gesture": gesture,
            "hand_pose": {
                "class": pose_cls,
                "label": pose_label(pose_cls),
                "confidence": round(float(pose_info.get("confidence", 0.0)), 3),
                "fingers": list(allowed),
                "source": str(pose_info.get("source", "geometry")),
            },
            "wrist_pose": {
                "position": (pos_out if pos_out is not None else
                             {"x": None, "y": None, "z": None}),
                "rotation_4x4": rot_out,
            },
            "finger_angles": {name: self._round_angles(finger_out[name]) if finger_out[name]
                              else None for name in FINGER_ORDER},
            "valid_landmark_count": valid_count,
            "status": status,
        }

        diag = {
            "points": [{"i": k, "u": float(pts[k][0]), "v": float(pts[k][1]),
                        "u_sample": float(used_uv[k][0]), "v_sample": float(used_uv[k][1]),
                        "z": (None if not valid_mask[k] else float(z[k])),
                        "valid_px": int(counts[k]), "src": src[k],
                        "xyz": (None if not valid_mask[k] else p3[k].tolist())}
                       for k in range(21)],
            "intrinsics": intrinsics.as_dict(),
            "raw_angles": angles,
            "allowed_fingers": list(allowed),
            "single_finger": (single[0] if gesture == "1_finger" and single else None),
            "gesture_raw": g_raw,
            "gesture_conf": g_conf,
            "gesture_detail": g_detail,
            "hand_pose": pose_cls,
            "hand_pose_raw": pose_info.get("pose"),
            "hand_pose_conf": pose_info.get("confidence"),
            "hand_pose_reason": pose_info.get("reason"),
            "hand_pose_source": pose_info.get("source"),
            "extended": pose_info.get("extended"),
            "folded": pose_info.get("folded"),
            "pinch_ratio": pose_info.get("pinch_ratio"),
            "canned": canned,
            "canned_score": canned_score,
            "relaxed_points": relaxed,
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }
        return TeleopResult(payload=payload, diag=diag)

    def solve_frame(self, frame, landmarks: LandmarkResult, gesture: Optional[str] = None) -> TeleopResult:
        """便捷入口：直接吃 CameraFrame + LandmarkResult（含官方 canned 结果）。"""
        return self.solve(frame.depth_m, landmarks.points_px, frame.intrinsics, gesture,
                          canned=getattr(landmarks, "canned", None),
                          canned_score=float(getattr(landmarks, "canned_score", 0.0) or 0.0))

    def null_result(self, gesture: str = "unknown") -> TeleopResult:
        """未检测到手 / 无法解算时的规范输出（全 null）。"""
        pose = gesture if gesture in POSE_CLASSES else "unknown"
        payload = {
            "gesture": gesture if gesture in VALID_GESTURES else "unknown",
            "hand_pose": {"class": pose, "label": pose_label(pose), "confidence": 0.0,
                          "fingers": [], "source": "none"},
            "wrist_pose": {"position": {"x": None, "y": None, "z": None},
                           "rotation_4x4": None},
            "finger_angles": {name: None for name in FINGER_ORDER},
            "valid_landmark_count": 0,
            "status": "gesture_unknown" if gesture == "unknown" else "insufficient_depth",
        }
        return TeleopResult(payload=payload, diag={"points": [], "raw_angles": {},
                                                   "gesture_conf": 0.0,
                                                   "hand_pose": pose})

    # ------------------------------------------------------------------
    @staticmethod
    def _r(v: float, nd: int) -> float:
        return float(round(float(v), nd))

    def _round_angles(self, ang: dict) -> dict:
        return {j: (None if ang.get(j) is None else self._r(ang[j], self._ad))
                for j in ("mcp", "pip", "dip")}
