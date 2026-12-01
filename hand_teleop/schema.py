# -*- coding: utf-8 -*-
"""
输出规范校验
============

validate_payload() 用于自检 / 单测 / 上位机发送前兜底，保证 JSON 结构与
语义（角度范围、旋转矩阵性质、状态与手势的对应关系）符合遥操作规范。
"""

from __future__ import annotations

import json
import math
from typing import List

import numpy as np

from .kinematics import FINGER_ORDER, rotation_is_orthonormal
from .solver import VALID_GESTURES, VALID_STATUS

REQUIRED_TOP = ("gesture", "wrist_pose", "finger_angles", "valid_landmark_count", "status")
REQUIRED_JOINTS = ("mcp", "pip", "dip")
POSE_CLASSES = ("open_palm", "fist", "ok", "pinch", "victory", "pointing_up",
                "pointing_down", "thumbs_up", "thumbs_down", "middle_finger",
                "ring_finger", "pinky_finger", "iloveyou", "rock", "shaka", "gun",
                "three_fingers", "four_fingers", "two_fingers", "unknown")


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_payload(payload: dict) -> List[str]:
    """返回问题列表，空列表 = 通过。"""
    errs: List[str] = []

    if not isinstance(payload, dict):
        return ["payload 不是 dict"]

    for key in REQUIRED_TOP:
        if key not in payload:
            errs.append(f"缺少字段 {key}")

    gesture = payload.get("gesture")
    if gesture not in VALID_GESTURES:
        errs.append(f"gesture 非法：{gesture}")
    status = payload.get("status")
    if status not in VALID_STATUS:
        errs.append(f"status 非法：{status}")

    n = payload.get("valid_landmark_count")
    if not isinstance(n, int) or not (0 <= n <= 21):
        errs.append(f"valid_landmark_count 非法：{n}")

    # ---- 腕部位姿 ----
    wp = payload.get("wrist_pose")
    if not isinstance(wp, dict) or "position" not in wp or "rotation_4x4" not in wp:
        errs.append("wrist_pose 结构错误")
    else:
        pos = wp["position"]
        if not isinstance(pos, dict) or set(pos.keys()) != {"x", "y", "z"}:
            errs.append("wrist_pose.position 结构错误")
        else:
            for k in ("x", "y", "z"):
                if pos[k] is not None and not _is_num(pos[k]):
                    errs.append(f"wrist_pose.position.{k} 非数值")
            if status == "ok" and any(pos[k] is None for k in ("x", "y", "z")):
                errs.append("status=ok 但腕部位置为 null")

        rot = wp["rotation_4x4"]
        if rot is not None:
            arr = np.asarray(rot, dtype=np.float64)
            if arr.shape != (4, 4):
                errs.append(f"rotation_4x4 形状应为 4x4，实际 {arr.shape}")
            elif not np.isfinite(arr).all():
                errs.append("rotation_4x4 含非有限值")
            elif not np.allclose(arr[3], [0, 0, 0, 1], atol=1e-6):
                errs.append("rotation_4x4 末行应为 [0,0,0,1]")
            elif not rotation_is_orthonormal(arr, tol=1e-5):
                errs.append("rotation_4x4 旋转块不是正交右手系")
        elif status == "ok":
            errs.append("status=ok 但 rotation_4x4 为 null")

    # ---- 手指角度 ----
    fa = payload.get("finger_angles")
    if not isinstance(fa, dict) or set(fa.keys()) != set(FINGER_ORDER):
        errs.append("finger_angles 必须包含 thumb/index/middle/ring/pinky")
    else:
        for name in FINGER_ORDER:
            ang = fa[name]
            if ang is None:
                continue
            if not isinstance(ang, dict) or set(ang.keys()) != set(REQUIRED_JOINTS):
                errs.append(f"{name} 角度结构错误")
                continue
            for j in REQUIRED_JOINTS:
                v = ang[j]
                if v is None:
                    continue
                if not _is_num(v) or not (0.0 <= float(v) <= 180.0):
                    errs.append(f"{name}.{j} 超出 [0,180] 或非数值：{v}")
        if status == "gesture_unknown" and any(fa[name] is not None for name in FINGER_ORDER):
            errs.append("gesture_unknown 时所有手指角度必须为 null")

    # ---- 语义手势（扩展字段，可选）----
    hp = payload.get("hand_pose")
    if hp is not None:
        if not isinstance(hp, dict):
            errs.append("hand_pose 结构错误")
        else:
            cls = hp.get("class")
            if cls not in POSE_CLASSES:
                errs.append(f"hand_pose.class 非法：{cls}")
            conf = hp.get("confidence")
            if not _is_num(conf) or not (0.0 <= float(conf) <= 1.0):
                errs.append(f"hand_pose.confidence 非法：{conf}")
            fingers = hp.get("fingers")
            if not isinstance(fingers, (list, tuple)) or any(f not in FINGER_ORDER for f in fingers):
                errs.append(f"hand_pose.fingers 非法：{fingers}")

    # ---- JSON 可序列化 ----
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as e:
        errs.append(f"payload 无法序列化为严格 JSON：{e}")

    return errs
