# -*- coding: utf-8 -*-
"""
步骤 2 / 3 / 5：3D 重建、关节角、腕部位姿
=========================================

坐标系约定
----------
相机坐标系：X 向右，Y 向下，Z 向前（深度方向），单位 m。与 OpenCV / Gemini 2
彩色内参一致，可直接送给机械臂手眼标定外参。

关键点编号（MediaPipe Hands 标准）
---------------------------------
0 腕  1–4 拇指(CMC, MCP, IP, TIP)  5–8 食指(MCP, PIP, DIP, TIP)
9–12 中指  13–16 无名指  17–20 小指

关节角定义（与规范一致）
-----------------------
对相邻三点 A-B-C，取 B 为顶点：

    θ = 180° − angle(BA, BC)

伸直时 BA 与 BC 反向（夹角 180°）→ θ = 0；弯曲 90° → θ = 90°。

每根手指输出三个角（mcp / pip / dip），分别对应三个关节：
* 食指~小指：mcp = 角(腕, MCP, PIP)@MCP，pip = 角(MCP, PIP, DIP)@PIP，
  dip = 角(PIP, DIP, TIP)@DIP
* 拇指：mcp = 角(腕, CMC, MCP)@CMC，pip = 角(CMC, MCP, IP)@MCP，
  dip = 角(MCP, IP, TIP)@IP

即统一为"腕 → 4 个指节关键点"的五点链，在中间三个关节处测量弯曲角；
拇指的 1-2-3-4 也全部参与（1-2-3 给 pip，2-3-4 给 dip）。
若腕部 invalid 但手指四点有效，则 mcp = null，pip/dip 照常输出。
规范要求"某手指任一关键点 invalid → 该手指 null"，该规则作用在手指自身的
4 个关键点上，腕部作为 mcp 的参考单独处理（见 README）。
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

NUM_LANDMARKS = 21

# 每根手指的 4 个关键点：(CMC/KNUCKLE, MCP, PIP, TIP)
FINGER_CHAINS: Dict[str, Sequence[int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17


# ---------------------------------------------------------------------------
# 步骤 2：反投影
# ---------------------------------------------------------------------------

def backproject(u: float, v: float, z: float, fx: float, fy: float,
                cx: float, cy: float) -> np.ndarray:
    """像素 + 深度 → 相机坐标系 3D 点（m）。"""
    z = float(z)
    return np.array([(float(u) - cx) * z / fx,
                     (float(v) - cy) * z / fy,
                     z], dtype=np.float64)


def backproject_landmarks(z: np.ndarray, points_px: np.ndarray,
                          fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """(21,) 深度 + (21,2) 像素 → (21,3)，invalid 行填 nan。"""
    n = len(points_px)
    out = np.full((n, 3), np.nan, dtype=np.float64)
    for k in range(n):
        zk = z[k]
        if np.isfinite(zk) and zk > 0:
            out[k] = backproject(points_px[k][0], points_px[k][1], zk, fx, fy, cx, cy)
    return out


# ---------------------------------------------------------------------------
# 步骤 3：关节角
# ---------------------------------------------------------------------------

def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    """B 为顶点的弯曲角 θ = 180° − angle(BA, BC)，单位度，范围 [0, 180]。"""
    if a is None or b is None or c is None:
        return None
    v1 = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    v2 = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    ang = float(np.degrees(np.arccos(cos)))
    return float(max(0.0, 180.0 - ang))


def finger_angles(points3d: np.ndarray, chain: Sequence[int]) -> Optional[dict]:
    """
    单根手指的 {mcp, pip, dip}。points3d 为 (21,3)，invalid 行为 nan。
    手指自身 4 点任一 invalid → 返回 None（规范要求）。
    """
    q0, q1, q2, q3 = (points3d[i] for i in chain)
    if not (np.isfinite(q0).all() and np.isfinite(q1).all()
            and np.isfinite(q2).all() and np.isfinite(q3).all()):
        return None

    pip = joint_angle(q0, q1, q2)
    dip = joint_angle(q1, q2, q3)
    wrist = points3d[WRIST]
    mcp = joint_angle(wrist, q0, q1) if np.isfinite(wrist).all() else None
    if pip is None or dip is None:
        return None
    return {"mcp": mcp, "pip": pip, "dip": dip}


def all_finger_angles(points3d: np.ndarray) -> Dict[str, Optional[dict]]:
    return {name: finger_angles(points3d, chain) for name, chain in FINGER_CHAINS.items()}


# ---------------------------------------------------------------------------
# 步骤 5：腕部 6D 位姿
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-9:
        return None
    return v / n


def wrist_rotation(p0: np.ndarray, p5: np.ndarray, p9: np.ndarray, p17: np.ndarray,
                   degenerate_sin: float = 0.05) -> Optional[np.ndarray]:
    """
    由 0-5、0-17 构成的掌面 + 0-9 朝向构造 4×4 旋转矩阵。

        y = unit(P9 − P0)              手掌前向（腕 → 中指 MCP）
        z = unit((P5 − P0) × (P17 − P0))  掌面法向
        x = unit(y × z)                右手系补全
        z = x × y                      重新正交化

    返回 [[x y z P0],[0 0 0 1]]；掌面近似退化（0-5 与 0-17 几乎共线）时返回 None。
    """
    for p in (p0, p5, p9, p17):
        if p is None or not np.isfinite(np.asarray(p, dtype=np.float64)).all():
            return None

    p0 = np.asarray(p0, dtype=np.float64)
    a = np.asarray(p5, dtype=np.float64) - p0
    b = np.asarray(p17, dtype=np.float64) - p0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return None

    normal = np.cross(a, b)
    area = float(np.linalg.norm(normal))
    sin_t = area / (na * nb)          # 两向量夹角正弦，衡量掌面是否退化
    if sin_t < float(degenerate_sin):
        return None

    y_axis = _unit(np.asarray(p9, dtype=np.float64) - p0)
    if y_axis is None:
        return None
    z_axis = normal / area
    x_axis = _unit(np.cross(y_axis, z_axis))
    if x_axis is None:
        return None
    z_axis = np.cross(x_axis, y_axis)
    z_axis = _unit(z_axis)
    if z_axis is None:
        return None

    R = np.eye(4, dtype=np.float64)
    R[:3, 0] = x_axis
    R[:3, 1] = y_axis
    R[:3, 2] = z_axis
    R[:3, 3] = p0
    return R


def wrist_pose(points3d: np.ndarray, degenerate_sin: float = 0.05) -> Optional[dict]:
    """返回 {"position": {x,y,z}, "rotation_4x4": [[..]]}；任一点 invalid → None。"""
    need = (WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP)
    pts = [points3d[i] for i in need]
    if not all(np.isfinite(p).all() for p in pts):
        return None
    R = wrist_rotation(*pts, degenerate_sin=degenerate_sin)
    if R is None:
        return None
    return {"position": {"x": float(pts[0][0]), "y": float(pts[0][1]), "z": float(pts[0][2])},
            "rotation_4x4": R.tolist()}


# ---------------------------------------------------------------------------
# 坐标系自查
# ---------------------------------------------------------------------------

def rotation_is_orthonormal(R: np.ndarray, tol: float = 1e-6) -> bool:
    """检查 4×4 旋转块是否正交且 det = +1（右手系）。"""
    R3 = np.asarray(R, dtype=np.float64)[:3, :3]
    if not np.allclose(R3.T @ R3, np.eye(3), atol=tol):
        return False
    return abs(float(np.linalg.det(R3)) - 1.0) < tol
