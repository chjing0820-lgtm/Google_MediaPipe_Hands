# -*- coding: utf-8 -*-
"""
深度约束的关节角求解（ik_refine，可 A/B）
=========================================

思路：像素由 MediaPipe 给（很稳），深度由 D2C 给（有 ±5 mm 噪声）。
反投影时 X=(u−cx)z/fx、Y=(v−cy)z/fy，所以深度噪声会同时缩放 X、Y、Z，
让指节向量**方向和长度**一起变；而关节角只看方向，于是角度跟着抖。

真手指有一条硬约束：相邻指节的骨长在时间上几乎恒定。这里把它当成求解条件：

    未知量：pip / dip / tip 三个关节的深度 z1,z2,z3（像素 u,v 固定不动）
    约束：  |P_{k+1}(z) − P_k(z)| = L_k   （L_k 取最近若干帧的中值，抗噪）
    正则：  Σ (z_k − z_k^measured)² 的小权重软约束，避免病态解漂走

用坐标下降（步长 2 cm→1 mm 逐轮减半）解这个小优化，再按解出的三维点算关节角。
像素不进优化，因此 2D 精度不受影响；深度很准时解 ≈ 实测值（近似恒等变换），
深度越差修正越明显。

A/B 开关：config.json → solver.ik_refine（或 main.py --ik on/off）。
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np

from .kinematics import FINGER_CHAINS

DEFAULT = {
    "enabled": True,
    "iters": 10,             # 坐标下降轮数（每轮步长减半）
    "step_m": 0.02,         # 首轮步长
    "len_blend": 1.0,       # 骨长先验混合比例（1 = 只用时间中值）
    "len_max_ratio": 0.25,  # 骨长相对先验突变 > 25% 视为换手，重置历史
    "reg": 0.02,            # 深度正则权重（小量纲下的小数）
    "max_dz_m": 0.06,       # 单帧单关节最大深度修正
    "method": "analytic",   # analytic（默认，快）| descent（迭代，精度略高但慢）
}


class FingerIK:
    """骨长约束的指链深度求解（只改 Z，不改像素）。"""

    def __init__(self, cfg: Optional[dict] = None) -> None:
        s = (cfg or {}).get("solver", {}) if cfg else {}
        self.enabled = bool(s.get("ik_refine", DEFAULT["enabled"]))
        self.iters = max(2, int(s.get("ik_iters", DEFAULT["iters"])))
        self.step = float(s.get("ik_step_m", DEFAULT["step_m"]))
        self.blend = float(np.clip(s.get("ik_len_blend", DEFAULT["len_blend"]), 0.0, 1.0))
        self.max_ratio = float(s.get("ik_len_max_ratio", DEFAULT["len_max_ratio"]))
        self.reg = float(s.get("ik_reg", DEFAULT["reg"]))
        self.max_dz = float(s.get("ik_max_dz_m", DEFAULT["max_dz_m"]))
        self.method = str(s.get("ik_method", DEFAULT["method"]))
        self._lens: Dict[str, deque] = {n: deque(maxlen=21) for n in FINGER_CHAINS}
        self.last_dbg: dict = {}

    def reset(self) -> None:
        for d in self._lens.values():
            d.clear()

    # ------------------------------------------------------------------
    def _prior(self, name: str, meas: np.ndarray) -> np.ndarray:
        hist = self._lens[name]
        hist.append(meas.copy())
        if len(hist) < 3:
            return meas.copy()
        prior = np.median(np.stack(list(hist)), axis=0)
        if meas.min() <= 1e-6 or np.max(np.abs(meas / np.maximum(prior, 1e-9) - 1.0)) > self.max_ratio:
            hist.clear()
            hist.append(meas.copy())
            return meas.copy()
        return (1.0 - self.blend) * meas + self.blend * prior

    # ------------------------------------------------------------------
    def _cost(self, z: np.ndarray, z0: np.ndarray, uv: np.ndarray, base: np.ndarray,
              lens: np.ndarray) -> float:
        c = 0.0
        prev = base
        for k in range(3):
            cur = np.array([uv[k + 1, 0] * z[k], uv[k + 1, 1] * z[k], z[k]])
            d = float(np.linalg.norm(cur - prev)) - float(lens[k])
            c += d * d
            prev = cur
        c += self.reg * 1e-3 * float(np.sum((z - z0) ** 2))
        return c

    def refine_chain_analytic(self, pts: np.ndarray, uv: np.ndarray,
                              lens: np.ndarray) -> Optional[np.ndarray]:
        """解析解：逐关节解一元二次方程，O(1) 无迭代（快、代价小）。"""
        z0 = pts[1:, 2].copy()
        if not np.isfinite(z0).all() or not np.isfinite(pts[0]).all():
            return None
        z = z0.copy()
        prev = pts[0]
        for k in range(3):
            a, b = float(uv[k + 1, 0]), float(uv[k + 1, 1])
            K = a * a + b * b + 1.0
            M = a * prev[0] + b * prev[1] + prev[2]
            C0 = float(np.dot(prev, prev)) - float(lens[k]) ** 2
            Disc = M * M - K * C0
            if Disc >= 0.0:
                r = float(np.sqrt(Disc))
                cands = [x for x in ((M - r) / K, (M + r) / K) if 0.15 <= x <= 1.8]
                zz = min(cands, key=lambda x: abs(x - z0[k])) if cands else float(np.clip(M / K, 0.15, 1.8))
            else:
                zz = float(np.clip(M / K, 0.15, 1.8))
            zz = float(np.clip(zz, z0[k] - self.max_dz, z0[k] + self.max_dz))
            z[k] = zz
            prev = np.array([a * zz, b * zz, zz], dtype=np.float64)
        out = np.zeros((4, 3))
        out[0] = pts[0]
        for k in range(3):
            out[k + 1] = [uv[k + 1, 0] * z[k], uv[k + 1, 1] * z[k], z[k]]
        self.last_dbg = {"lens": lens.tolist(), "dz": (z - z0).tolist()}
        return out

    def refine_chain(self, pts: np.ndarray, uv: np.ndarray, lens: np.ndarray) -> Optional[np.ndarray]:
        """返回 (4,3) 修正后的链，或 None（不采用）。"""
        if self.method == "analytic":
            return self.refine_chain_analytic(pts, uv, lens)
        z0 = pts[1:, 2].copy()
        if not np.isfinite(z0).all() or not np.isfinite(pts[0]).all():
            return None
        z = z0.copy()
        base = pts[0]
        best_cost = self._cost(z, z0, uv, base, lens)
        step = self.step
        for _ in range(self.iters):
            for j in range(3):
                for dz in (-step, 0.0, step):
                    t = z.copy()
                    t[j] += dz
                    if not (0.15 <= t[j] <= 1.8):
                        continue
                    c = self._cost(t, z0, uv, base, lens)
                    if c < best_cost - 1e-12:
                        best_cost, z = c, t
            step *= 0.5
        if np.max(np.abs(z - z0)) > self.max_dz:
            return None
        out = np.zeros((4, 3))
        out[0] = base
        for k in range(3):
            out[k + 1] = [uv[k + 1, 0] * z[k], uv[k + 1, 1] * z[k], z[k]]
        self.last_dbg = {"lens": lens.tolist(), "dz": (z - z0).tolist()}
        return out

    # ------------------------------------------------------------------
    def apply(self, p3: np.ndarray, pts: Optional[np.ndarray] = None,
              intr=None) -> Tuple[np.ndarray, int]:
        if not self.enabled or pts is None or intr is None or not intr.is_valid():
            return p3, 0
        pix = np.asarray(pts)
        uv_all = np.column_stack([(pix[:, 0] - intr.cx) / intr.fx,
                                 (pix[:, 1] - intr.cy) / intr.fy])
        out = p3.copy()
        n_ok = 0
        for name, chain in FINGER_CHAINS.items():
            idx = list(chain)
            q = out[idx]
            if not np.isfinite(q).all():
                continue
            meas = np.array([float(np.linalg.norm(q[i + 1] - q[i])) for i in range(3)])
            if not np.isfinite(meas).all() or meas.min() < 0.004:
                continue
            lens = self._prior(name, meas)
            res = self.refine_chain(q, uv_all[idx], lens)
            if res is None:
                continue
            out[idx] = res
            n_ok += 1
        return out, n_ok
