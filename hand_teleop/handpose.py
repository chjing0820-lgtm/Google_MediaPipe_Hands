# -*- coding: utf-8 -*-
"""
常用手势识别（landmark 几何 + MediaPipe 官方 canned 分类器）
=========================================================

业界广泛采用的做法是"关节点特征 → 分类"两条路并行：

1. **几何规则层（本模块主判据）**：用相机坐标系 3D 关键点算每根手指的伸直/蜷曲，
   再加两两指尖距离（拇指-食指捏合）、指尖相对指节的上下方位。所有判据都是
   尺度无关的比值，手掌前后倾斜、远近变化都不影响。这一层能覆盖官方分类器
   没有的类别（OK、捏合、竖中指、无名指/小指单伸、沙卡、摇滚、手枪等）。
2. **官方 canned 分类器（第二判据）**：MediaPipe GestureRecognizer 内置的
   18 类手势（Closed_Fist / Open_Palm / Pointing_Up / Thumb_Up / Thumb_Down /
   Victory / ILY / None / Unknown），由 `models/gesture_recognizer.task` 提供，
   与 HandLandmarker 共用同一套 21 点（实测关键点位置完全一致，0.00 px 偏差）。
   两层一致时抬升置信度；几何层判不出而官方分类器高分时采纳官方结果。

支持的类别（class 字段即下面这些英文标识，`hand_pose.label` 给中文名）：

    open_palm 手掌        fist 握拳           ok OK 手势
    pinch 捏合            victory 剪刀手      pointing_up 食指指上
    pointing_down 食指指下 thumbs_up 竖大拇指  thumbs_down 大拇指向下
    middle_finger 竖中指   ring_finger 仅无名指  pinky_finger 仅小指
    iloveyou 我爱你       rock 摇滚           shaka 沙卡
    gun 手枪              three_fingers 三指   four_fingers 四指
    two_fingers 两指       unknown 未知

每类手势对应的"需要输出关节角的手指"见 POSE_FINGERS：握拳输出五指（便于机械手
闭合），OK/捏合输出拇指+食指，其余输出实际伸出的手指。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .kinematics import FINGER_ORDER

DEFAULT_HANDPOSE = {
    "enabled": True,
    # 拇指尖到食指尖距离 / 手部尺度：OK、捏合的判据（3D 骨架含 Z 偏置，0.68 更贴合真实捏合）
    "pinch_ratio": 0.68,
    # 握拳：食指/中指/无名指/小指的中位弯曲角 ≥ 该值（单指一两个落点误差不影响中位数）
    "fist_curl_deg": 100.0,
    # 但只要有某根手指"明确伸直"（直线度 ≥ 该值），就不算握拳（避免吞掉单指手势）
    "fist_strong_straightness": 0.95,
    # 竖大拇指/拇指向下：四指蜷着时，拇指外展度 ≥ 该值就不判握拳（拇指的"伸"不靠直线度，靠外展）
    "fist_thumb_sep_min": 0.65,
    # 捏合时食指指尖必须离自己 MCP 有一段距离（蜷回掌心的握拳/单指不算）
    "pinch_index_out_min": 0.45,
    # 且食指直线度不能太高（≈1 说明食指是伸直的，属于"指人"而不是捏合）
    "pinch_index_straightness_max": 0.85,
    # 官方 canned 分类器融合开关与阈值
    "canned_enabled": True,
    "canned_min_score": 0.55,
    "canned_override_conf": 0.45,
    # 指尖相对指节"上下"的最小像素差，小于该值视为朝向不明确（按朝上处理）
    "orientation_margin_px": 6.0,
    "min_decided_fingers": 4,
}

# 每类手势需要输出关节角的手指；空元组表示"用实际伸出的手指"（三指/四指/两指）
POSE_FINGERS: Dict[str, Tuple[str, ...]] = {
    "open_palm": ("thumb", "index", "middle", "ring", "pinky"),
    "fist": ("thumb", "index", "middle", "ring", "pinky"),
    "ok": ("thumb", "index"),
    "pinch": ("thumb", "index"),
    "victory": ("index", "middle"),
    "pointing_up": ("index",),
    "pointing_down": ("index",),
    "thumbs_up": ("thumb",),
    "thumbs_down": ("thumb",),
    "middle_finger": ("middle",),
    "ring_finger": ("ring",),
    "pinky_finger": ("pinky",),
    "iloveyou": ("thumb", "index", "pinky"),
    "rock": ("index", "pinky"),
    "shaka": ("thumb", "pinky"),
    "gun": ("thumb", "index"),
    "three_fingers": (),
    "four_fingers": (),
    "two_fingers": (),
    "unknown": (),
}

# 中文标签（GUI / 日志显示用；OpenCV Hershey 字体不支持中文，叠加层仍用英文）
POSE_CN: Dict[str, str] = {
    "open_palm": "手掌",
    "fist": "握拳",
    "ok": "OK",
    "pinch": "捏合",
    "victory": "剪刀手/Yeah",
    "pointing_up": "食指指上",
    "pointing_down": "食指指下",
    "thumbs_up": "竖大拇指",
    "thumbs_down": "大拇指向下",
    "middle_finger": "竖中指",
    "ring_finger": "仅无名指",
    "pinky_finger": "仅小指",
    "iloveyou": "我爱你(ILY)",
    "rock": "摇滚",
    "shaka": "沙卡",
    "gun": "手枪",
    "three_fingers": "三指伸直",
    "four_fingers": "四指伸直",
    "two_fingers": "两指伸直",
    "unknown": "未知",
}

# 官方 canned 类别 → 本模块类别（None/Unknown 无映射）
CANNED_TO_POSE: Dict[str, str] = {
    "Closed_Fist": "fist",
    "Open_Palm": "open_palm",
    "Pointing_Up": "pointing_up",
    "Thumb_Up": "thumbs_up",
    "Thumb_Down": "thumbs_down",
    "Victory": "victory",
    "ILY": "iloveyou",
}

POSE_CLASSES = tuple(POSE_FINGERS.keys())

# 拇指尖 / 食指尖 / 掌宽用的关键点编号
_T_TIP, _I_TIP, _I_MCP, _T_MCP = 4, 8, 5, 2
_PALM_A, _PALM_B = 5, 17


def _finite(p: np.ndarray) -> bool:
    return bool(np.isfinite(p).all())


def hand_metrics(points3d: np.ndarray) -> Optional[dict]:
    """
    尺度无关的手部几何特征。

    scale 取"掌宽"与"腕→中指根"折半的较大者：握拳/竖拇指时掌宽会被压得很小，
    单用掌宽做分母会把比值放大到 5–7 倍（实测），改用双尺度取大更稳。
    """
    p0, p4, p5, p8, p9, p13, p17 = points3d[[0, _T_TIP, _PALM_A, _I_TIP, 9, 13, _PALM_B]]
    if not all(_finite(p) for p in (p0, p4, p5, p8, p9, p13, p17)):
        return None
    width = float(np.linalg.norm(p5 - p17))
    length = float(np.linalg.norm(p9 - p0))
    scale = max(width, 0.6 * length)
    if scale < 1e-6:
        return None
    center = (p0 + p5 + p9 + p13 + p17) / 5.0
    tips = points3d[[8, 12, 16, 20]]
    if not np.isfinite(tips).all():
        return None
    compact = float(np.mean(np.linalg.norm(tips - center, axis=1)) / scale)
    return {"scale": scale,
            "ratio": float(np.linalg.norm(p4 - p8) / scale),
            "spread_thumb": float(np.linalg.norm(p4 - center) / scale),
            "spread_index": float(np.linalg.norm(p8 - center) / scale),
            # 食指指尖离自己 MCP 的伸出度：捏合时食指虽弯但指尖仍向前，蜷回掌心的不算
            "index_out": float(np.linalg.norm(p8 - p5) / scale),
            "compact": compact}


def pinch_geometry(points3d: np.ndarray) -> Optional[dict]:
    """捏合几何特征（兼容旧接口）：拇指-食指指尖距离比 + 指尖伸出度。"""
    return hand_metrics(points3d)


def pinch_ratio(points3d: np.ndarray) -> Optional[float]:
    """拇指尖-食指尖距离 / 掌宽；点无效时返回 None。"""
    g = pinch_geometry(points3d)
    return None if g is None else g["ratio"]


def _tip_is_up(pts_px: np.ndarray, tip: int, base: int, margin: float,
               points3d: Optional[np.ndarray] = None, scale: Optional[float] = None) -> Tuple[bool, float]:
    """指尖是否在指节上方（优先用 3D 尺度无关高度差，回退到图像像素差）。返回 (是否朝上, 归一化把握度)。"""
    if (points3d is not None and scale is not None and scale > 1e-6
            and _finite(points3d[tip]) and _finite(points3d[base])):
        # 相机坐标系 Y 向下：base.y - tip.y > 0 表示指尖朝上
        dy_rel = float(points3d[base][1] - points3d[tip][1]) / float(scale)
        if abs(dy_rel) < 0.12:
            return True, 0.0
        return dy_rel > 0, float(min(1.0, abs(dy_rel) / 0.45))
    dv = float(pts_px[base][1]) - float(pts_px[tip][1])
    if abs(dv) < margin:
        return True, 0.0
    return dv > 0, float(min(1.0, abs(dv) / (3.0 * margin)))


def _unknown(reason: str, decided: int, ratio: Optional[float]) -> dict:
    return {"pose": "unknown", "confidence": 0.15, "reason": reason,
            "extended": [], "folded": [], "decided": decided,
            "pinch_ratio": ratio, "canned": None, "canned_score": 0.0,
            "source": "geometry"}


def classify_handpose(points3d: np.ndarray, points_px: np.ndarray, detail: dict,
                      cfg: dict, canned: Optional[str] = None,
                      canned_score: float = 0.0) -> dict:
    """
    单帧手势判定。

    参数
    ----
    points3d : (21,3) 相机坐标（无效点为 NaN）
    points_px: (21,2) 像素坐标（只用于"朝上/朝下"方位判断）
    detail   : `gesture.finger_detail()` 的返回值（复用 3D 伸直/蜷曲判定）
    canned / canned_score : MediaPipe 官方 canned 分类器结果（可空）
    """
    hp = {**DEFAULT_HANDPOSE, **(cfg.get("handpose") or {})}
    pts_px = np.asarray(points_px, dtype=np.float64).reshape(21, 2)
    geo = pinch_geometry(points3d)
    ratio = None if geo is None else geo["ratio"]

    decided = sum(1 for n in FINGER_ORDER if detail.get(n))
    ext = [n for n in FINGER_ORDER if detail.get(n) and detail[n]["extended"]]
    fold = [n for n in FINGER_ORDER if detail.get(n) and detail[n]["folded"]]

    if decided < int(hp["min_decided_fingers"]):
        out = _unknown("too_few_fingers", decided, ratio)
        out["canned"] = canned
        out["canned_score"] = round(float(canned_score), 3)
        return _fuse_canned(out, hp)

    # 基础置信度：能判的五指"果断程度"均值
    dec_vals = [detail[n]["decisiveness"] for n in FINGER_ORDER if detail.get(n)]
    base_conf = float(np.clip(np.mean(dec_vals), 0.35, 1.0)) if dec_vals else 0.35

    pose = "unknown"
    reason = ""
    conf = base_conf

    # ---- 第一优先：握拳（取四指中位弯曲角，抗单指落点误差）----
    # 只伸一根指时其余指也蜷着、中位 curl 同样高，所以还要求没有"明确伸直"的手指
    four = ("index", "middle", "ring", "pinky")
    curls4 = [detail[n]["curl"] for n in four if detail.get(n)]
    median_curl = float(np.median(curls4)) if curls4 else 0.0
    strong_ext = [n for n in four if detail.get(n) and detail[n]["extended"]
                  and detail[n]["straightness"] >= float(hp["fist_strong_straightness"])]
    others_open = sum(1 for n in ("middle", "ring", "pinky")
                      if detail.get(n) and detail[n]["extended"])
    index_curled = bool(detail.get("index") and not detail["index"]["extended"])
    index_straight = float(detail["index"]["straightness"]) if detail.get("index") else 1.0
    pinch_hit = (ratio is not None and ratio <= float(hp["pinch_ratio"])
                 and decided >= 4 and index_curled
                 and index_straight <= float(hp["pinch_index_straightness_max"])
                 and geo is not None and geo["index_out"] >= float(hp["pinch_index_out_min"]))

    thumb_abducted = bool(
        detail.get("thumb") and detail["thumb"]["extended"]
        and detail["thumb"].get("thumb_sep") is not None
        and float(detail["thumb"]["thumb_sep"]) >= float(hp["fist_thumb_sep_min"])
    )
    # 只伸拇指（其余四指蜷）= 竖大拇指/拇指向下：不能被握拳分支先截走
    thumb_only = (len(ext) == 1 and ext[0] == "thumb")

    if len(ext) == 0 and len(fold) >= 4:
        pose, reason = "fist", "no finger extended"
        conf = max(base_conf, 0.75)
    elif (len(curls4) >= 4 and median_curl >= float(hp["fist_curl_deg"])
            and not strong_ext and len(ext) <= 2
            and not thumb_only and not thumb_abducted):
        pose, reason = "fist", "median curl %.0f deg, no strongly extended finger" % median_curl
        conf = max(base_conf, 0.75)

    # ---- OK / 捏合：靠拇指-食指指尖距离，不能用"食指望伸直"判 ----
    elif pinch_hit and others_open >= 2:
        pinch_margin = float(np.clip(1.0 - ratio / float(hp["pinch_ratio"]), 0.0, 1.0))
        pose, reason = "ok", "thumb_index_pinch + %d fingers open" % others_open
        conf = max(base_conf, 0.55 + 0.45 * pinch_margin)
    elif pinch_hit and others_open == 0 and (geo is None or geo["compact"] >= 0.72):
        pinch_margin = float(np.clip(1.0 - ratio / float(hp["pinch_ratio"]), 0.0, 1.0))
        pose, reason = "pinch", "thumb_index_pinch, others folded"
        conf = max(base_conf, 0.5 + 0.45 * pinch_margin)

    # ---- 单指 ----
    elif len(ext) == 1:
        only = ext[0]
        sc = None if geo is None else geo.get("scale")
        if only == "thumb":
            up, g = _tip_is_up(pts_px, _T_TIP, _T_MCP, float(hp["orientation_margin_px"]),
                               points3d=points3d, scale=sc)
            pose = "thumbs_up" if up else "thumbs_down"
            reason = "thumb only, tip %s" % ("up" if up else "down")
            conf = 0.6 * base_conf + 0.4 * g
        elif only == "index":
            up, g = _tip_is_up(pts_px, _I_TIP, _I_MCP, float(hp["orientation_margin_px"]),
                               points3d=points3d, scale=sc)
            pose = "pointing_up" if up else "pointing_down"
            reason = "index only, tip %s" % ("up" if up else "down")
            conf = 0.6 * base_conf + 0.4 * g
        elif only == "middle":
            pose, reason = "middle_finger", "middle only"
        elif only == "ring":
            pose, reason = "ring_finger", "ring only"
        else:
            pose, reason = "pinky_finger", "pinky only"

    # ---- 五指全伸 ----
    elif len(ext) == 5:
        pose, reason = "open_palm", "all five extended"

    # ---- 组合类 ----
    else:
        s = frozenset(ext)
        combos = {
            frozenset(("index", "middle")): ("victory", "index+middle"),
            frozenset(("thumb", "index", "pinky")): ("iloveyou", "thumb+index+pinky"),
            frozenset(("index", "pinky")): ("rock", "index+pinky"),
            frozenset(("thumb", "pinky")): ("shaka", "thumb+pinky"),
            frozenset(("thumb", "index")): ("gun", "thumb+index"),
        }
        if s in combos:
            pose, reason = combos[s]
        elif len(ext) == 4:
            pose, reason = "four_fingers", "four extended"
        elif len(ext) == 3:
            pose, reason = "three_fingers", "three extended"
        elif len(ext) == 2:
            pose, reason = "two_fingers", "two extended"

    out = {"pose": pose, "confidence": float(np.clip(conf, 0.15, 1.0)),
           "reason": reason, "extended": list(ext), "folded": list(fold),
           "decided": decided, "pinch_ratio": (None if ratio is None else round(ratio, 4)),
           "pinch_spread": (None if geo is None else
                            [round(geo["spread_thumb"], 4), round(geo["spread_index"], 4)]),
           "compact": (None if geo is None else round(geo["compact"], 4)),
           "canned": canned, "canned_score": round(float(canned_score), 3),
           "source": "geometry"}
    return _fuse_canned(out, hp)


_GENERIC_POSES = frozenset(("unknown", "two_fingers", "three_fingers", "four_fingers"))


def _fuse_canned(out: dict, hp: dict) -> dict:
    """
    与官方 canned 分类器融合：
    - 两者一致 → source=fused，置信度 +0.10；
    - 几何判不出、置信度低、或只落入泛化计指类（two/three/four_fingers）而官方分类器高分
      (≥ canned_strong_score) → 采纳官方语义类；
    - 几何给出了明确专有类（ok/pinch/gun/rock/shaka 等）→ 以 3D 几何为准。
    """
    if not bool(hp.get("canned_enabled", True)):
        return out
    canned = out.get("canned")
    if not canned or canned in ("None", "Unknown"):
        return out
    mapped = CANNED_TO_POSE.get(canned)
    if mapped is None:
        return out
    score = float(out.get("canned_score") or 0.0)
    strong_score = float(hp.get("canned_strong_score", 0.70))

    if out["pose"] == mapped:
        out["confidence"] = float(min(1.0, max(out["confidence"], score) + 0.10))
        out["source"] = "fused"
    elif (out["pose"] == "unknown" or out["confidence"] < float(hp["canned_override_conf"])) \
            and score >= float(hp["canned_min_score"]):
        out["pose"] = mapped
        out["confidence"] = float(np.clip(score, 0.15, 1.0))
        out["source"] = "canned"
        out["reason"] = f"canned={canned}({score:.2f}) override"
    elif out["pose"] in _GENERIC_POSES and score >= strong_score:
        out["pose"] = mapped
        out["confidence"] = float(np.clip(score, 0.15, 1.0))
        out["source"] = "canned"
        out["reason"] = f"canned={canned}({score:.2f}) over generic {out['pose']}"
    return out


def allowed_fingers(pose: str, extended: Optional[list] = None) -> Tuple[str, ...]:
    """手势 → 需要输出关节角的手指。三/四/两指用实际伸出的那几根。"""
    fixed = POSE_FINGERS.get(pose, ())
    if fixed:
        return tuple(fixed)
    if pose in ("three_fingers", "four_fingers", "two_fingers") and extended:
        return tuple(n for n in FINGER_ORDER if n in extended)
    return ()


def pose_label(pose: str) -> str:
    return POSE_CN.get(pose, pose)
