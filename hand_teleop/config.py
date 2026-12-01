# -*- coding: utf-8 -*-
"""
参数配置
=========

所有可调参数集中在 DEFAULT_CONFIG，config.json 只需写出想覆盖的字段，
加载时按层深合并。约束项（深度范围 0.2–1.5 m、5×5 邻域、最少 8 个有效像素）
在代码里同时做了硬校验，防止误配把规范改坏。
"""

from __future__ import annotations

import copy
import json
import os

# 与遥操作规范绑定的硬约束
HARD_Z_MIN = 0.2      # m
HARD_Z_MAX = 1.5      # m
HARD_PATCH_RADIUS = 2  # 5x5
HARD_MIN_VALID_PIXELS = 8

DEFAULT_CONFIG = {
    # 深度查询
    "depth": {
        "z_min": HARD_Z_MIN,
        "z_max": HARD_Z_MAX,
        "patch_radius": HARD_PATCH_RADIUS,
        "min_valid_pixels": HARD_MIN_VALID_PIXELS,
        # 边缘修复：手很近时腕点/指节常落在轮廓边缘，5×5 无有效深度。
        # 只在原位置拿不到可信深度时才启用，且要求与整手深度中值相差 < tol。
        "edge_repair": True,
        "edge_repair_tol_m": 0.12,
        "repair_step_px": 2,
        "repair_max_shift_px": 8,
        "repair_radius": 3,        # 兜底 7×7
        # 深度时序中值：同一关键点跨帧取中值，压掉深度图逐帧抖动（0/1 关闭）
        "temporal_window": 5,
        "temporal_max_jump_m": 0.05,
        # 指尖深度缺失时，用 pip→dip 的线性延长补 TIP 的 Z（只补 Z，不动像素）
        "tip_extrapolate": True,
        # 腕点/拇指根落在袖子边缘时，用 4 个 MCP 拟合掌面外推补 Z
        "palm_plane_fill": True,
        "palm_plane_tol_m": 0.10,
        "palm_plane_resid_m": 0.03,
    },
    # 深度前置处理（利用 Gemini 2 硬件 D2C 深度图辅助 MediaPipe 检测）
    "depth_preproc": {
        "background_suppress": False, # 默认关：避免灰边裁切破坏自然 RGB 特征；深度门控改在检测后做
        "fg_margin_m": 0.28,          # 锁定手后，前景截止深度 = z_hand + fg_margin_m
        "fg_dilate_px": 15,           # 前景保护膨胀半径（像素）
        "bg_blend": 0.80,             # 背景向中性灰衰减比例
        "roi_enabled": False,         # 深度自适应 ROI 裁剪（远距离 0.8–1.2m 手变小时可开启）
        "roi_hand_size_m": 0.36,
        "roi_min_px": 224,
        "roi_smooth": 0.25,
        "roi_deadband_px": 10.0,
    },
    # 关键点一欧元滤波：低速强平滑 / 快速移动不拖影
    "landmark_filter": {
        "enabled": True,
        "min_cutoff": 1.5,        # Hz，越小越平滑；1.5 在压抖与跟手之间更均衡
        "beta": 0.8,              # 速度增益：手快动时更快放宽，减少滞后
        "d_cutoff": 1.0,
        "reset_jump_px": 60.0,    # 单帧跳变超过该像素数 → 重置（换手）
    },
    # 输出精度
    "output": {
        "position_decimals": 4,   # m，0.1 mm
        "angle_decimals": 2,      # deg
    },
    # 解算器行为
    "solver": {
        "degenerate_sin": 0.05,   # 0-5 / 0-17 夹角正弦小于该值 → 腕部姿态置 null
        # 深度约束的关节角求解（IK refine）：可 A/B。详见 hand_teleop/ik.py
        "ik_refine": True,
        "ik_iters": 10,
        "ik_step_m": 0.02,
        "ik_len_blend": 1.0,
        "ik_len_max_ratio": 0.25,
        "ik_reg": 0.02,
        "ik_max_dz_m": 0.06,
        "ik_method": "analytic",   # analytic（解析解，快）/ descent（坐标下降，慢）
    },
    # 时序平滑（可选，默认关闭以保证逐帧输出与规范完全一致）
    "smoothing": {
        "enabled": False,
        "alpha": 0.5,
    },
    # 相机
    "camera": {
        "width": 640,
        "height": 480,
        "fps": 30,
        "color_format": "MJPG",
        "timeout_ms": 45,
        "warmup_frames": 5,
        # 停帧 / 低帧率自愈（USB2.0 下彩色流偶发跌到 15 fps 或停住）
        "auto_restart": True,
        "restart_after_miss": 20,
        "min_fps_restart": 18.0,
        "max_restarts": 5,
        # 激光/红外结构光投射器：弱纹理表面（皮肤、白墙）没有它深度会大面积缺失
        "laser": {
            "enabled": True,
            "energy_level": "auto",   # "auto" = 自动选近场推荐档位；0 = 保持设备原档；1..8 = 指定档位
        },
        # Gemini 2 硬件/轻量深度滤波（不动硬件 D2C 对齐）
        "depth_filter": {
            "hardware_enabled": True, # 自动开启设备支持的软滤波/硬去噪
            "hole_fill_px": 0,        # 默认 0（零拷贝热路径）；强空洞场景可设为 3
        },
    },
    # MediaPipe
    "mediapipe": {
        "max_hands": 1,
        "model_complexity": 1,
        "model_path": "models/hand_landmarker.task",
        # gesture：GestureRecognizer（官方 18 类 canned 手势 + 同一套 21 点，推荐）
        # landmarker：只用 HandLandmarker（无 canned 结果）
        "backend": "gesture",
        "gesture_model_path": "models/gesture_recognizer.task",
        "min_detection_confidence": 0.5,
        "min_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        # 检测输入降采样：640×480 → 320×240，检测耗时约减半，关键点再放大回原图
        # 置 0 表示按原始分辨率检测
        "input_width": 0,
        "input_height": 0,
        # 异步推理：推理线程独立，主循环只取最新结果（同步模式会把整条链路拖到 15 fps）
        "async": True,
        "max_landmark_age_ms": 150.0,
    },
    # 常用手势识别（见 handpose.py：3D 几何规则 + 2D 交叉校验 + 官方 canned 融合）
    "handpose": {
        "enabled": True,
        # 手势判定用的 3D 来源：
        #   depth = Gemini 2 硬件 D2C 深度反投影（有真实米制尺度，reach/外展度才算得准）
        #   world = MediaPipe world landmarks（无真实尺度，遮挡时指尖偏差大）
        "pose_source": "depth",
        "use_world_landmarks": False, # 兼容旧字段，仅 pose_source 缺失时回退使用
        "pinch_ratio": 0.68,          # 拇指尖-食指尖距离/手部尺度 ≤ 该值 → 捏合类
        "pinch_index_out_min": 0.45,  # 捏合时食指指尖离自己 MCP 的最小伸出度
        "pinch_index_straightness_max": 0.85,  # 食指太直（指人）就不算捏合
        "fist_curl_deg": 100.0,       # 四指中位弯曲角 ≥ 该值 → 握拳
        "fist_strong_straightness": 0.95,  # 有手指"明确伸直"时不判握拳
        "canned_enabled": True,       # 是否用官方 canned 结果做第二判据
        "canned_min_score": 0.55,     # 官方结果单独采纳的最低分
        "canned_override_conf": 0.45, # 几何置信度低于该值时才允许被官方结果覆盖
        "canned_strong_score": 0.70,  # 几何仅落入泛化计指类时，官方高分可覆盖
        "orientation_margin_px": 6.0, # 指尖相对指节的上下最小像素差
        "min_decided_fingers": 4,     # 至少几根指能判才出手势
        "min_valid_points": 16,       # 深度有效点少于此值时冻结手势（避免跳变）
    },
    # 手势分类
    "gesture": {
        "engine": "geometry3d",  # geometry3d（3D 指节几何）/ onnx（训练网络）
        "mode": "auto",          # auto = 按 engine；manual = 用 manual_class
        "manual_class": "5_finger",
        "onnx_model": "",        # 留空则使用几何判定
        "temporal_window": 5,    # 手势多数投票窗口（帧），1 = 不投票
        # 规范类别只有 2–5 指；置 true 时额外支持"只伸食指"→ 1_finger
        "allow_single_finger": True,
    },
    # 3D 手势判定阈值（伸直/蜷曲）
    "gesture3d": {
        "cross_2d": True,             # 用 2D 像素判据交叉校验 3D：缺深度时兜底、冲突时纠偏
        "extend_straightness": 0.90,   # 指尖/指根直线度 ≥ 该值算伸直
        "extend_curl_deg": 60.0,       # 且 PIP/DIP 平均弯曲 ≤ 该值
        "extend_reach_ratio": 1.45,    # 或指尖距腕/指根距腕 ≥ 该值（尺度无关）
        "reach_min_straightness": 0.80,
        "fold_straightness": 0.72,     # ≤ 该值算蜷曲
        "fold_curl_deg": 75.0,
        "min_extended": 2,
    },
    # 数据源（GUI / CLI 用）
    "source": {
        "type": "camera",        # camera / synthetic
        "synthetic_speed": 1.0,
        "synthetic_invalid": [],  # 演示无效关键点，例如 [20]
    },
    # Windows 低延迟运行时（见 hand_teleop/winperf.py；high_perf=false 完全不碰系统设置）
    "runtime": {
        "high_perf": True,           # 退出 Win11 效率模式 EcoQoS + 提进程优先级
        "bind_pcores": True,         # 采集/推理线程绑 P-core（大小核平台）
        "worker_priority": "above_normal",   # normal / above_normal / high / highest
    },
}

GESTURE_CLASSES = ("2_finger", "3_finger", "4_finger", "5_finger", "unknown")


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = _merge(cfg, json.load(f))
    # 硬约束校验：范围/邻域/最少像素不允许超出规范
    d = cfg["depth"]
    d["z_min"] = max(float(d["z_min"]), HARD_Z_MIN)
    d["z_max"] = min(float(d["z_max"]), HARD_Z_MAX)
    if d["z_max"] <= d["z_min"]:
        d["z_min"], d["z_max"] = HARD_Z_MIN, HARD_Z_MAX
    d["patch_radius"] = int(d["patch_radius"])
    if d["patch_radius"] != HARD_PATCH_RADIUS:
        d["patch_radius"] = HARD_PATCH_RADIUS
    d["min_valid_pixels"] = max(int(d["min_valid_pixels"]), HARD_MIN_VALID_PIXELS)
    return cfg


def save_config(cfg: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


