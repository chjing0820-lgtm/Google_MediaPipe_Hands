# -*- coding: utf-8 -*-
"""
hand_teleop —— Gemini 2 + MediaPipe 灵巧手遥操作映射模块
======================================================

对外主要入口：

    from hand_teleop import load_config, TeleopPipeline
    cfg = load_config("config.json")
    pipe = TeleopPipeline(cfg, source="camera")
    pipe.start()
    step = pipe.step()          # StepResult
    print(step.result.to_json())

只想要解算器（比如你自己已有深度图与关键点）：

    from hand_teleop import HandTeleopSolver, Intrinsics
    solver = HandTeleopSolver(load_config("config.json"))
    result = solver.solve(depth_m, landmarks_px, Intrinsics(...), "5_finger")
"""

from .camera import Gemini2Camera, enumerate_devices
from .config import DEFAULT_CONFIG, GESTURE_CLASSES, load_config, save_config
from .depth_sampler import sample_all_landmarks, sample_depth_median
from .detector import MediaPipeHandDetector
from .gesture import (HeuristicGestureClassifier, OnnxGestureClassifier,
                      classify_from_points3d, create_classifier, finger_detail)
from .handpose import (POSE_CN, POSE_FINGERS, classify_handpose, allowed_fingers,
                       pose_label, pinch_ratio)
from .kinematics import (FINGER_CHAINS, FINGER_ORDER, all_finger_angles,
                         backproject, finger_angles, joint_angle, wrist_pose,
                         wrist_rotation)
from .overlay import draw_depth_preview, draw_overlay
from .pipeline import StepResult, TeleopPipeline
from .schema import validate_payload
from .solver import GESTURE_FINGERS, HandTeleopSolver, VALID_GESTURES
from .synthetic import SyntheticHandSource, build_hand
from .types import CameraFrame, Intrinsics, LandmarkResult, TeleopResult

__all__ = [
    "Gemini2Camera", "SyntheticHandSource", "enumerate_devices",
    "TeleopPipeline", "StepResult", "HandTeleopSolver", "Intrinsics",
    "CameraFrame", "LandmarkResult", "TeleopResult",
    "load_config", "save_config", "DEFAULT_CONFIG", "GESTURE_CLASSES",
    "sample_depth_median", "sample_all_landmarks",
    "joint_angle", "finger_angles", "all_finger_angles",
    "backproject", "wrist_pose", "wrist_rotation",
    "MediaPipeHandDetector", "create_classifier", "HeuristicGestureClassifier",
    "OnnxGestureClassifier", "classify_from_points3d", "validate_payload", "draw_overlay",
    "draw_depth_preview", "build_hand", "GESTURE_FINGERS", "FINGER_CHAINS",
    "FINGER_ORDER", "finger_detail", "classify_handpose", "allowed_fingers",
    "POSE_FINGERS", "POSE_CN", "pose_label", "pinch_ratio", "VALID_GESTURES",
]

__version__ = "1.3.0"
