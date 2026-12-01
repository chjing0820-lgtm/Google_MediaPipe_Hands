# -*- coding: utf-8 -*-
"""
离线手势识别验证
================

对一组手型照片跑 MediaPipe（与真机同一条链路）+ 平面深度（0.60 m），
输出每张图的 hand_pose 类别，并拼成一张对照图。

    python tools\check_handpose.py                  # 默认 6 张样本
    python tools\check_handpose.py a.jpg b.jpg      # 指定图片
    python tools\check_handpose.py --out Log/pose_grid.jpg

注意：这里用平面深度替代真实深度，只用于验证"关键点 → 手势"这一段；
食指正对镜头（透视缩短）时会与真机 3D 结果有偏差，真机以实际深度为准。
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hand_teleop import load_config, Intrinsics  # noqa: E402
from hand_teleop.detector import MediaPipeHandDetector  # noqa: E402
from hand_teleop.gesture import finger_detail  # noqa: E402
from hand_teleop.handpose import classify_handpose, pose_label  # noqa: E402

SAMPLES = ["Log/hand_bench.jpg", "Log/bench_peace.jpg", "Log/bench_point.jpg",
           "Log/bench_thumb.jpg", "Log/bench_fist.jpg", "Log/bench_ok.jpg"]

PANEL_W, PANEL_H = 320, 320


def classify_image(det, cfg, path):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    lm = det.detect(img, 0.0)
    if lm is None:
        return {"path": path, "img": img, "pose": "unknown", "conf": 0.0,
                "label": pose_label("unknown"), "canned": "", "landmark": None}
    pts = lm.points_px.astype(np.float64)
    if lm.world_3d is not None:
        p3 = lm.world_3d
    else:
        # 平面深度 0.6 m + 与图像尺寸匹配的虚拟内参
        fx, fy = 600.0 * w / 640.0, 600.0 * h / 480.0
        p3 = np.stack([(pts[:, 0] - w / 2.0) * 0.6 / fx,
                       (pts[:, 1] - h / 2.0) * 0.6 / fy,
                       np.full(21, 0.6)], axis=1)
    detail = finger_detail(p3, cfg)
    res = classify_handpose(p3, pts, detail, cfg,
                            canned=lm.canned or "", canned_score=lm.canned_score)
    return {"path": path, "img": img, "pose": res["pose"], "conf": res["confidence"],
            "label": pose_label(res["pose"]), "canned": f"{lm.canned}:{lm.canned_score:.2f}",
            "reason": res["reason"], "landmark": lm}


def draw_panel(item):
    img = cv2.resize(item["img"], (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    if item.get("landmark") is not None:
        sx = PANEL_W / item["img"].shape[1]
        sy = PANEL_H / item["img"].shape[0]
        pts = item["landmark"].points_px * [sx, sy]
        for k in range(21):
            cv2.circle(img, (int(pts[k][0]), int(pts[k][1])), 3, (0, 220, 0), -1)
    bar = np.zeros((44, PANEL_W, 3), dtype=np.uint8)
    cv2.putText(bar, item["pose"], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(bar, f"conf {item['conf']:.2f}  canned {item['canned']}", (8, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 220, 170), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", default=None)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "Log", "handpose_samples.jpg"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    files = args.images or SAMPLES
    items = []
    for rel in files:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        det = MediaPipeHandDetector(cfg, base_dir=ROOT)
        item = classify_image(det, cfg, path)
        det.close()
        if item is None:
            print(f"[WARN] 读不到 {path}")
            continue
        print(f"{os.path.basename(path):<22} pose={item['pose']:<14} conf={item['conf']:.2f} "
              f"canned={item['canned']}")
        items.append(item)
    if not items:
        return 1

    panel = draw_panel(items[0])
    for item in items[1:]:
        panel = np.hstack([panel, draw_panel(item)])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, panel)
    print(f"写出 {args.out}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
