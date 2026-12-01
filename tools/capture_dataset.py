# -*- coding: utf-8 -*-
r"""
手势数据集采集（用于训练/替换分类网络）
=====================================

    python tools\capture_dataset.py

窗口打开后把手放进画面：
    1/2/3/4/5  → 打标签（2_finger … 5_finger，5 = 五指全伸）
    0          → 标签 unknown（握拳/侧掌/遮挡）
    s          → 保存当前样本（jpg + 63 维归一化关键点）
    q / Esc    → 退出

输出：dataset/images/000123.jpg、dataset/samples.npz（features[63], labels[str]）
特征约定与 hand_teleop.gesture.OnnxGestureClassifier 完全一致：
21 点以腕部为原点、最大半径归一化后的 (x,y,0) 拼成 63 维。
r"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hand_teleop import Gemini2Camera, MediaPipeHandDetector, load_config  # noqa: E402

LABEL_KEYS = {ord("1"): "unknown", ord("2"): "2_finger", ord("3"): "3_finger",
              ord("4"): "4_finger", ord("5"): "5_finger", ord("0"): "unknown"}


def features(points_px: np.ndarray) -> np.ndarray:
    pts = points_px - points_px[0]
    scale = float(np.max(np.linalg.norm(pts, axis=1))) or 1.0
    feat = np.zeros((21, 3), dtype=np.float32)
    feat[:, :2] = pts / scale
    return feat.reshape(-1)


def main():
    cfg = load_config(os.path.join(ROOT, "config.json"))
    out = os.path.join(ROOT, "dataset")
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)

    cam = Gemini2Camera(cfg)
    cam.start()
    det = MediaPipeHandDetector(cfg, base_dir=ROOT)
    print("已启动。按 1/2/3/4/5 选择标签，s 保存，q 退出")

    label = "5_finger"
    feats, labels, names = [], [], []
    idx = 0
    try:
        while True:
            f = cam.read()
            if f is None:
                continue
            lms = det.detect(f.color_bgr, f.timestamp_s)
            view = f.color_bgr.copy()
            if lms is not None:
                for k, (u, v) in enumerate(lms.points_px):
                    cv2.circle(view, (int(u), int(v)), 3, (0, 255, 0), -1)
                cv2.putText(view, f"{lms.handedness} {lms.score:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(view, f"label={label}  saved={idx}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("capture dataset", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
            elif key == ord("s") and lms is not None:
                name = f"{idx:06d}"
                cv2.imwrite(os.path.join(img_dir, name + ".jpg"), f.color_bgr)
                feats.append(features(lms.points_px))
                labels.append(label)
                names.append(name)
                idx += 1
                print(f"保存 {name}  label={label}  共 {idx} 条")
    finally:
        cam.close()
        det.close()
        cv2.destroyAllWindows()
        if feats:
            np.savez_compressed(os.path.join(out, "samples.npz"),
                                features=np.stack(feats),
                                labels=np.array(labels),
                                names=np.array(names))
            with open(os.path.join(out, "labels.json"), "w", encoding="utf-8") as fp:
                json.dump({"count": len(labels), "classes": sorted(set(labels))},
                          fp, ensure_ascii=False, indent=2)
            print(f"数据集已保存：{out}\\samples.npz（{len(labels)} 条）")


if __name__ == "__main__":
    main()
