# -*- coding: utf-8 -*-
"""
命令行实时遥操作
================

    python main.py                       # 相机 + MediaPipe，打印 JSON
    python main.py --source synthetic     # 无相机演示（合成手）
    python main.py --show                 # 打开 OpenCV 预览窗口
    python main.py --log logs/teleop.jsonl  # 逐帧落盘，便于回放/训练
    python main.py --gesture 3_finger     # 手动手势覆盖（绕过分类网络）

按 q / Esc 退出预览窗口；Ctrl+C 退出命令行。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from hand_teleop import TeleopPipeline, load_config, validate_payload, VALID_GESTURES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Gemini2 + MediaPipe 灵巧手遥操作映射")
    p.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    p.add_argument("--source", choices=["camera", "synthetic"], default=None,
                   help="数据源，默认用 config 里的设置")
    p.add_argument("--show", action="store_true", help="显示 OpenCV 预览")
    p.add_argument("--frames", type=int, default=0, help="处理帧数上限，0 = 不限")
    p.add_argument("--every", type=int, default=1, help="每 N 帧打印一次 JSON")
    p.add_argument("--log", default="", help="JSONL 输出路径")
    p.add_argument("--gesture", choices=list(VALID_GESTURES), default=None,
                   help="手动手势（覆盖自动识别）")
    p.add_argument("--quiet", action="store_true", help="不打印 JSON，只打印状态行")
    p.add_argument("--ik", choices=["on", "off"], default=None,
                   help="深度约束关节角求解 A/B 开关（覆盖 config.json 的 solver.ik_refine）")
    p.add_argument("--pose", choices=["mediapipe", "rtm"], default=None,
                   help="关键点后端：mediapipe（原链路）或 rtm（RTMDet+RTMPose，需 models/ 下两个 onnx）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    if args.source:
        cfg["source"]["type"] = args.source
    if args.gesture:
        cfg["gesture"]["mode"] = "manual"
        cfg["gesture"]["manual_class"] = args.gesture
    if args.ik:
        cfg.setdefault("solver", {})["ik_refine"] = (args.ik == "on")
    if args.pose:
        pr = cfg.setdefault("pose_refine", {})
        if args.pose == "rtm":
            pr["enabled"], pr["mode"] = True, "full"
        else:
            pr["enabled"] = False

    from hand_teleop import winperf
    try:
        print(f"[runtime] {winperf.apply(cfg)}")
    except Exception as _e:
        print(f"[runtime] 跳过: {_e}")

    pipe = TeleopPipeline(cfg)
    log_f = None
    n = 0
    t_start = time.time()
    try:
        info = pipe.start()
        print(f"[INFO] 数据源：{pipe.source_type} / {info}")
        intr = pipe.source.intrinsics
        if intr is not None:
            print(f"[INFO] 内参（每帧回读）：{intr}")

        if args.log:
            os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
            log_f = open(args.log, "w", encoding="utf-8")

        last_intr = str(intr) if intr is not None else ""
        while True:
            if args.frames and n >= args.frames:
                break
            step = pipe.step(draw=args.show)
            if step is None:
                continue
            n += 1
            payload = step.result.payload

            errs = validate_payload(payload)
            if errs:
                print(f"[SCHEMA] {errs}", file=sys.stderr)

            cur_intr = str(step.frame.intrinsics)
            if cur_intr != last_intr:
                print(f"[INFO] 内参更新：{cur_intr}")
                last_intr = cur_intr

            if log_f is not None:
                log_f.write(json.dumps({"t": step.frame.timestamp_s,
                                        "gesture_conf": step.gesture_conf,
                                        "payload": payload}, ensure_ascii=False) + "\n")

            if not args.quiet and n % max(args.every, 1) == 0:
                print(json.dumps(payload, ensure_ascii=False))
            elif args.quiet:
                hp = payload.get("hand_pose") or {}
                sys.stdout.write(f"\r{payload['status']:<18} valid={payload['valid_landmark_count']:>2} "
                                 f"pose={str(hp.get('class')):<13} gesture={payload['gesture']:<10} "
                                 f"fps={step.fps:5.1f}")
                sys.stdout.flush()

            if args.show:
                cv2.imshow("Gemini2 Hand Teleop", step.annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            elif n % 50 == 0:
                pass
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    except Exception as e:
        print(f"[ERR] {e}")
        sys.stdout.flush()
        os._exit(1)
    finally:
        pipe.close()
        cv2.destroyAllWindows()
        try:
            if log_f is not None:
                log_f.close()
        except Exception:
            pass

    if n:
        print(f"\n[INFO] 共处理 {n} 帧，平均 {n / max(time.time() - t_start, 1e-6):.1f} fps")
    sys.stdout.flush()
    # MediaPipe 退出时会尝试上报统计（无网时阻塞数十秒），直接结束进程
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
