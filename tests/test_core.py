# -*- coding: utf-8 -*-
"""
核心算法自检（不依赖相机 / MediaPipe / GUI）
===========================================

直接运行：  python tests\test_core.py
覆盖：深度邻域中值规则、反投影、关节角、手势门控、腕部位姿、JSON 规范、
      合成数据端到端精度（3D 误差 / 角度误差）。
"""

from __future__ import annotations

import copy
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hand_teleop import (HandTeleopSolver, Intrinsics, SyntheticHandSource,  # noqa: E402
                         all_finger_angles, backproject, joint_angle, load_config,
                         sample_depth_median, validate_payload, wrist_rotation)
from hand_teleop.config import DEFAULT_CONFIG  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name}  {detail}")
        FAILS.append(name)


def approx(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def test_depth_rules():
    print("== 步骤1 深度查询规则 ==")
    depth = np.full((480, 640), 0.60, dtype=np.float32)

    z, cnt = sample_depth_median(depth, 320, 240)
    check("平坦 0.6 m → 中值 0.6、25 像素", approx(z, 0.60, 1e-6) and cnt == 25, f"{z},{cnt}")

    d2 = depth.copy()
    d2[238:241, 318:321] = 0.0        # 9 个洞，剩 16 个有效
    z2, cnt2 = sample_depth_median(d2, 320, 240)
    check("9 个零值仍有效（16≥8）", approx(z2, 0.60, 1e-6) and cnt2 == 16, f"{z2},{cnt2}")

    d3 = depth.copy()
    d3[238:243, 318:323] = 0.0        # 5×5 全洞
    z3, cnt3 = sample_depth_median(d3, 320, 240)
    check("邻域全 0 → invalid", z3 is None and cnt3 == 0, f"{z3},{cnt3}")

    d4 = depth.copy()
    d4[238:241, 318:321] = 2.0        # 越界 1.5 m
    z4, cnt4 = sample_depth_median(d4, 320, 240)
    check("1.6→2.0 m 越界值被剔除", approx(z4, 0.60, 1e-6) and cnt4 == 16, f"{z4},{cnt4}")

    z5, cnt5 = sample_depth_median(depth, -5, 700)
    check("越界像素 → invalid", z5 is None and cnt5 == 0)

    d6 = depth.copy()
    d6[238:241, 318:321] = 0.15       # 太近
    z6, _ = sample_depth_median(d6, 320, 240)
    check("0.15 m 被剔除（下限 0.2）", approx(z6, 0.60, 1e-6), f"{z6}")


def test_backprojection():
    print("== 步骤2 反投影 ==")
    intr = Intrinsics(fx=600, fy=600, cx=320, cy=240, width=640, height=480)
    p = backproject(intr.cx, intr.cy, 0.5, intr.fx, intr.fy, intr.cx, intr.cy)
    check("主点 → (0,0,Z)", np.allclose(p, [0, 0, 0.5]), str(p))
    p2 = backproject(intr.cx + 10, intr.cy - 20, 0.5, intr.fx, intr.fy, intr.cx, intr.cy)
    check("(+10,-20)px @0.5m", np.allclose(p2, [10 * 0.5 / 600, -20 * 0.5 / 600, 0.5]), str(p2))


def test_joint_angle():
    print("== 步骤3 关节角定义 ==")
    a, b, c = np.array([0, 0, 0.]), np.array([0, 0.05, 0.]), np.array([0, 0.10, 0.])
    check("伸直链 → 0°", approx(joint_angle(a, b, c), 0, 1e-6))
    c2 = np.array([0, 0.05, 0.05])
    check("直角 → 90°", approx(joint_angle(a, b, c2), 90, 1e-6), str(joint_angle(a, b, c2)))
    c3 = np.array([0, 0.03, 0.02])
    check("钝角链角度在 (0,180)", 0 <= joint_angle(a, b, c3) <= 180)


def test_rotation():
    print("== 步骤5 腕部旋转矩阵 ==")
    p0 = np.array([0., 0., 0.6])
    p5 = p0 + np.array([-0.03, 0.08, 0.])
    p9 = p0 + np.array([0.0, 0.09, 0.])
    p17 = p0 + np.array([0.04, 0.06, 0.])
    R = wrist_rotation(p0, p5, p9, p17)
    check("R 非空", R is not None)
    R3 = R[:3, :3]
    check("R 正交", np.allclose(R3.T @ R3, np.eye(3), atol=1e-9), str(R3.T @ R3))
    check("det(R)=+1", approx(np.linalg.det(R3), 1.0, 1e-9), str(np.linalg.det(R3)))
    check("平移=腕部坐标", np.allclose(R[:3, 3], p0))
    check("y 轴与 0-9 同向", np.allclose(R3[:, 1], (p9 - p0) / np.linalg.norm(p9 - p0), atol=1e-9))

    # 掌面退化：0-5 与 0-17 共线
    p17_bad = p0 + np.array([-0.06, 0.16, 0.])
    check("退化掌面 → None",
          wrist_rotation(p0, p5, p9, p17_bad, degenerate_sin=0.05) is None)


def test_end_to_end(cfg):
    print("== 端到端：合成深度 → 3D → 角度 → 位姿 ==")
    src = SyntheticHandSource(cfg)
    solver = HandTeleopSolver(cfg)
    frame, lms = src.render(0.0)
    gt = src.last_gt

    res = solver.solve(frame.depth_m, lms.points_px, frame.intrinsics, "5_finger")
    payload = res.payload
    errs = validate_payload(payload)
    check("JSON 通过规范校验", not errs, str(errs))
    check("status=ok", payload["status"] == "ok", payload["status"])
    check("valid_landmark_count=21", payload["valid_landmark_count"] == 21,
          payload["valid_landmark_count"])

    # 3D 误差（1 mm 深度噪声 + 像素取整）
    est = np.array([p["xyz"] for p in res.diag["points"]], dtype=float)
    err3d = np.linalg.norm(est - gt, axis=1)
    check("关键点 3D 误差 < 3 mm", float(err3d.max()) < 0.003, f"max={err3d.max()*1000:.2f}mm")

    # 角度与"真值点算出的角度"一致。
    # 合成深度在 25 个邻域像素上叠了 σ=1 mm 噪声，0.6 m 处约 1 px≈1 mm，
    # 25 mm 指节上 1 mm 的深度偏差会带来 ≈2° 的角度抖动，故容差取 1.5°；
    # 这一步验证的是"深度→3D→角度"的几何链路，而不是深度噪声水平。
    gt_angles = all_finger_angles(gt)
    for name in ("thumb", "index", "middle", "ring", "pinky"):
        got = payload["finger_angles"][name]
        want = gt_angles[name]
        check(f"{name} 三关节误差 < 1.5°",
              all(approx(got[j], want[j], 1.5) for j in ("mcp", "pip", "dip")),
              f"{got} vs {want}")

    # 腕部位置（允许 3 mm 邻域噪声）
    wp = payload["wrist_pose"]
    check("腕部位置误差 < 3 mm", all(approx(wp["position"][k], gt[0][i], 0.003)
                                for k, i in zip(("x", "y", "z"), (0, 1, 2))),
          f"{wp['position']} vs {gt[0]}")

    # 手势门控
    res2 = solver.solve(frame.depth_m, lms.points_px, frame.intrinsics, "2_finger")
    fa = res2.payload["finger_angles"]
    check("2_finger 只输出拇指+食指",
          fa["thumb"] is not None and fa["index"] is not None
          and fa["middle"] is None and fa["ring"] is None and fa["pinky"] is None)
    res3 = solver.solve(frame.depth_m, lms.points_px, frame.intrinsics, "3_finger")
    fa3 = res3.payload["finger_angles"]
    check("3_finger 输出到中指", fa3["middle"] is not None and fa3["ring"] is None)

    # unknown
    resu = solver.solve(frame.depth_m, lms.points_px, frame.intrinsics, "unknown")
    check("unknown → gesture_unknown 且角度全 null",
          resu.payload["status"] == "gesture_unknown"
          and all(resu.payload["finger_angles"][n] is None
                  for n in ("thumb", "index", "middle", "ring", "pinky")))
    check("unknown JSON 仍合规", not validate_payload(resu.payload))

    # invalid 关键点（小指 TIP）：严格模式下按规范判 invalid
    cfg2 = load_config(None)
    cfg2["source"]["synthetic_invalid"] = [20]
    cfg2["depth"]["edge_repair"] = False      # 关闭边缘修复，验证规范路径
    cfg2["depth"]["tip_extrapolate"] = False  # 关闭指尖外推，验证 TIP 缺失即 null
    src2 = SyntheticHandSource(cfg2)
    frame2, lms2 = src2.render(0.0)
    solver_strict = HandTeleopSolver(cfg2)
    res_bad = solver_strict.solve(frame2.depth_m, lms2.points_px, frame2.intrinsics, "5_finger")
    check("小指 TIP invalid → 小指 null",
          res_bad.payload["finger_angles"]["pinky"] is None)
    check("valid_landmark_count=20", res_bad.payload["valid_landmark_count"] == 20)
    check("其余指不受影响", res_bad.payload["finger_angles"]["index"] is not None)

    # 全部深度为 0 → insufficient_depth
    zeros = np.zeros_like(frame.depth_m)
    res_z = solver.solve(zeros, lms.points_px, frame.intrinsics, "5_finger")
    check("全零深度 → insufficient_depth", res_z.payload["status"] == "insufficient_depth")
    check("全零深度 JSON 合规", not validate_payload(res_z.payload))
    check("全零深度 valid=0", res_z.payload["valid_landmark_count"] == 0)

    # 超出工作距离（1.7 m）→ invalid
    far = np.full_like(frame.depth_m, 1.7)
    res_far = solver.solve(far, lms.points_px, frame.intrinsics, "5_finger")
    check("1.7 m 超出范围 → insufficient_depth", res_far.payload["status"] == "insufficient_depth")


def test_edge_repair(cfg):
    print("== 边缘深度修复（腕点落在轮廓边缘） ==")
    src = SyntheticHandSource(cfg)
    frame, lms = src.render(0.0)
    solver = HandTeleopSolver(cfg)
    u, v = int(round(lms.points_px[0][0])), int(round(lms.points_px[0][1]))

    # 1) 腕部 5×5 全部为 0 → 原本会判 invalid，整条腕部链路作废
    d = frame.depth_m.copy()
    d[v - 2:v + 3, u - 2:u + 3] = 0.0
    res = solver.solve(d, lms.points_px, frame.intrinsics, "5_finger")
    p = res.payload
    check("腕点 5×5 全 0 被修复", p["wrist_pose"]["position"]["z"] is not None, str(p["wrist_pose"]))
    check("修复后 valid=21", p["valid_landmark_count"] == 21, p["valid_landmark_count"])
    check("修复后 status=ok", p["status"] == "ok", p["status"])
    check("diag 标记 src≠exact", res.diag["points"][0]["src"] != "exact",
          res.diag["points"][0]["src"])
    check("修复点深度≈0.6 m", approx(res.diag["points"][0]["z"], 0.6, 0.02),
          str(res.diag["points"][0]["z"]))

    # 2) 腕部被背景深度污染（1.2 m 仍在信任区间内）→ 应被判为 suspect 并重采
    d2 = frame.depth_m.copy()
    d2[v - 2:v + 3, u - 2:u + 3] = 1.2
    res2 = solver.solve(d2, lms.points_px, frame.intrinsics, "5_finger")
    check("背景深度污染被纠正", approx(res2.diag["points"][0]["z"], 0.6, 0.06),
          str(res2.diag["points"][0]["z"]))
    check("纠正后腕部位置可用", res2.payload["wrist_pose"]["position"]["z"] is not None)

    # 3) 关闭修复 → 回到严格版本，腕点判 invalid
    cfg_strict = load_config(None)
    cfg_strict["depth"]["edge_repair"] = False
    cfg_strict["depth"]["palm_plane_fill"] = False   # 严格模式：不用掌面外推
    strict = HandTeleopSolver(cfg_strict)
    res3 = strict.solve(d, lms.points_px, frame.intrinsics, "5_finger")
    check("关闭修复后腕点 invalid（严格模式）",
          res3.payload["wrist_pose"]["position"]["z"] is None
          and res3.payload["status"] == "insufficient_depth")


def test_gesture_3d(cfg):
    print("== 3D 手势判定（不依赖 2D 投影角） ==")
    src = SyntheticHandSource(cfg)
    solver = HandTeleopSolver(cfg)

    frame, lms = src.render(0.0)          # curl≈0.5 半握
    open_frame, open_lms = src.render(0.0)
    # 用极小的 curl 重新渲染：直接构造伸直手
    from hand_teleop.synthetic import build_hand
    straight = build_hand(0.03) + np.array([0.0, 0.0, 0.60])
    # 手坐标系 → 相机坐标系：这里只需 z>0 且形状一致，直接平移后投影
    intr = Intrinsics(fx=600, fy=600, cx=320, cy=240)
    px = np.stack([intr.fx * straight[:, 0] / straight[:, 2] + intr.cx,
                   intr.fy * straight[:, 1] / straight[:, 2] + intr.cy], axis=1)
    depth = np.full_like(frame.depth_m, 0.60, dtype=np.float32)
    for k in range(21):
        ui, vi = int(round(px[k, 0])), int(round(px[k, 1]))
        depth[vi - 2:vi + 3, ui - 2:ui + 3] = straight[k, 2]

    res_open = solver.solve(depth, px, intr, None)
    check("伸直五指 → 5_finger", res_open.payload["gesture"] == "5_finger",
          f"{res_open.payload['gesture']} {res_open.diag['gesture_raw']}")
    check("3D 判定后 status=ok", res_open.payload["status"] == "ok", res_open.payload["status"])

    fist = build_hand(0.95) + np.array([0.0, 0.0, 0.60])
    px2 = np.stack([intr.fx * fist[:, 0] / fist[:, 2] + intr.cx,
                    intr.fy * fist[:, 1] / fist[:, 2] + intr.cy], axis=1)
    depth2 = np.full_like(frame.depth_m, 0.60, dtype=np.float32)
    for k in range(21):
        ui, vi = int(round(px2[k, 0])), int(round(px2[k, 1]))
        depth2[vi - 2:vi + 3, ui - 2:ui + 3] = fist[k, 2]
    solver_fist = HandTeleopSolver(cfg)          # 独立实例，避开上一实例的投票历史
    res_fist = solver_fist.solve(depth2, px2, intr, None)
    check("握拳 → fist（语义手势，扩展类别）", res_fist.payload["gesture"] == "fist",
          res_fist.payload["gesture"])
    check("握拳 → status=ok 且输出五指蜷曲角",
          res_fist.payload["status"] == "ok"
          and all(res_fist.payload["finger_angles"][n] is not None
                  for n in ("thumb", "index", "middle", "ring", "pinky")),
          str(res_fist.payload["status"]))
    check("握拳 hand_pose 一致", res_fist.payload["hand_pose"]["class"] == "fist",
          res_fist.payload["hand_pose"])

    # 单指伸出（任一根）→ 1_finger（规范外扩展，gesture.allow_single_finger 控制）
    for single_name in ("index", "middle", "ring", "pinky", "thumb"):
        point3d = build_hand(0.95, curl_bias={single_name: 0.03}) + np.array([0.0, 0.0, 0.60])
        px3 = np.stack([intr.fx * point3d[:, 0] / point3d[:, 2] + intr.cx,
                        intr.fy * point3d[:, 1] / point3d[:, 2] + intr.cy], axis=1)
        depth3 = np.full_like(frame.depth_m, 0.60, dtype=np.float32)
        for k in range(21):
            ui, vi = int(round(px3[k, 0])), int(round(px3[k, 1]))
            depth3[vi - 2:vi + 3, ui - 2:ui + 3] = point3d[k, 2]
        solver_point = HandTeleopSolver(cfg)
        res_point = solver_point.solve(depth3, px3, intr, None)
        fa = res_point.payload["finger_angles"]
        check(f"只伸 {single_name} → 1_finger",
              res_point.payload["gesture"] == "1_finger",
              res_point.payload["gesture"])
        check(f"1_finger({single_name}) 只输出该指",
              fa[single_name] is not None
              and all(fa[n] is None for n in fa if n != single_name),
              str({k: bool(v) for k, v in fa.items()}))

    # 时间投票：连续 3 帧 5_finger 后夹 1 帧 unknown 不应抖动
    solver2 = HandTeleopSolver(cfg)
    for _ in range(3):
        r = solver2.solve(depth, px, intr, None)
    r_unknown = solver2.solve(depth2, px2, intr, None)
    check("手势多数投票抑制单帧抖动", r_unknown.payload["gesture"] == "5_finger",
          r_unknown.payload["gesture"])


def test_handpose(cfg):
    print("== 常用手势识别（几何规则 + 官方 canned 融合） ==")
    from hand_teleop.handpose import classify_handpose, allowed_fingers
    from hand_teleop.gesture import finger_detail
    from hand_teleop.synthetic import build_hand

    intr = Intrinsics(fx=600, fy=600, cx=320, cy=240)

    def pose_of(bias=None, curl=0.95, move_thumb_to_index=False, canned=None, score=0.0):
        hand = build_hand_local(curl) if bias is None else \
            build_hand(curl, curl_bias=bias) + np.array([0.0, 0.0, 0.60])
        if move_thumb_to_index:                 # 把拇指尖挪到食指尖 → 捏合
            hand = hand.copy()
            hand[4] = hand[8] + np.array([0.0, 0.0, 0.01])
        px = np.stack([intr.fx * hand[:, 0] / hand[:, 2] + intr.cx,
                       intr.fy * hand[:, 1] / hand[:, 2] + intr.cy], axis=1)
        detail = finger_detail(hand, cfg)
        return classify_handpose(hand, px, detail, cfg, canned=canned, canned_score=score)

    cases = [
        ("手掌", dict(bias={n: 0.02 for n in ("thumb", "index", "middle", "ring", "pinky")}, curl=0.95)),
        ("握拳", dict(curl=0.95)),
        ("剪刀手/Yeah", dict(bias={"index": 0.02, "middle": 0.02})),
        ("竖大拇指", dict(bias={"thumb": 0.02})),
        ("仅中指", dict(bias={"middle": 0.02})),
        ("仅无名指", dict(bias={"ring": 0.02})),
        ("仅小指", dict(bias={"pinky": 0.02})),
        ("我爱你 ILY", dict(bias={"thumb": 0.02, "index": 0.02, "pinky": 0.02})),
        ("摇滚", dict(bias={"index": 0.02, "pinky": 0.02})),
        ("沙卡", dict(bias={"thumb": 0.02, "pinky": 0.02})),
        ("手枪", dict(bias={"thumb": 0.02, "index": 0.02})),
        ("三指", dict(bias={"index": 0.02, "middle": 0.02, "ring": 0.02})),
        ("四指", dict(bias={"index": 0.02, "middle": 0.02, "ring": 0.02, "pinky": 0.02})),
        ("OK", dict(curl=0.55, bias={"middle": 0.02, "ring": 0.02, "pinky": 0.02},
                    move_thumb_to_index=True)),
    ]
    expected = {"手掌": "open_palm", "握拳": "fist", "剪刀手/Yeah": "victory",
                "竖大拇指": "thumbs_up", "仅中指": "middle_finger",
                "仅无名指": "ring_finger", "仅小指": "pinky_finger",
                "我爱你 ILY": "iloveyou", "摇滚": "rock", "沙卡": "shaka",
                "手枪": "gun", "三指": "three_fingers", "四指": "four_fingers",
                "OK": "ok"}
    for label, kw in cases:
        got = pose_of(**kw)
        want = expected[label]
        ok = got["pose"] == want
        if label == "竖大拇指" and got["pose"] in ("thumbs_up", "thumbs_down"):
            ok = True                        # 合成手拇指朝向不固定，只验证"识别为竖拇指"
        if label == "食指指上/下":
            ok = got["pose"] in ("pointing_up", "pointing_down")
        check(f"{label} → {want}", ok, f"{got['pose']} ({got['reason']})")
        if want in ("ok", "pinch", "fist", "open_palm", "victory"):
            check(f"{label} 输出手指表", len(allowed_fingers(got["pose"], got["extended"])) > 0,
                  str(allowed_fingers(got["pose"], got["extended"])))

    # 食指指人：只伸食指 → pointing_up/down
    got_point = pose_of(bias={"index": 0.02})
    check("食指指人 → pointing_up/down",
          got_point["pose"] in ("pointing_up", "pointing_down"), got_point["pose"])

    # 官方 canned 融合：几何判为握拳，canned 也是 Closed_Fist → source=fused 且置信度抬升
    got_fused = pose_of(curl=0.95, canned="Closed_Fist", score=0.9)
    check("canned 一致 → source=fused", got_fused["source"] == "fused", got_fused["source"])

    # 几何判不出（手指不够）时，canned 高分可以单独采纳
    weak = build_hand_local(0.95)
    weak[8] = weak[8] + np.array([0.0, 0.03, 0.0])
    px = np.stack([intr.fx * weak[:, 0] / weak[:, 2] + intr.cx,
                   intr.fy * weak[:, 1] / weak[:, 2] + intr.cy], axis=1)
    detail = {n: None for n in ("thumb", "index", "middle", "ring", "pinky")}
    got_override = classify_handpose(weak, px, detail, cfg, canned="Open_Palm", canned_score=0.9)
    check("几何无点 + canned 高分 → 采纳 canned",
          got_override["pose"] == "open_palm", got_override["pose"])


def test_gesture_heuristic():
    print("== 手势几何回退（无 ONNX 模型时） ==")
    from hand_teleop.gesture import HeuristicGestureClassifier
    from hand_teleop.types import LandmarkResult

    intr = Intrinsics(fx=600, fy=600, cx=320, cy=240)

    def project(pts3d):
        return np.stack([intr.fx * pts3d[:, 0] / pts3d[:, 2] + intr.cx,
                         intr.fy * pts3d[:, 1] / pts3d[:, 2] + intr.cy], axis=1)

    def make(curl):
        hand = build_hand_local(curl)
        return LandmarkResult(points_px=project(hand))

    clf = HeuristicGestureClassifier()
    g_open, p_open = clf.classify_conf(None, make(0.05))
    g_fist, _ = clf.classify_conf(None, make(0.95))
    check("张开手 → 5_finger", g_open == "5_finger", f"{g_open} {p_open:.2f}")
    check("握拳 → unknown", g_fist == "unknown", g_fist)


def build_hand_local(curl):
    """把 build_hand 的局部点搬到相机前方 0.6 m（纯平移，不改变角度）。"""
    from hand_teleop.synthetic import build_hand
    pts = build_hand(curl)
    return pts + np.array([0.0, 0.0, 0.60])


def test_null_result(cfg):
    print("== 未检测到手 ==")
    solver = HandTeleopSolver(cfg)
    res = solver.null_result("unknown")
    check("null_result 合规", not validate_payload(res.payload))
    res2 = solver.null_result("2_finger")
    check("手动手势无数据 → insufficient_depth",
          res2.payload["status"] == "insufficient_depth" and res2.payload["valid_landmark_count"] == 0)


def test_config_hard_limits():
    print("== 配置硬约束 ==")
    cfg = load_config(None)
    check("depth 范围被限制在 0.2–1.5",
          cfg["depth"]["z_min"] == 0.2 and cfg["depth"]["z_max"] == 1.5)
    check("邻域固定 5×5", cfg["depth"]["patch_radius"] == 2)
    check("最少 8 个有效像素", cfg["depth"]["min_valid_pixels"] >= 8)


def test_depth_stability(cfg):
    """深度时序中值、指尖外推、深度质量门。"""
    print("== 深度稳定性（时序中值 / 指尖外推 / 质量门） ==")
    from hand_teleop.synthetic import SyntheticHandSource

    # 1) 时序中值：同一手连跑 8 帧，人为给深度加 ±6 mm 抖动，
    #    比较"逐帧直接用"与"跨帧中值"的逐点时间抖动
    src = SyntheticHandSource(cfg)
    frame, lms = src.render(0.0)
    rng = np.random.default_rng(0)

    cfg_raw = load_config(None)
    cfg_raw["source"]["type"] = "synthetic"
    cfg_raw["depth"]["temporal_window"] = 0

    def run(use_filter):
        solver = HandTeleopSolver(cfg if use_filter else cfg_raw)
        seq = []
        for _ in range(8):
            d = frame.depth_m + (rng.uniform(-0.006, 0.006, frame.depth_m.shape)
                                 .astype(np.float32) * (frame.depth_m > 0.0))
            res = solver.solve(d, lms.points_px, frame.intrinsics, "5_finger")
            seq.append([p["z"] if p["z"] else np.nan for p in res.diag["points"]])
        return np.array(seq, dtype=np.float64), res

    raw_seq, _ = run(False)
    flt_seq, res_f = run(True)
    raw_std = np.nanmedian(np.nanstd(raw_seq, axis=0))
    flt_std = np.nanmedian(np.nanstd(flt_seq, axis=0))
    check("时序中值已生效", res_f.diag["depth_temporal"] >= 15)
    check("跨帧中值让深度抖动下降 ≥ 30%", flt_std < raw_std * 0.7)

    # 2) 指尖外推：把小指/无名指 TIP 的深度挖成 0 → 应补回且 valid=21
    d0 = frame.depth_m.copy()
    for tip in (8, 12, 16, 20):
        u = int(round(lms.points_px[tip][0])); v = int(round(lms.points_px[tip][1]))
        d0[max(0, v - 4):v + 5, max(0, u - 4):u + 5] = 0.0
    cfg_e = load_config(None)
    cfg_e["source"]["type"] = "synthetic"
    cfg_e["depth"]["edge_repair"] = False      # 只看外推，排除移位修复干扰
    cfg_e["depth"]["temporal_window"] = 0
    s2 = HandTeleopSolver(cfg_e)
    res2 = s2.solve(d0, lms.points_px, frame.intrinsics, "5_finger")
    check("指尖深度缺失被外推补齐", res2.diag["tip_extrapolated"] >= 4)
    check("外推后 valid=21", res2.payload["valid_landmark_count"] == 21)
    check("小指仍输出角度", res2.payload["finger_angles"]["pinky"] is not None)

    # 3) 深度质量门：只剩 3 个点有效时手势应冻结（不跳变）
    cfg_q = load_config(None)
    cfg_q["source"]["type"] = "synthetic"
    cfg_q["depth"]["edge_repair"] = False
    cfg_q["depth"]["temporal_window"] = 0
    cfg_q["depth"]["tip_extrapolate"] = False
    cfg_q["handpose"]["min_valid_points"] = 16
    s3 = HandTeleopSolver(cfg_q)
    good = s3.solve(frame.depth_m, lms.points_px, frame.intrinsics, None)
    check("质量良好时正常出 pose", good.diag["depth_quality_ok"] and
          good.payload["hand_pose"]["class"] != "unknown")
    sparse = frame.depth_m.copy()
    sparse[:, :] = 0.0
    for k in (0, 9, 10):                      # 只给 3 个点写深度
        u = int(round(lms.points_px[k][0])); v = int(round(lms.points_px[k][1]))
        sparse[v - 2:v + 3, u - 2:u + 3] = 0.6
    bad = s3.solve(sparse, lms.points_px, frame.intrinsics, None)
    check("深度不足时冻结在上一手势", bad.payload["hand_pose"]["class"] ==
          good.payload["hand_pose"]["class"])
    check("diag 标记质量不足", bad.diag["depth_quality_ok"] is False)

    # 4) 关键点滤波：给 21 点逐帧 ±2 px 抖动，比较关节角时间抖动
    src4 = SyntheticHandSource(cfg)
    frame4, lms4 = src4.render(0.0)
    rng4 = np.random.default_rng(7)

    def angle_std(use_filter):
        c = load_config(None)
        c["source"]["type"] = "synthetic"
        c["depth"]["temporal_window"] = 0
        c["landmark_filter"]["enabled"] = use_filter
        s = HandTeleopSolver(c)
        vals = []
        for i in range(30):
            noisy = lms4.points_px + rng4.uniform(-2.0, 2.0, lms4.points_px.shape)
            r = s.solve(frame4.depth_m, noisy, frame4.intrinsics, "5_finger", t=i / 30.0)
            m = r.payload["finger_angles"]["middle"]
            if m and m["mcp"] is not None:
                vals.append(m["mcp"])
        return float(np.std(vals)) if len(vals) > 5 else float("nan")

    raw = angle_std(False)
    flt = angle_std(True)
    check("关键点滤波降低关节角抖动 ≥ 40%", flt < raw * 0.6)
    print(f"       middle mcp std: 原始 {raw:.2f}° → 滤波 {flt:.2f}°")

    # 5) 掌面外推：把腕点(0)与拇指根(1)深度挖掉 → 应补回且腕部位姿可用
    cfg5 = load_config(None)
    cfg5["source"]["type"] = "synthetic"
    cfg5["depth"]["edge_repair"] = False
    cfg5["depth"]["temporal_window"] = 0
    cfg5["depth"]["tip_extrapolate"] = False
    d5 = frame.depth_m.copy()
    for k in (0, 1):
        u = int(round(lms.points_px[k][0])); v = int(round(lms.points_px[k][1]))
        d5[max(0, v - 5):v + 6, max(0, u - 5):u + 6] = 0.0
    s5 = HandTeleopSolver(cfg5)
    r5 = s5.solve(d5, lms.points_px, frame.intrinsics, "5_finger")
    check("腕点深度被掌面外推补回", r5.diag["palm_plane_filled"] >= 1)
    check("补回后腕部位姿可用",
          r5.payload["wrist_pose"]["position"]["z"] is not None and
          r5.payload["status"] == "ok")


def test_ik_refine(cfg):
    """深度约束关节角求解：注入深度噪声，比较 ik_refine 开/关的角度误差。"""
    print("== 深度约束关节角求解（ik_refine A/B） ==")
    from hand_teleop.synthetic import SyntheticHandSource

    base = load_config(None)
    base["source"]["type"] = "synthetic"
    base["depth"]["temporal_window"] = 0
    base["landmark_filter"]["enabled"] = False

    src = SyntheticHandSource(base)
    frame, lms = src.render(0.0)

    # 参考值：无噪声
    cfg_ref = copy.deepcopy((base))
    cfg_ref["solver"]["ik_refine"] = False
    ref = HandTeleopSolver(cfg_ref).solve(frame.depth_m, lms.points_px,
                                          frame.intrinsics, "5_finger")
    ref_ang = ref.payload["finger_angles"]

    def eval_err(use_ik, sigma_mm, frames=20, seed=1):
        c = copy.deepcopy((base))
        c["solver"]["ik_refine"] = use_ik
        s = HandTeleopSolver(c)
        rng = np.random.default_rng(seed)
        errs, series = [], []
        for _ in range(frames):
            d = frame.depth_m + (rng.normal(0.0, sigma_mm / 1000.0, frame.depth_m.shape)
                                 * (frame.depth_m > 0.0)).astype(np.float32)
            r = s.solve(d, lms.points_px, frame.intrinsics, "5_finger")
            ang = r.payload["finger_angles"]
            for f in ("thumb", "index", "middle", "ring", "pinky"):
                for j in ("mcp", "pip", "dip"):
                    a, b = ang[f][j], ref_ang[f][j]
                    if a is not None and b is not None:
                        errs.append(abs(a - b))
            series.append([ang["middle"]["pip"] if ang["middle"] else None])
        return float(np.mean(errs)), float(np.std([s[0] for s in series if s[0] is not None]))

    print(f"       {'噪声':<8}{'无 IK 误差':<14}{'有 IK 误差':<14}{'改善':<8}{'抖动(无/有)'}")
    for sigma in (2.0, 5.0, 8.0):
        e0, s0 = eval_err(False, sigma, seed=1)
        e1, s1 = eval_err(True, sigma, seed=1)
        print(f"       {sigma:>4.0f} mm  {e0:>8.2f}°     {e1:>8.2f}°     "
              f"{(1 - e1 / max(e0, 1e-6)) * 100:>5.0f}%   {s0:.2f}°/{s1:.2f}°")
        if sigma == 5.0:
            check("5 mm 噪声下 IK 让角度误差至少降 25%", e1 < e0 * 0.75)
            check("5 mm 噪声下 IK 让 mcp 抖动下降", s1 < s0)

    # 无噪声时不能把正确结果改坏
    c0 = copy.deepcopy((base))
    c0["solver"]["ik_refine"] = True
    clean = HandTeleopSolver(c0).solve(frame.depth_m, lms.points_px,
                                       frame.intrinsics, "5_finger")
    worst = 0.0
    for f in ("thumb", "index", "middle", "ring", "pinky"):
        for j in ("mcp", "pip", "dip"):
            a, b = clean.payload["finger_angles"][f][j], ref_ang[f][j]
            if a is not None and b is not None:
                worst = max(worst, abs(a - b))
    check("无噪声时 IK 与原角度偏差 < 3°", worst < 3.0)

    # 有噪声时应真的改动（diag 记录生效指头数）
    c1 = copy.deepcopy((base))
    c1["solver"]["ik_refine"] = True
    s1 = HandTeleopSolver(c1)
    rng = np.random.default_rng(7)
    d = frame.depth_m + (rng.normal(0.0, 0.005, frame.depth_m.shape).astype(np.float32)
                         * (frame.depth_m > 0.0))
    for _ in range(3):
        r = s1.solve(d, lms.points_px, frame.intrinsics, "5_finger")
    check("diag 记录 IK 生效指头数（5 mm 噪声）", r.diag["ik_refined"] >= 1)


def test_depth_preproc_and_accuracy(cfg):
    """深度前景抑制 / 自适应 ROI / 骨链边缘修复 / 3D 前指与 canned 融合。"""
    print("== 深度前置利用与识别精度增强 ==")
    from hand_teleop.depth_roi import DepthHandROI, suppress_background
    from hand_teleop.gesture import finger_detail
    from hand_teleop.handpose import classify_handpose

    # 1) 背景软抑制：远景被衰减，前景与零值边缘被保护
    img = np.full((240, 320, 3), 240, dtype=np.uint8)
    depth = np.full((240, 320), 2.0, dtype=np.float32)       # 远景 2.0 m
    depth[80:160, 120:200] = 0.55                            # 前景手部 0.55 m
    depth[10:30, 10:30] = 0.0                                # 深度空洞
    out, fg_z = suppress_background(img, depth, z_min=0.2, z_max=1.5, hand_z=0.55,
                                    fg_margin_m=0.28, dilate_px=12, bg_blend=0.8)
    check("锁定手深度后前景截止自动收紧", abs(fg_z - 0.83) < 1e-3)
    check("前景像素完全保留", int(out[120, 160, 0]) == 240)
    check("深度零值空洞不被涂黑", int(out[20, 20, 0]) == 240)
    check("远景杂物被柔化向中性灰", int(out[220, 300, 0]) < 160)

    # 2) 深度自适应 ROI 裁剪与坐标反算
    roi_cfg = copy.deepcopy(cfg)
    roi_cfg["depth_preproc"]["roi_enabled"] = True
    roi_tracker = DepthHandROI(roi_cfg)
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[:, 0] = np.linspace(290, 350, 21)
    pts[:, 1] = np.linspace(210, 270, 21)
    intr = Intrinsics(fx=520.0, fy=520.0, cx=320.0, cy=240.0, width=640, height=480)
    roi_tracker.update(pts, hand_z=0.90, intr=intr, img_w=640, img_h=480)
    big = np.zeros((480, 640, 3), dtype=np.uint8)
    crop, box = roi_tracker.crop(big)
    check("远距离手触发自适应正方形 ROI", box is not None and crop.shape[0] == crop.shape[1] < 480)
    local_pts = pts - np.array([box[0], box[1]], dtype=np.float32)
    remapped = DepthHandROI.remap_points(local_pts, box)
    check("ROI 坐标反算误差为 0", float(np.max(np.abs(remapped - pts))) < 1e-4)

    # 3) 3D 深度前指识别：食指沿 -Z 指向镜头（2D 几乎压成一点，但深度递减）
    p3 = np.zeros((21, 3), dtype=np.float64)
    p3[0] = [0.0, 0.08, 0.65]
    # 掌心 4 个 MCP
    p3[5] = [-0.03, 0.0, 0.65]
    p3[9] = [0.0, 0.0, 0.65]
    p3[13] = [0.03, 0.0, 0.65]
    p3[17] = [0.06, 0.01, 0.65]
    # 拇指蜷在掌心
    p3[1] = [-0.04, 0.05, 0.65]; p3[2] = [-0.05, 0.03, 0.65]
    p3[3] = [-0.03, 0.01, 0.64]; p3[4] = [-0.02, 0.005, 0.64]
    # 食指沿 -Z 正对相机伸直（指尖比 MCP 近 8 cm）
    p3[6] = [-0.03, -0.002, 0.62]
    p3[7] = [-0.03, -0.004, 0.595]
    p3[8] = [-0.03, -0.006, 0.57]
    # 中指/无名指/小指蜷曲
    for mcp, pip, dip, tip, x in ((9, 10, 11, 12, 0.0), (13, 14, 15, 16, 0.03), (17, 18, 19, 20, 0.06)):
        p3[pip] = [x, -0.02, 0.63]
        p3[dip] = [x, 0.01, 0.62]
        p3[tip] = [x, 0.04, 0.64]
    det = finger_detail(p3, cfg)
    check("食指正对镜头靠 3D 深度判为伸直", bool(det["index"] and det["index"]["extended"]))

    # 4) canned 高分覆盖泛化计指类（如 two_fingers → Victory）
    pts_px = np.zeros((21, 2), dtype=np.float64)
    # 构造仅食指+无名指伸直 → 几何落入 two_fingers，但 canned=Victory(0.85) 应覆盖
    fake_detail = {
        "thumb": {"straightness": 0.65, "curl": 85.0, "reach": None, "extended": False, "folded": True, "decisiveness": 0.7},
        "index": {"straightness": 0.96, "curl": 15.0, "reach": 1.8, "extended": True, "folded": False, "decisiveness": 0.8},
        "middle": {"straightness": 0.70, "curl": 80.0, "reach": 1.1, "extended": False, "folded": True, "decisiveness": 0.6},
        "ring": {"straightness": 0.92, "curl": 25.0, "reach": 1.6, "extended": True, "folded": False, "decisiveness": 0.6},
        "pinky": {"straightness": 0.60, "curl": 90.0, "reach": 1.0, "extended": False, "folded": True, "decisiveness": 0.8},
    }
    hp = classify_handpose(p3, pts_px, fake_detail, cfg, canned="Victory", canned_score=0.85)
    check("canned 高分覆盖泛化 two_fingers → victory",
          hp["pose"] == "victory" and hp["source"] == "canned")


def test_pose_bg_robust(cfg):
    """指缝采到背景深度时的语义手势鲁棒性（2D 交叉校验的核心收益）。"""
    print("\n== 指缝背景污染下的手势判定 ==")
    import copy
    from tools.pose_diag import run

    base = copy.deepcopy(cfg)
    base["depth"]["temporal_window"] = 0
    base["landmark_filter"]["enabled"] = False

    cases = {"yeah": "victory", "fist": "fist", "index_up": "pointing", "ok": "ok"}
    for cross in (False, True):
        c = copy.deepcopy(base)
        c["gesture3d"]["cross_2d"] = cross
        wrong = []
        for pose, want in cases.items():
            got = str(run(pose, 0.12, c)["pose"])
            if want not in got:
                wrong.append((pose, got))
        check(f"2D 交叉={'on' if cross else 'off'}：污染工况判错 {len(wrong)} 例 {wrong}",
              not (cross and wrong))
        if not cross:
            check("关掉 2D 交叉时确实会错（证明该机制在起作用）", bool(wrong))

    # 干净深度下不能因为引入 2D 判据而退化
    c = copy.deepcopy(base)
    c["gesture3d"]["cross_2d"] = True
    for pose, want in cases.items():
        check(f"干净深度 {pose} → {want}", want in str(run(pose, 0.0, c)["pose"]))


def main():
    cfg = load_config(None)
    cfg["source"]["type"] = "synthetic"
    test_config_hard_limits()
    test_depth_rules()
    test_backprojection()
    test_joint_angle()
    test_rotation()
    test_end_to_end(cfg)
    test_edge_repair(cfg)
    test_gesture_3d(cfg)
    test_handpose(cfg)
    test_depth_stability(cfg)
    test_ik_refine(cfg)
    test_pose_bg_robust(cfg)
    test_depth_preproc_and_accuracy(cfg)
    test_gesture_heuristic()
    test_null_result(cfg)
    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项：{FAILS}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
