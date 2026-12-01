# -*- coding: utf-8 -*-
"""
Tkinter 上位机
==============

* 左：相机画面（叠加 21 点 / 有效标记 / 角度）+ 可切换深度预览
* 右：状态、手势、五指角度表、完整 JSON、快照保存
* 数据源可切 相机 / 合成，手势可切 自动 / 手动

启动：  python gui_app.py
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# 关键：Tk 主线程刷图时会长时间持有 GIL，默认 5 ms 的切换间隔足以把后台取流线程
# 压到 ~15 fps（实测 16.3 → 29.9）。把切换间隔降到 0.5 ms，两条线程即可并发跑满。
sys.setswitchinterval(0.0005)

from hand_teleop import TeleopPipeline, load_config, validate_payload, VALID_GESTURES  # noqa: E402
from hand_teleop import winperf  # noqa: E402
from hand_teleop.overlay import draw_depth_preview  # noqa: E402

SNAP_DIR = os.path.join(ROOT, "snapshots")
VIEW_W, VIEW_H = 720, 540
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
GESTURES = tuple(VALID_GESTURES)


class Worker(threading.Thread):
    """独占相机与 MediaPipe，GUI 线程只读最新结果。"""

    def __init__(self, cfg: dict, source: str):
        super().__init__(daemon=True, name="TeleopWorker")
        self.cfg = cfg
        self.source = source
        self.lock = threading.Lock()
        self.latest = None
        self.latest_rgb = None
        self.latest_rgb_size = (0, 0)
        self.error = ""
        self.info = {}
        self.depth_view = False
        self.target_size = (640, 480)
        # 注意：不能叫 _stop —— threading.Thread 自己有一个 _stop() 内部方法，
        # 同名会被这个 Event 覆盖，join() 时抛 TypeError: 'Event' object is not callable
        self._stop_evt = threading.Event()
        self._snap_q: "queue.Queue[str]" = queue.Queue()
        self.pipeline = None
        self.perf: dict = {}
        self.last_step_error = ""     # 单帧可恢复错误（不停止采集），与 self.error（致命）区分

    def stop(self):
        self._stop_evt.set()

    def request_snapshot(self, base_dir: str):
        self._snap_q.put(base_dir)

    def run(self):
        cfg = json.loads(json.dumps(self.cfg))
        cfg["source"]["type"] = self.source
        # 采集/推理线程：绑 P-core + 提优先级（大小核平台避免被调度到 E-core）
        try:
            self.perf = winperf.bind_thread_pcores(cfg)
        except Exception as e:
            self.perf = {"error": str(e)}
        z_min = float(cfg["depth"]["z_min"])
        z_max = float(cfg["depth"]["z_max"])
        try:
            self.pipeline = TeleopPipeline(cfg)
            self.info = self.pipeline.start()
        except Exception as e:
            self.error = f"{e}"
            return
        try:
            while not self._stop_evt.is_set():
                try:
                    base = self._snap_q.get_nowait()
                except queue.Empty:
                    base = None
                show_depth = self.depth_view
                # 仅在需要彩色叠加或保存快照时绘制 overlay，避免无用开销
                try:
                    step = self.pipeline.step(draw=(not show_depth) or bool(base))
                except Exception as e:
                    # 单帧异常（深度/彩色不一致、设备被抢占）不该让整个 worker 退出：
                    # 一旦退出，界面就永久停在最后一帧，看起来和"卡死"一模一样。
                    self.last_step_error = f"{e}"
                    time.sleep(0.2)
                    continue
                if step is not None:
                    # 将颜色转换与缩放放到后台线程（OpenCV C++ 释放 GIL），减轻 Tk 主线程负担
                    src_img = (draw_depth_preview(step.frame.depth_m, z_min, z_max)
                               if show_depth else step.annotated)
                    tw, th = self.target_size
                    if tw >= 2 and th >= 2 and (src_img.shape[1] != tw or src_img.shape[0] != th):
                        src_img = cv2.resize(src_img, (tw, th), interpolation=cv2.INTER_LINEAR)
                    rgb = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB)
                    self.last_step_error = ""
                    with self.lock:
                        self.latest = step
                        self.latest_rgb = rgb
                        self.latest_rgb_size = (rgb.shape[1], rgb.shape[0])
                    if base:
                        self._save_snapshot(step, base)
                elif base:
                    pass
        except Exception as e:
            self.error = f"{e}"
        finally:
            try:
                self.pipeline.close()
            except Exception:
                pass

    # 快照：原始彩色 / 16bit 深度 / 深度着色 / 叠加图 / JSON
    def _save_snapshot(self, step, base_dir: str):
        try:
            d = os.path.join(base_dir, time.strftime("snapshot_%Y%m%d_%H%M%S"))
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, "color.jpg"), step.frame.color_bgr)
            cv2.imwrite(os.path.join(d, "depth_raw16.png"),
                        (step.frame.depth_m * 1000).astype(np.uint16))
            cv2.imwrite(os.path.join(d, "depth_color.jpg"),
                        draw_depth_preview(step.frame.depth_m, self.cfg["depth"]["z_min"],
                                           self.cfg["depth"]["z_max"]))
            cv2.imwrite(os.path.join(d, "overlay.jpg"), step.annotated)
            with open(os.path.join(d, "teleop.json"), "w", encoding="utf-8") as f:
                json.dump(step.result.payload, f, ensure_ascii=False, indent=2)
            if step.landmarks is not None:
                with open(os.path.join(d, "landmarks.json"), "w", encoding="utf-8") as f:
                    json.dump({"points_px": step.landmarks.points_px.tolist(),
                               "handedness": step.landmarks.handedness,
                               "detect_score": step.landmarks.score},
                              f, ensure_ascii=False, indent=2)
        except Exception:
            pass


class App:
    def __init__(self, root: tk.Tk, cfg: dict):
        self.root = root
        self.cfg = cfg
        self.worker: Worker | None = None
        self._img_ref = None
        self._canvas_item_id = None
        self._preview_max = 640      # 预览图最大边长（像素），防主线程拖慢 worker
        self._poll_ms = 8           # UI 轮询间隔：新帧才重绘，避免 30 ms 定时挡住 30 fps
        self._depth_view = tk.BooleanVar(value=False)
        self._status_text = tk.StringVar(value="未启动")
        self._info_text = tk.StringVar(value="")
        self._last_seq = -1
        self._ui_tick = 0
        self._last_tree_vals: dict = {}
        self._last_json_str: str = ""
        self._build_ui()
        self.root.after(self._poll_ms, self._poll)

    # ------------------------------------------------------------------
    def _build_ui(self):
        self.root.title("Gemini 2 · MediaPipe 灵巧手遥操作")
        self.root.geometry("1180x760")

        top = ttk.Frame(self.root, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="数据源").pack(side=tk.LEFT)
        self.src_box = ttk.Combobox(top, values=["camera", "synthetic"], width=10, state="readonly")
        self.src_box.set(self.cfg["source"]["type"])
        self.src_box.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(top, text="手势").pack(side=tk.LEFT)
        self.gmode_box = ttk.Combobox(top, values=["auto", "manual"], width=8, state="readonly")
        self.gmode_box.set(self.cfg["gesture"]["mode"])
        self.gmode_box.pack(side=tk.LEFT, padx=(4, 6))
        self.gclass_box = ttk.Combobox(top, values=list(GESTURES), width=10, state="readonly")
        self.gclass_box.set(self.cfg["gesture"]["manual_class"])
        self.gclass_box.pack(side=tk.LEFT, padx=(0, 12))

        self.btn_start = ttk.Button(top, text="开始", command=self.start)
        self.btn_start.pack(side=tk.LEFT)
        self.btn_stop = ttk.Button(top, text="停止", command=self.stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="保存快照", command=self.snapshot).pack(side=tk.LEFT)
        ttk.Checkbutton(top, text="深度预览", variable=self._depth_view,
                        command=self._refresh_view).pack(side=tk.LEFT, padx=12)

        body = ttk.Frame(self.root, padding=8)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(left, width=VIEW_W, height=VIEW_H, bg="#101010",
                                highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.status_bar = ttk.Label(left, textvariable=self._status_text, anchor="w",
                                    padding=(2, 4))
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        right = ttk.Frame(body, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        info = ttk.LabelFrame(right, text="设备 / 内参", padding=6)
        info.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(info, textvariable=self._info_text, justify=tk.LEFT,
                  wraplength=330, font=("Consolas", 9)).pack(anchor="w")

        pf = ttk.LabelFrame(right, text="手势识别", padding=6)
        pf.pack(side=tk.TOP, fill=tk.X, pady=6)
        self._pose_text = tk.StringVar(value="-")
        self._pose_sub = tk.StringVar(value="")
        ttk.Label(pf, textvariable=self._pose_text,
                  font=("Microsoft YaHei", 18, "bold")).pack(anchor="w")
        ttk.Label(pf, textvariable=self._pose_sub,
                  font=("Consolas", 9), foreground="#555").pack(anchor="w")

        table = ttk.LabelFrame(right, text="关节角 (deg)", padding=6)
        table.pack(side=tk.TOP, fill=tk.X, pady=6)
        cols = ("finger", "mcp", "pip", "dip")
        self.tree = ttk.Treeview(table, columns=cols, show="headings", height=5)
        for c, t, w in (("finger", "手指", 70), ("mcp", "MCP", 62),
                        ("pip", "PIP", 62), ("dip", "DIP", 62)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        for name in FINGERS:
            self.tree.insert("", tk.END, iid=name, values=(name, "-", "-", "-"))
        self.tree.pack(fill=tk.X)

        jf = ttk.LabelFrame(right, text="输出 JSON", padding=4)
        jf.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.json_text = tk.Text(jf, wrap="none", font=("Consolas", 9), height=20)
        self.json_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(jf, command=self.json_text.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.json_text.configure(yscrollcommand=sb.set)

    # ------------------------------------------------------------------
    def start(self):
        cfg = json.loads(json.dumps(self.cfg))
        cfg["gesture"]["mode"] = self.gmode_box.get()
        cfg["gesture"]["manual_class"] = self.gclass_box.get()
        self.worker = Worker(cfg, self.src_box.get())
        self.worker.start()
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self._status_text.set(f"启动中…（{self.src_box.get()}）")

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=3)
            if self.worker.is_alive():
                # 相机 read / MediaPipe 释放偶尔会卡住，这里不强等；daemon 线程随进程退出
                print("[WARN] 采集线程 3 s 内未退出，继续关闭界面")
            self.worker = None
        self.btn_start.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self._status_text.set("已停止")

    def snapshot(self):
        if self.worker is None or not self.worker.is_alive():
            messagebox.showinfo("提示", "请先开始采集")
            return
        os.makedirs(SNAP_DIR, exist_ok=True)
        self.worker.request_snapshot(SNAP_DIR)
        self._status_text.set(f"快照将保存到 {SNAP_DIR}")

    # ------------------------------------------------------------------
    def _poll(self):
        w = self.worker
        if w is not None:
            if w.error:
                self._status_text.set(f"错误：{w.error}")
                self.stop()
            else:
                if w.info and not self._info_text.get():
                    self._update_info(w)
                w.depth_view = bool(self._depth_view.get())
                with w.lock:
                    step = w.latest
                    rgb = w.latest_rgb
                if step is not None:
                    seq = step.frame.seq
                    if seq != self._last_seq:
                        self._last_seq = seq
                        self._update_step(step, rgb)
        self.root.after(self._poll_ms, self._poll)

    def _update_info(self, w: Worker):
        def fmt(k, v):
            if k == "laser" and isinstance(v, dict):
                on = "ON" if v.get("after") == 1 else "OFF"
                extra = [f"level {v['level']}" if "level" in v else "",
                         f"ldp {v['ldp']}" if "ldp" in v else ""]
                extra = ", ".join(x for x in extra if x)
                return f"laser: {on}" + (f" ({extra})" if extra else "") \
                       + (f" [{v['error']}]" if v.get("error") else "")
            return f"{k}: {v}"
        parts = [fmt(k, v) for k, v in w.info.items()]
        pf = getattr(w, "perf", None) or {}
        if pf:
            parts.append("runtime: " + ", ".join(
                x for x in (
                    f"topo {pf.get('topology')}" if pf.get("topology") else "",
                    "P-core" if pf.get("affinity") else "",
                    "prio+" if pf.get("boost") else "",
                ) if x))
        # intr 必须放最后：_update_step 每次刷新内参时按 "\nintr:" 截断重拼
        if w.pipeline is not None and w.pipeline.source.intrinsics is not None:
            parts.append(f"intr: {w.pipeline.source.intrinsics}")
        self._info_text.set("\n".join(parts))

    def _update_step(self, step, pre_rgb=None):
        payload = step.result.payload
        self._ui_tick += 1
        if step.frame.intrinsics is not None and step.frame.seq % 30 == 0:
            self._info_text.set(self._info_text.get().rsplit("\nintr:", 1)[0]
                                + f"\nintr: {step.frame.intrinsics}")

        errs = validate_payload(payload) if self._ui_tick % 10 == 1 else []
        hp = payload.get("hand_pose") or {}
        pose_cls = hp.get("class", "unknown")
        pose_lab = hp.get("label", pose_cls)
        self._pose_text.set(pose_lab)
        self._pose_sub.set(
            f"{pose_cls} · conf={float(hp.get('confidence', 0.0)):.2f}"
            f" · fingers={'/'.join(hp.get('fingers') or []) or '-'}"
            f" · src={hp.get('source', '-')}")
        single = (step.result.diag or {}).get("single_finger")
        extra = f" | single={single}" if single else ""
        read_ts = float(getattr(step, "read_ts", 0.0) or 0.0)
        lat_ms = (time.time() - read_ts) * 1000.0 if read_ts else 0.0
        self._status_text.set(
            f"{payload['status']} | pose={pose_cls}"
            f"({float(hp.get('confidence', 0.0)):.2f}) | gesture={payload['gesture']}"
            f"({step.gesture_conf:.2f}){extra} | valid={payload['valid_landmark_count']}/21"
            f" | fps={step.fps:.1f} | lat={lat_ms:.0f}ms" + (f" | SCHEMA:{errs}" if errs else "")
            + (f" | STEP-ERR:{self.worker.last_step_error[:60]}" if self.worker and
               getattr(self.worker, "last_step_error", "") else ""))

        if self._ui_tick % 2 == 1:          # 关节角表 ~15 Hz 且仅值变化时刷新，避免 Tk 重绘抖动
            fa = payload["finger_angles"]
            for name in FINGERS:
                a = fa.get(name)
                vals = (name, "-", "-", "-")
                if a:
                    vals = (name, *[("%.1f" % a[j]) if a.get(j) is not None else "-"
                                    for j in ("mcp", "pip", "dip")])
                if self._last_tree_vals.get(name) != vals:
                    self._last_tree_vals[name] = vals
                    self.tree.item(name, values=vals)

        if self._ui_tick % 6 == 1:          # JSON 面板降到 ~5 Hz 且仅内容变化时更新
            js = json.dumps(payload, ensure_ascii=False, indent=2)
            if js != self._last_json_str:
                self._last_json_str = js
                self.json_text.delete("1.0", tk.END)
                self.json_text.insert("1.0", js)
        self._refresh_view(step, pre_rgb)

    def _refresh_view(self, step=None, pre_rgb=None):
        if step is None:
            return
        cw = max(self.canvas.winfo_width(), 320)
        ch = max(self.canvas.winfo_height(), 240)
        src_h, src_w = step.frame.color_bgr.shape[:2]
        scale = min(cw / src_w, ch / src_h, self._preview_max / max(src_w, src_h))
        tw = max(2, int(src_w * scale))
        th = max(2, int(src_h * scale))
        if self.worker is not None:
            self.worker.target_size = (tw, th)

        if pre_rgb is not None and pre_rgb.shape[1] == tw and pre_rgb.shape[0] == th:
            rgb = pre_rgb
        else:
            if self._depth_view.get():
                img = draw_depth_preview(step.frame.depth_m, self.cfg["depth"]["z_min"],
                                         self.cfg["depth"]["z_max"])
            else:
                img = step.annotated
            rgb = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        im = Image.fromarray(rgb)
        if self._img_ref is None:
            self._img_ref = ImageTk.PhotoImage(im)
        else:
            self._img_ref.paste(im)      # 复用同一个 PhotoImage，省掉每帧重建 Tcl 图像对象
        ox = (cw - tw) // 2
        oy = (ch - th) // 2
        if self._canvas_item_id is None:
            self._canvas_item_id = self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._img_ref)
        else:
            self.canvas.coords(self._canvas_item_id, ox, oy)
            self.canvas.itemconfig(self._canvas_item_id, image=self._img_ref)

    # ------------------------------------------------------------------
    def on_close(self):
        try:
            self.stop()
        except Exception as e:
            print(f"[WARN] 停止时出错（忽略）：{e}")
        try:
            self.root.destroy()
        except Exception:
            pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)      # 跳过 MediaPipe 退出时的联网统计上报（无网会卡几十秒）


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--source", choices=["camera", "synthetic"], default=None)
    ap.add_argument("--autostart", action="store_true", help="启动后立即开始采集")
    ap.add_argument("--gesture", default=None, help="手动手势（覆盖分类网络）")
    ap.add_argument("--pose", choices=["mediapipe", "rtm"], default=None,
                    help="关键点后端：mediapipe 或 rtm（RTMDet+RTMPose）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.source:
        cfg["source"]["type"] = args.source
    if args.gesture:
        cfg["gesture"]["mode"] = "manual"
        cfg["gesture"]["manual_class"] = args.gesture
    if args.pose:
        pr = cfg.setdefault("pose_refine", {})
        if args.pose == "rtm":
            pr["enabled"], pr["mode"] = True, "full"
        else:
            pr["enabled"] = False

    # 进程级：退出 Win11 效率模式（EcoQoS）+ 提优先级；high_perf=false 可整体关闭
    try:
        perf = winperf.apply(cfg)
        print(f"[runtime] {perf}")
    except Exception as _e:
        print(f"[runtime] 跳过: {_e}")

    root = tk.Tk()
    app = App(root, cfg)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    if args.autostart:
        root.after(300, app.start)
    root.mainloop()


if __name__ == "__main__":
    main()
