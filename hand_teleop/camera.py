# -*- coding: utf-8 -*-
"""
Gemini 2 采集（硬件 D2C）
=========================

关键点：
* 彩色流按配置开启（默认 640×480@30 MJPG），再通过
  `pipeline.get_d2c_depth_profile_list(color_profile, OBAlignMode.HW_MODE)`
  取与彩色配对的深度档位，开启深度流并 `set_align_mode(HW_MODE)`。
  → 深度图与彩色图逐像素对齐，**不需要也不允许任何软件对齐**。
* 深度 uint16 → 乘以 depth_scale 得 mm → 除以 1000 得 m。
* 内参每帧从彩色流 profile 读取（不是深度流 profile），并检测是否变化。
* 若某帧深度与彩色分辨率不一致，直接丢弃该帧并报错（说明硬件对齐没生效）。
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .types import CameraFrame, Intrinsics

# OBFormat 名字 → 字符串
_FMT = {"MJPG": "MJPG", "YUYV": "YUYV", "RGB": "RGB", "BGR": "BGR",
        "UYVY": "UYVY", "Y16": "Y16", "Y14": "Y14", "Y8": "Y8"}


def enumerate_devices() -> list:
    """返回 [(name, sn, vid, pid)]，无 SDK / 无设备时返回空列表。"""
    try:
        from pyorbbecsdk import Context
        ctx = Context()
        dl = ctx.query_devices()
        out = []
        for i in range(dl.get_count()):
            out.append((dl.get_device_name_by_index(i),
                        dl.get_device_serial_number_by_index(i),
                        dl.get_device_vid_by_index(i),
                        dl.get_device_pid_by_index(i)))
        return out
    except Exception:
        return []


def _frame_to_bgr(frame) -> Optional[np.ndarray]:
    from pyorbbecsdk import OBFormat
    if frame is None:
        return None
    fmt = frame.get_format()
    w, h = frame.get_width(), frame.get_height()
    raw = np.frombuffer(frame.get_data(), dtype=np.uint8)
    try:
        if fmt == OBFormat.MJPG:
            return cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if fmt == OBFormat.RGB:
            return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        if fmt == OBFormat.YUYV:
            return cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
        if fmt == OBFormat.UYVY:
            return cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
        if fmt == OBFormat.Y8:
            return cv2.cvtColor(raw.reshape(h, w), cv2.COLOR_GRAY2BGR)
        if fmt == OBFormat.NV12:
            return cv2.cvtColor(raw.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
        if fmt == OBFormat.NV21:
            return cv2.cvtColor(raw.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV21)
        if fmt == OBFormat.I420:
            return cv2.cvtColor(raw.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
    except Exception:
        return None
    return None


def _depth_to_m(frame) -> Optional[np.ndarray]:
    """Y16/Y14 深度帧 → float32，单位 m。"""
    from pyorbbecsdk import OBFormat
    if frame is None or frame.get_format() not in (OBFormat.Y16, OBFormat.Y14):
        return None
    w, h = frame.get_width(), frame.get_height()
    raw = np.frombuffer(frame.get_data(), dtype=np.uint16).reshape(h, w)
    return raw.astype(np.float32) * float(frame.get_depth_scale()) * 0.001


class Gemini2Camera:
    """单实例持有一条 Pipeline，线程内顺序调用 start/read/close。"""

    def __init__(self, cfg: dict):
        c = cfg.get("camera", {})
        self.width = int(c.get("width", 640))
        self.height = int(c.get("height", 480))
        self.fps = int(c.get("fps", 30))
        self.color_format = str(c.get("color_format", "MJPG"))
        self.timeout_ms = int(c.get("timeout_ms", 100))
        self.warmup = int(c.get("warmup_frames", 5))
        self.auto_restart = bool(c.get("auto_restart", True))
        self.restart_after_miss = max(3, int(c.get("restart_after_miss", 20)))
        self.min_fps_restart = float(c.get("min_fps_restart", 18.0))
        self.max_restarts = int(c.get("max_restarts", 5))
        lz = c.get("laser", {}) or {}
        self.laser_enabled = bool(lz.get("enabled", True))
        self.laser_energy = int(lz.get("energy_level", 0) or 0)

        self._pipeline = None
        self._device = None
        self._info: dict = {}
        self._intr: Optional[Intrinsics] = None
        self._seq = 0
        self._last_intr_key = None
        self._miss = 0
        self.restarts = 0
        self._ticks: list = []
        self._last_restart_ts = 0.0
        self._starting = False

    # ------------------------------------------------------------------
    @property
    def info(self) -> dict:
        return dict(self._info)

    @property
    def intrinsics(self) -> Optional[Intrinsics]:
        return self._intr

    def _apply_laser(self) -> None:
        """
        开关激光投射器。Gemini 2 的深度靠双目 + 红外结构光去补纹理，
        关掉激光后皮肤、白墙、衣裳这类弱纹理表面会大面积丢深度，手指边缘尤其明显。
        这里只读一次现值，仅在需要时写入，写完回读；任何失败都记录而不抛出。
        """
        st: dict = {}
        try:
            from pyorbbecsdk import OBPropertyID as P
            cur = int(self._device.get_int_property(P.OB_PROP_LASER_BOOL))
            st["before"] = cur
            want = 1 if self.laser_enabled else 0
            if cur != want:
                self._device.set_int_property(P.OB_PROP_LASER_BOOL, want)
            st["after"] = int(self._device.get_int_property(P.OB_PROP_LASER_BOOL))

            hw = int(self._device.get_int_property(P.OB_PROP_LASER_HW_ENERGY_LEVEL_INT))
            st["hw_level"] = hw
            if self.laser_energy > 0 and st["after"] == 1:
                lvl = max(1, min(self.laser_energy, max(1, hw)))
                if int(self._device.get_int_property(P.OB_PROP_LASER_ENERGY_LEVEL_INT)) != lvl:
                    self._device.set_int_property(P.OB_PROP_LASER_ENERGY_LEVEL_INT, lvl)
            if st["after"] == 1:
                st["level"] = int(self._device.get_int_property(P.OB_PROP_LASER_ENERGY_LEVEL_INT))
            st["ldp"] = int(self._device.get_int_property(P.OB_PROP_LDP_BOOL))
        except Exception as exc:      # 属性不支持 / 设备忙 → 保留原状
            st["error"] = str(exc)
        self._info["laser"] = st

    def start(self) -> dict:
        from pyorbbecsdk import (Config, OBAlignMode, OBFormat,
                                 OBFrameAggregateOutputMode, OBSensorType, Pipeline)

        if self._pipeline is not None:
            return self.info

        self._pipeline = Pipeline()
        self._device = self._pipeline.get_device()
        di = self._device.get_device_info()
        self._info = {
            "name": str(di.get_name()),
            "sn": str(di.get_serial_number()),
            "firmware": str(di.get_firmware_version()),
            "connection": str(di.get_connection_type()),
        }

        # ---- 激光/结构光投射器：默认打开，提升皮肤、白墙等弱纹理表面的深度 ----
        self._apply_laser()

        cfg = Config()
        color_list = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        color_profile = None
        for fmt_name in (self.color_format, "MJPG", "YUYV"):   # 逐级回退
            try:
                color_profile = color_list.get_video_stream_profile(
                    self.width, self.height,
                    getattr(OBFormat, _FMT.get(fmt_name, "MJPG")), self.fps)
                break
            except Exception:
                color_profile = None
        if color_profile is None:
            color_profile = color_list.get_default_video_stream_profile()
        cfg.enable_stream(color_profile)

        # ---- 硬件 D2C：拿与彩色配对的深度档位 ----
        d2c = self._pipeline.get_d2c_depth_profile_list(color_profile, OBAlignMode.HW_MODE)
        if d2c is None or len(d2c) == 0:
            self._pipeline.stop()
            self._pipeline = None
            raise RuntimeError("该设备/该彩色档位不支持硬件 D2C，"
                               "本项目禁止软件对齐，请更换分辨率或格式")
        depth_profile = None
        for i in range(len(d2c)):
            vp = d2c[i].as_video_stream_profile()
            if vp.get_format() == OBFormat.Y16 and vp.get_fps() == color_profile.get_fps():
                depth_profile = vp
                break
        if depth_profile is None:
            depth_profile = d2c[0].as_video_stream_profile()
        cfg.enable_stream(depth_profile)
        cfg.set_align_mode(OBAlignMode.HW_MODE)
        cfg.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)

        self._pipeline.start(cfg)
        self._info.update({
            "color": f"{color_profile.get_width()}x{color_profile.get_height()}@{color_profile.get_fps()}fps",
            "depth": f"{depth_profile.get_width()}x{depth_profile.get_height()}@{depth_profile.get_fps()}fps",
            "align": "HW_MODE",
        })

        # 预热，丢掉前几帧（自动曝光/深度稳住）
        self._starting = True
        try:
            for _ in range(self.warmup):
                self.read(timeout_ms=200)
        finally:
            self._starting = False
            self._miss = 0
            self._ticks.clear()
        return self.info

    # ------------------------------------------------------------------
    def read(self, timeout_ms: Optional[int] = None) -> Optional[CameraFrame]:
        if self._pipeline is None:
            raise RuntimeError("相机未启动，先调用 start()")

        frames = self._pipeline.wait_for_frames(timeout_ms or self.timeout_ms)
        if frames is None:
            self._on_miss()
            return None
        cf = frames.get_color_frame()
        df = frames.get_depth_frame()
        if cf is None or df is None:
            self._on_miss()
            return None

        color = _frame_to_bgr(cf)
        depth_m = _depth_to_m(df)
        if color is None or depth_m is None:
            self._on_miss()
            return None
        self._miss = 0

        # 硬件 D2C 自检：分辨率必须一致
        if color.shape[0] != depth_m.shape[0] or color.shape[1] != depth_m.shape[1]:
            raise RuntimeError(
                f"深度 {depth_m.shape[1]}x{depth_m.shape[0]} 与彩色 "
                f"{color.shape[1]}x{color.shape[0]} 不一致，硬件 D2C 未生效")

        # 内参：每帧从彩色流 profile 读取
        key = None
        try:
            vp = cf.get_stream_profile().as_video_stream_profile()
            k = vp.get_intrinsic()
            key = (vp.get_width(), vp.get_height(), float(k.fx), float(k.fy),
                   float(k.cx), float(k.cy))
            if key != self._last_intr_key:
                self._last_intr_key = key
            self._intr = Intrinsics(fx=float(k.fx), fy=float(k.fy),
                                    cx=float(k.cx), cy=float(k.cy),
                                    width=int(vp.get_width()), height=int(vp.get_height()))
        except Exception:
            if self._intr is None:
                raise RuntimeError("无法读取彩色流内参")

        self._seq += 1
        self._check_fps()
        return CameraFrame(color_bgr=color, depth_m=depth_m, intrinsics=self._intr,
                           timestamp_s=float(cf.get_timestamp_us()) / 1e6,
                           seq=self._seq, hw_aligned=True)

    # ------------------------------------------------------------------
    def _check_fps(self):
        """
        帧率看门狗：彩色流被固件卡到 15 fps 时，取帧不会"失败"，只是慢，
        丢帧计数抓不到。这里用 2 s 滑动窗口判断实际帧率，低于阈值就重启取流。
        """
        now = time.time()
        self._ticks.append(now)
        while self._ticks and now - self._ticks[0] > 2.0:
            self._ticks.pop(0)
        if (self._starting or not self.auto_restart
                or len(self._ticks) < 12
                or self.restarts >= self.max_restarts
                or now - self._last_restart_ts < 6.0):
            return
        fps = len(self._ticks) / max(1e-3, now - self._ticks[0])
        if fps >= self.min_fps_restart:
            return
        self._last_restart_ts = now
        self.restarts += 1
        self._ticks.clear()
        try:
            self.close()
        except Exception:
            pass
        try:
            time.sleep(0.3)
            self.start()
            self._info["restarts"] = self.restarts
        except Exception:
            self._pipeline = None

    # ------------------------------------------------------------------
    def _on_miss(self):
        """连续丢帧达到阈值 → 重启取流（USB2.0 长时间运行偶发停帧的自愈）。"""
        self._miss += 1
        if self._starting or not self.auto_restart or self._miss < self.restart_after_miss:
            return
        self._miss = 0
        self.restarts += 1
        self._last_restart_ts = time.time()
        try:
            self.close()
        except Exception:
            pass
        try:
            time.sleep(0.3)
            self.start()
            self._info["restarts"] = self.restarts
        except Exception:
            self._pipeline = None

    # ------------------------------------------------------------------
    def close(self):
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
        self._pipeline = None
        self._device = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()
