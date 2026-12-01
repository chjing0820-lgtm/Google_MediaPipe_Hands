# -*- coding: utf-8 -*-
"""
Windows 低延迟运行时（v1.5）
============================

三个开关，都是进程级/线程级的系统设置，不改算法、不改数据，随时可关：

1. **退出 EcoQoS**：Win11 会把"长时间无窗口交互"的进程标记为效率模式
   （`ProcessPowerThrottling`），降优先级、限频、往 E-core 上赶。表现为
   运行时流畅、切窗口/开个浏览器之后突然一顿。这里把 EXECUTION_SPEED 的
   控制位关掉，让进程保持全速。
2. **P-core 绑定**：13 代以后的 Intel 是大小核（i7-13700KF = 8 P + 8 E）。
   Windows 默认会把普通线程往 E-core 塞，采集线程一旦落在 E-core，
   相机等帧的抖动会直接传导到画面。这里读 CPU 拓扑，把 E-core 从采集/推理
   线程的亲和掩码里剔掉。
3. **线程优先级**：采集/推理线程提到 ABOVE_NORMAL，主线程（Tk 事件循环）
   保持 NORMAL —— 两边抢 CPU 时先保帧。

全部失败都静默降级（返回 False 并记原因），不影响主流程。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import threading
from typing import Optional

_IS_WIN = sys.platform == "win32"

# --- Win32 常量 -------------------------------------------------------
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_ProcessPowerThrottling = 4
_RelationProcessorCore = 0

_THREAD_PRIORITY_ABOVE_NORMAL = 1
_THREAD_PRIORITY_HIGHEST = 2

_PRIO_CLASS = {"normal": 0x20, "above_normal": 0x8000, "high": 0x80}


class _POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", wt.DWORD), ("ControlMask", wt.DWORD), ("StateMask", wt.DWORD)]


class _GROUP_AFFINITY(ctypes.Structure):
    _fields_ = [("Mask", ctypes.c_ulonglong), ("Group", wt.WORD), ("Reserved", wt.WORD * 3)]


class _PROCESSOR_RELATIONSHIP(ctypes.Structure):
    # Flags, EfficiencyClass, Reserved[20], GroupCount, GroupMask[]
    _fields_ = [("Flags", ctypes.c_ubyte), ("EfficiencyClass", ctypes.c_ubyte),
                ("Reserved", ctypes.c_ubyte * 20), ("GroupCount", wt.WORD),
                ("GroupMask", _GROUP_AFFINITY * 1)]


class _LOGICAL_PROCESSOR_INFO_EX(ctypes.Structure):
    _fields_ = [("Relationship", wt.DWORD), ("Size", wt.DWORD),
                ("Processor", _PROCESSOR_RELATIONSHIP)]


_cache_lock = threading.Lock()
_topology_cache: Optional[dict] = None


def cpu_topology() -> dict:
    """
    读 Windows CPU 拓扑，返回：

        {"p_cores": [...逻辑号...], "e_cores": [...], "p_mask": int, "e_mask": int,
         "efficiency_classes": [每核的 EfficiencyClass]}

    EfficiencyClass 越小越"性能核"。只有一个核类（老 CPU / 非 Intel 混合架构）时
    全部算 P-core，绑定即为无操作。
    """
    global _topology_cache
    with _cache_lock:
        if _topology_cache is not None:
            return dict(_topology_cache)
        out = {"p_cores": [], "e_cores": [], "p_mask": 0, "e_mask": 0,
               "efficiency_classes": [], "ok": False, "note": ""}
        if not _IS_WIN:
            out["note"] = "非 Windows，跳过"
            _topology_cache = out
            return dict(out)
        try:
            k32 = ctypes.windll.kernel32
            buf = ctypes.create_string_buffer(4096)
            length = wt.DWORD(4096)
            if not k32.GetLogicalProcessorInformationEx(_RelationProcessorCore,
                                                        buf, ctypes.byref(length)):
                # 缓冲区可能不够，按返回长度重试一次
                buf = ctypes.create_string_buffer(length.value + 64)
                if not k32.GetLogicalProcessorInformationEx(_RelationProcessorCore,
                                                            buf, ctypes.byref(length)):
                    raise OSError(ctypes.get_last_error())
            idx = 0
            eff = []
            total = len(buf.raw)
            while idx + 8 <= total:
                relationship = int.from_bytes(buf.raw[idx:idx + 4], "little")
                size = int.from_bytes(buf.raw[idx + 4:idx + 8], "little")
                if size < 8:
                    break
                if relationship == _RelationProcessorCore and idx + 32 <= total:
                    base = idx + 8
                    eclass = buf.raw[base + 1]
                    gcount = int.from_bytes(buf.raw[base + 22:base + 24], "little")
                    mask = 0
                    gi = 0
                    while gi < max(1, gcount):
                        off = base + 24 + gi * 16
                        if off + 8 > total:
                            break
                        mask |= int.from_bytes(buf.raw[off:off + 8], "little")
                        gi += 1
                    if mask:
                        eff.append((eclass, mask))
                idx += size
            classes = sorted({e for e, _ in eff})
            out["efficiency_classes"] = classes
            bits = [bin(m).count("1") for _, m in eff]
            # 判据优先级：超线程（P-core 每物理核 2 逻辑）> EfficiencyClass。
            # 13 代实测：P 的 EfficiencyClass 反而更大，靠类号会绑反，故先用 HT。
            if len(set(bits)) > 1:
                p_mask = e_mask = 0
                for (e, m), b in zip(eff, bits):
                    if b >= 2:
                        p_mask |= m
                    else:
                        e_mask |= m
                note = f"{bin(p_mask).count('1')}P(HT) + {bin(e_mask).count('1')}E"
            elif len(classes) > 1:
                # 无 HT 信息时退回类号：类号大的一方当 P（13 代实测如此）
                p_mask = e_mask = 0
                for e, m in eff:
                    if e == classes[-1]:
                        p_mask |= m
                    else:
                        e_mask |= m
                note = f"{bin(p_mask).count('1')}P(class) + {bin(e_mask).count('1')}E"
            else:
                p_mask = 0
                for _, m in eff:
                    p_mask |= m
                e_mask = 0
                note = "单核类平台"
            out.update(p_cores=[i for i in range(64) if p_mask >> i & 1],
                       e_cores=[i for i in range(64) if e_mask >> i & 1],
                       p_mask=p_mask, e_mask=e_mask, note=note)
            out["ok"] = out["p_mask"] != 0
        except Exception as exc:
            out["note"] = f"拓扑读取失败: {exc}"
        _topology_cache = out
        return dict(out)


def _k32():
    """kernel32 绑定签名。ctypes 默认把 HANDLE 当 c_int，-1/-2 这类伪句柄会出错。"""
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.GetCurrentProcess.argtypes = []
    k.GetCurrentThread.restype = ctypes.c_void_p
    k.GetCurrentThread.argtypes = []
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, wt.DWORD]
    k.SetPriorityClass.restype = wt.BOOL
    k.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
    k.SetThreadPriority.restype = wt.BOOL
    k.GetThreadPriority.argtypes = [ctypes.c_void_p]
    k.GetThreadPriority.restype = ctypes.c_int
    k.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k.SetThreadAffinityMask.restype = ctypes.c_size_t
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_void_p, wt.DWORD]
    k.SetProcessInformation.restype = wt.BOOL
    return k


def disable_eco_qos() -> bool:
    """关闭 Win11 效率模式（EcoQoS / Power Throttling）。"""
    if not _IS_WIN:
        return False
    try:
        k32 = _k32()
        h = k32.GetCurrentProcess()
        st = _POWER_THROTTLING_STATE()
        st.Version = _PROCESS_POWER_THROTTLING_CURRENT_VERSION
        st.ControlMask = _PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        st.StateMask = 0                       # 0 = 不节流
        return bool(k32.SetProcessInformation(
            h, _ProcessPowerThrottling, ctypes.byref(st), ctypes.sizeof(st)))
    except Exception:
        return False


def set_process_priority(level: str = "above_normal") -> bool:
    if not _IS_WIN:
        return False
    try:
        val = _PRIO_CLASS.get(str(level).lower(), 0x8000)
        return bool(_k32().SetPriorityClass(_k32().GetCurrentProcess(), val))
    except Exception:
        return False


def bind_current_thread(mask: int) -> bool:
    """把**当前线程**绑到给定亲和掩码（采集/推理线程用 P-core 掩码）。"""
    if not _IS_WIN or not mask:
        return False
    try:
        k32 = _k32()
        return k32.SetThreadAffinityMask(k32.GetCurrentThread(), ctypes.c_size_t(mask)) != 0
    except Exception:
        return False


def boost_current_thread(level: str = "above_normal") -> bool:
    """把当前线程优先级提到 ABOVE_NORMAL / HIGHEST。"""
    if not _IS_WIN:
        return False
    try:
        v = _THREAD_PRIORITY_HIGHEST if str(level).lower() == "highest" else _THREAD_PRIORITY_ABOVE_NORMAL
        return bool(_k32().SetThreadPriority(_k32().GetCurrentThread(), v))
    except Exception:
        return False


def apply(cfg: Optional[dict] = None) -> dict:
    """
    统一入口（进程级）：退出 EcoQoS + 提进程优先级。
    cfg 取 `runtime` 段：

        "runtime": {"high_perf": true, "bind_pcores": true, "worker_priority": "above_normal"}

    - high_perf=False 时完全不碰系统设置（便于 A/B 对照）
    - 线程级的 P-core 绑定与提优先级由 `bind_thread_pcores()` 在工作线程里调用
    - 返回一份可打印的生效报告
    """
    c = (cfg or {}).get("runtime", {}) or {}
    rep = {"enabled": bool(c.get("high_perf", True)), "eco_qos_off": False,
           "prio": False, "topology": "", "thread_idx": None}
    topo = cpu_topology()
    rep["topology"] = topo.get("note", "")
    if not rep["enabled"]:
        return rep
    rep["eco_qos_off"] = disable_eco_qos()
    rep["prio"] = set_process_priority(c.get("worker_priority", "above_normal"))
    try:
        rep["thread_idx"] = threading.get_native_id()
    except Exception:
        pass
    return rep


def bind_thread_pcores(cfg: Optional[dict] = None, boost: bool = True) -> dict:
    """在工作线程（采集/推理）里调用：只绑 P-core + 提优先级。"""
    c = (cfg or {}).get("runtime", {}) or {}
    rep = {"affinity": False, "boost": False, "topology": ""}
    if not bool(c.get("high_perf", True)):
        return rep
    topo = cpu_topology()
    rep["topology"] = topo.get("note", "")
    if bool(c.get("bind_pcores", True)) and topo.get("p_mask"):
        rep["affinity"] = bind_current_thread(topo["p_mask"])
    if boost:
        rep["boost"] = boost_current_thread(c.get("worker_priority", "above_normal"))
    return rep
