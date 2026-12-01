# -*- coding: utf-8 -*-
"""按窗口标题发送 WM_CLOSE：自动化验证 GUI 能否正常关闭（python tools/gui_close_test.py 灵巧手）"""
import ctypes, sys, time
from ctypes import wintypes

u = ctypes.windll.user32
title_part = sys.argv[1] if len(sys.argv) > 1 else "灵巧手"
found = []

EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


@EnumProc
def cb(hwnd, _):
    n = u.GetWindowTextLengthW(hwnd)
    if n:
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        if title_part in buf.value:
            found.append((hwnd, buf.value))
    return True


u.EnumWindows(cb, 0)
print("found", found)
for hwnd, t in found:
    u.PostMessageW(hwnd, 0x0010, 0, 0)
time.sleep(0.5)
