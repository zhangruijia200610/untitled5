"""鼠标控制诊断脚本：脱离检测，单独验证 SendInput 相对位移是否生效。

用途：排查"控制不了"到底是哪一环。
- 倒计时几秒，期间把焦点切到要测试的窗口（无人机软件 / 记事本 / 桌面）。
- 然后脚本发一串相对位移：先右、再左、再下、再上，画一个来回。
- 观察：
    * 在桌面/记事本里：系统光标会不会移动 -> 验证 OS 级注入是否生效。
    * 在无人机软件里：镜头会不会转 -> 验证该软件认不认 SendInput。

用法:
    python scripts/test_mouse.py                # 默认每步 dx=8，共若干步
    python scripts/test_mouse.py --step 15 --count 60 --delay 4
"""
from __future__ import annotations

import argparse
import ctypes
import time
from ctypes import wintypes

if ctypes.sizeof(ctypes.c_void_p) == 8:
    _ULONG_PTR = ctypes.c_ulonglong
else:
    _ULONG_PTR = ctypes.c_ulong

_MOUSEEVENTF_MOVE = 0x0001
_INPUT_MOUSE = 0


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _INPUT(ctypes.Structure):
    class _I(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT)]

    _anonymous_ = ("i",)
    _fields_ = [("type", wintypes.DWORD), ("i", _I)]


_user32 = ctypes.windll.user32
_user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
_user32.SendInput.restype = wintypes.UINT


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def cursor_pos() -> tuple[int, int]:
    p = _POINT()
    _user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def send_move(dx: int, dy: int) -> int:
    inp = _INPUT()
    inp.type = _INPUT_MOUSE
    inp.mi = _MOUSEINPUT(dx, dy, 0, _MOUSEEVENTF_MOVE, 0, 0)
    return _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))


def make_emitter(use_interception: bool):
    """返回一个 move(dx,dy) 发送函数：SendInput 或 Interception 驱动注入。"""
    if not use_interception:
        return send_move, "SendInput"
    import interception
    interception.auto_capture_devices(keyboard=False, mouse=True)

    def _move(dx: int, dy: int) -> int:
        interception.move_relative(dx, dy)
        return 1

    return _move, "Interception"


def sweep(step: int, count: int, pause: float, emit, backend: str) -> None:
    # 右 -> 左 -> 下 -> 上，每段 count 步
    for name, (dx, dy) in (("右", (step, 0)), ("左", (-step, 0)),
                           ("下", (0, step)), ("上", (0, -step))):
        print(f"  方向 {name}: dx={dx} dy={dy} x{count}")
        for _ in range(count):
            before = cursor_pos()
            ret = emit(dx, dy)
            after = cursor_pos()
            time.sleep(pause)
        moved = (after[0] - before[0], after[1] - before[1])
        print(f"    {backend} 返回={ret}  最后一步光标变化={moved}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SendInput 相对位移诊断")
    ap.add_argument("--step", type=int, default=8, help="每步像素位移")
    ap.add_argument("--count", type=int, default=40, help="每个方向步数")
    ap.add_argument("--delay", type=float, default=3.0, help="开始前倒计时秒（切焦点用）")
    ap.add_argument("--pause", type=float, default=0.01, help="每步间隔秒")
    ap.add_argument("--interception", action="store_true",
                    help="用 Interception 驱动注入（需已装驱动并重启），否则用 SendInput")
    args = ap.parse_args()

    emit, backend = make_emitter(args.interception)
    print(f"注入方式: {backend}")

    print(f"开始前 {args.delay:.0f} 秒：现在把焦点切到你要测试的窗口"
          f"（无人机软件 / 记事本 / 桌面）...")
    for i in range(int(args.delay), 0, -1):
        print(f"  {i}")
        time.sleep(1.0)

    print("开始发送相对位移。观察光标 / 镜头是否移动：")
    sweep(args.step, args.count, args.pause, emit, backend)
    print("结束。若桌面光标会动但无人机软件里镜头不动 -> 该方式仍被过滤。")


if __name__ == "__main__":
    main()
