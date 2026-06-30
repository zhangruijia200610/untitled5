"""鼠标自动控制：把目标在画面中的位置转成鼠标动作。

两种模式（Windows 专用，ctypes 调 user32，零依赖）：

- absolute：SetCursorPos 把系统光标移到目标对应的屏幕位置。
  适合"在自己窗口里演示跟随"。对锁定光标/读 raw input 的软件无效。

- relative：SendInput 发相对位移增量，按"目标与画面中心的偏差"做比例控制，
  驱动镜头把目标转回中心。适合无人机/云台等 mouse-look 软件
  （它们把光标锁在屏幕中心、只读移动增量）。

- interception：与 relative 控制律相同，但位移通过 Interception 内核驱动注入，
  绕过只认真实硬件、过滤 SendInput 注入的软件。需先安装 Interception 驱动。

仅移动，不点击。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Tuple

from src.core.types import Point

if ctypes.sizeof(ctypes.c_void_p) == 8:
    _ULONG_PTR = ctypes.c_ulonglong
else:
    _ULONG_PTR = ctypes.c_ulong

_MOUSEEVENTF_MOVE = 0x0001
_INPUT_MOUSE = 0


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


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


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


class MouseController:
    def __init__(
        self,
        enabled: bool = False,
        mode: str = "absolute",
        smoothing: float = 0.25,
        deadzone: float = 8.0,
        max_step: float = 60.0,
        invert_x: bool = False,
        invert_y: bool = False,
        kp: float = 0.35,
        ki: float = 0.02,
        kd: float = 0.1,
        integral_limit: float = 1500.0,
        max_accel: float = 12.0,
        x_scale: float = 1.0,
        y_scale: float = 1.0,
    ) -> None:
        self.enabled = enabled
        self.active = True          # 全局热键可临时暂停控制（不退出程序）
        self.mode = mode
        self.smoothing = min(max(smoothing, 0.0), 1.0)
        self.deadzone = deadzone
        self.max_step = max_step    # 速度上限：单帧最大位移
        self.invert_x = invert_x
        self.invert_y = invert_y
        # PID 控制（relative/interception）+ 限速 / 限加速
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit  # 积分限幅，防 windup
        self.max_accel = max_accel            # 加速度上限：单帧输出变化上限，防突变
        self.x_scale = x_scale                # 水平输出缩放
        self.y_scale = y_scale                # 垂直输出缩放（上下震荡大就调小）
        self._ix = 0.0
        self._iy = 0.0             # 积分项
        self._pex = 0.0
        self._pey = 0.0            # 上一帧误差（微分用）
        self._vx = 0.0
        self._vy = 0.0             # 上一帧输出位移（限加速用）

        self._interception = None
        self._user32 = ctypes.windll.user32 if enabled else None
        if enabled:
            self.screen_w = self._user32.GetSystemMetrics(0)
            self.screen_h = self._user32.GetSystemMetrics(1)
            self._user32.SendInput.argtypes = (
                wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
            self._user32.SendInput.restype = wintypes.UINT
            if mode == "interception":
                self._init_interception()
        else:
            self.screen_w = self.screen_h = 0

    def _init_interception(self) -> None:
        """加载 Interception 驱动并自动探测鼠标设备。失败给出清晰指引。"""
        try:
            import interception
        except ImportError as e:
            raise RuntimeError(
                "interception 模式需要 interception-python 与 pynput，"
                "请先 pip install interception-python pynput") from e
        try:
            interception.auto_capture_devices(keyboard=False, mouse=True)
        except Exception as e:
            raise RuntimeError(
                "Interception 驱动未就绪：请先安装内核驱动（管理员运行 "
                "install-interception.exe /install 后重启），再启用本模式。"
                f"原始错误: {type(e).__name__}: {e}") from e
        self._interception = interception

    def control(self, aim: Point, frame_size: Tuple[int, int]) -> None:
        """根据当前模式把画面坐标 aim 转成鼠标动作。"""
        if not self.enabled or not self.active:
            return
        if self.mode in ("relative", "interception"):
            self._steer(aim, frame_size)
        else:
            self._follow(aim, frame_size)

    # ---- absolute：移到目标对应屏幕位置 ----
    def _follow(self, aim: Point, frame_size: Tuple[int, int]) -> None:
        fw, fh = frame_size
        if fw <= 0 or fh <= 0:
            return
        tx = aim[0] / fw * self.screen_w
        ty = aim[1] / fh * self.screen_h
        cur = _POINT()
        self._user32.GetCursorPos(ctypes.byref(cur))
        a = self.smoothing
        nx = int(cur.x + (tx - cur.x) * a)
        ny = int(cur.y + (ty - cur.y) * a)
        self._user32.SetCursorPos(nx, ny)

    def reset(self) -> None:
        """目标切换时清空 PID 与限速状态，避免历史积分/速度造成突跳。"""
        self._ix = self._iy = 0.0
        self._pex = self._pey = 0.0
        self._vx = self._vy = 0.0

    # ---- relative：PID 把"目标与画面中心偏差"转成相对位移，再限速/限加速 ----
    def _steer(self, aim: Point, frame_size: Tuple[int, int]) -> None:
        fw, fh = frame_size
        if fw <= 0 or fh <= 0:
            return
        ex = aim[0] - fw / 2.0
        ey = aim[1] - fh / 2.0
        if self.invert_x:
            ex = -ex
        if self.invert_y:
            ey = -ey
        # 死区：基本对准就不动（量测已经过卡尔曼去抖），并泄放积分防漂移
        if (ex * ex + ey * ey) ** 0.5 < self.deadzone:
            ex = ey = 0.0
            self._ix *= 0.5
            self._iy *= 0.5
        # PID（逐轴）
        self._ix = _clamp(self._ix + ex, -self.integral_limit, self.integral_limit)
        self._iy = _clamp(self._iy + ey, -self.integral_limit, self.integral_limit)
        dex = ex - self._pex
        dey = ey - self._pey
        self._pex, self._pey = ex, ey
        ux = self.kp * ex + self.ki * self._ix + self.kd * dex
        uy = self.kp * ey + self.ki * self._iy + self.kd * dey
        # 按轴缩放：单独压小某个方向（如上下）的响应
        ux *= self.x_scale
        uy *= self.y_scale
        # 速度上限
        ux = _clamp(ux, -self.max_step, self.max_step)
        uy = _clamp(uy, -self.max_step, self.max_step)
        # 加速度上限：限制相对上一帧输出的变化量，防突变
        ux = self._vx + _clamp(ux - self._vx, -self.max_accel, self.max_accel)
        uy = self._vy + _clamp(uy - self._vy, -self.max_accel, self.max_accel)
        self._vx, self._vy = ux, uy
        idx, idy = int(round(ux)), int(round(uy))
        if idx == 0 and idy == 0:
            return
        if self._interception is not None:      # 驱动级注入
            self._interception.move_relative(idx, idy)
        else:                                   # SendInput 注入
            self._send_move(idx, idy)

    def _send_move(self, dx: int, dy: int) -> None:
        inp = _INPUT()
        inp.type = _INPUT_MOUSE
        inp.mi = _MOUSEINPUT(dx, dy, 0, _MOUSEEVENTF_MOVE, 0, 0)
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
