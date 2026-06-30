"""卡尔曼滤波轨迹预测（阶段三 baseline）。

匀速模型：状态 [x, y, vx, vy]，逐帧 predict/update 跑完历史点估计
当前位置与速度，再无量测地外推 predict_len 步得到未来轨迹。
零训练成本，短时（≈1s）效果好，作为 LSTM 的对照 baseline。

predict(history) 每次都基于完整历史重算，不保留内部状态，便于
目标切换时直接复用。
"""
from __future__ import annotations

from typing import List

import numpy as np

from src.core.types import Point


class KalmanPredictor:
    def __init__(self, predict_len: int = 15, history_len: int = 30) -> None:
        self.predict_len = predict_len
        self.history_len = history_len
        # 状态转移：位置 += 速度（dt=1 帧）
        self.F = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]], dtype=float)
        # 量测：只观测位置
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=float)
        self.Q = np.eye(4) * 1.0    # 过程噪声
        self.R = np.eye(2) * 4.0    # 量测噪声（像素抖动）

    def predict(self, history: List[Point]) -> List[Point]:
        """输入历史中心点序列，返回未来 predict_len 个预测点。"""
        pts = list(history)[-self.history_len:]
        if len(pts) < 2:
            return []

        x = np.array([pts[0][0], pts[0][1], 0.0, 0.0])
        P = np.eye(4) * 1000.0
        I = np.eye(4)

        for px, py in pts[1:]:
            x = self.F @ x
            P = self.F @ P @ self.F.T + self.Q
            z = np.array([px, py])
            y = z - self.H @ x
            S = self.H @ P @ self.H.T + self.R
            K = P @ self.H.T @ np.linalg.inv(S)
            x = x + K @ y
            P = (I - K @ self.H) @ P

        future: List[Point] = []
        for _ in range(self.predict_len):
            x = self.F @ x
            future.append((float(x[0]), float(x[1])))
        return future


class KalmanSmoother:
    """对目标中心做卡尔曼去抖，输出平滑后的"当前位置"估计（匀速模型）。

    与 KalmanPredictor 不同：本类保留内部状态，逐帧 update(量测)->滤波位置，
    用于把抖动的检测框中心滤平再喂给鼠标控制。目标切换时调用 reset()。
    q 越小 / r 越大 越平滑（也越滞后）。
    """

    def __init__(self, q: float = 1.0, r: float = 8.0) -> None:
        self.F = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]], dtype=float)
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=float)
        self.Q = np.eye(4) * q      # 过程噪声：越大越信运动、跟得快
        self.R = np.eye(2) * r      # 量测噪声：越大越信预测、越平滑
        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None

    def reset(self) -> None:
        self._x = None
        self._P = None

    def velocity(self) -> Point:
        """当前滤波速度估计（像素/帧），用于速度前馈/提前量。"""
        if self._x is None:
            return (0.0, 0.0)
        return (float(self._x[2]), float(self._x[3]))

    def update(self, z: Point) -> Point:
        zx, zy = float(z[0]), float(z[1])
        if self._x is None:
            self._x = np.array([zx, zy, 0.0, 0.0])
            self._P = np.eye(4) * 500.0
            return (zx, zy)
        # predict
        self._x = self.F @ self._x
        self._P = self.F @ self._P @ self.F.T + self.Q
        # update
        zv = np.array([zx, zy])
        y = zv - self.H @ self._x
        S = self.H @ self._P @ self.H.T + self.R
        K = self._P @ self.H.T @ np.linalg.inv(S)
        self._x = self._x + K @ y
        self._P = (np.eye(4) - K @ self.H) @ self._P
        return (float(self._x[0]), float(self._x[1]))
