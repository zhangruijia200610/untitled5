"""可视化：检测框 / 轨迹 / FPS 绘制。"""
from __future__ import annotations

import time
from collections import deque
from typing import Deque, List, Optional, Sequence

import cv2
import numpy as np

from src.core.types import Detection, Point, Track

# 每个类别一个固定颜色（BGR）
_PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
]


def _color(idx: int) -> tuple[int, int, int]:
    return _PALETTE[idx % len(_PALETTE)]


class FPSMeter:
    """基于滑动窗口的平滑 FPS 估计。"""

    def __init__(self, window: int = 30) -> None:
        self._ts: Deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        self._ts.append(time.perf_counter())
        if len(self._ts) < 2:
            return 0.0
        span = self._ts[-1] - self._ts[0]
        return (len(self._ts) - 1) / span if span > 0 else 0.0


class Drawer:
    def __init__(self, draw_conf: bool = True, draw_fps: bool = True) -> None:
        self.draw_conf = draw_conf
        self.draw_fps = draw_fps

    def draw_detections(self, frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det.bbox)
            color = _color(det.cls)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = det.label
            if self.draw_conf:
                text = f"{det.label} {det.conf:.2f}"
            self._label(frame, text, x1, y1, color)
        return frame

    def draw_tracks(self, frame: np.ndarray, tracks: Sequence[Track],
                    target_id: Optional[int] = None) -> np.ndarray:
        """画所有目标的检测框；仅对锁定目标画历史(实线)与预测(虚线)轨迹。"""
        for trk in tracks:
            x1, y1, x2, y2 = (int(v) for v in trk.bbox)
            is_target = trk.track_id == target_id
            color = (0, 255, 255) if is_target else _color(trk.track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_target else 2)
            if is_target:
                self._label(frame, "TARGET", x1, y1, color)
                self._polyline(frame, list(trk.history), (0, 255, 0), dashed=False)
                self._polyline(frame, trk.predicted, (0, 0, 255), dashed=True)
        return frame

    def draw_fps_overlay(self, frame: np.ndarray, fps: float, count: int) -> np.ndarray:
        if not self.draw_fps:
            return frame
        cv2.putText(frame, f"FPS: {fps:.1f}  Objects: {count}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        return frame

    @staticmethod
    def _label(frame: np.ndarray, text: str, x: int, y: int, color) -> None:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(frame, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _polyline(frame: np.ndarray, pts: List[Point], color, dashed: bool) -> None:
        if len(pts) < 2:
            return
        ipts = [(int(x), int(y)) for x, y in pts]
        if not dashed:
            cv2.polylines(frame, [np.array(ipts, dtype=np.int32)], False, color, 2)
        else:
            for i in range(1, len(ipts), 2):
                cv2.line(frame, ipts[i - 1], ipts[i], color, 2)
