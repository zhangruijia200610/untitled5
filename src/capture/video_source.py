"""视频/帧采集模块。

支持本机摄像头（整数索引）、本地视频文件、RTSP 流。
以迭代器方式逐帧产出，便于在管线中流式处理。
"""
from __future__ import annotations

from typing import Iterator, Optional, Union

import cv2
import numpy as np


class VideoSource:
    def __init__(self, source: Union[int, str] = 0, loop: bool = False) -> None:
        self.source = source
        self.loop = loop
        self.cap: Optional[cv2.VideoCapture] = None

    def open(self) -> "VideoSource":
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {self.source}")
        return self

    @property
    def fps(self) -> float:
        if self.cap is None:
            return 0.0
        return self.cap.get(cv2.CAP_PROP_FPS) or 0.0

    @property
    def size(self) -> tuple[int, int]:
        if self.cap is None:
            return (0, 0)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def frames(self) -> Iterator[np.ndarray]:
        if self.cap is None:
            self.open()
        assert self.cap is not None
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if self.loop and isinstance(self.source, str):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            yield frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.release()
