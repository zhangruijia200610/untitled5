"""模块间通信的核心数据结构。

各模块只依赖这里定义的结构，便于替换具体实现
（如把 ByteTrack 换成 DeepSORT 不影响其他模块）。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

BBox = Tuple[float, float, float, float]   # (x1, y1, x2, y2)
Point = Tuple[float, float]                # (x, y)


@dataclass
class Detection:
    """单帧中的一个检测结果。track_id 仅在追踪模式下由 ByteTrack 分配。"""
    bbox: BBox
    conf: float
    cls: int
    label: str = ""
    track_id: Optional[int] = None

    @property
    def center(self) -> Point:
        """检测框底边中心，贴近车辆与地面接触点，利于轨迹建模。"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


@dataclass
class Track:
    """带稳定身份的追踪目标（跨帧一致的 track_id）。"""
    track_id: int
    bbox: BBox
    cls: int
    conf: float
    label: str = ""
    history: Deque[Point] = field(default_factory=lambda: deque(maxlen=60))
    predicted: List[Point] = field(default_factory=list)

    @property
    def center(self) -> Point:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    def update(self, bbox: BBox, conf: float) -> None:
        self.bbox = bbox
        self.conf = conf
        self.history.append(self.center)


@dataclass
class Trajectory:
    """轨迹预测的输入/输出容器。"""
    track_id: int
    history: List[Point]
    future: List[Point] = field(default_factory=list)
