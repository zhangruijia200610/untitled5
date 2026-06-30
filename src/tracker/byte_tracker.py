"""多目标追踪状态管理（阶段二）。

检测框与 track_id 的关联由 Ultralytics 内置 ByteTrack 完成
（见 detector.track），本模块负责把带 id 的检测维护成跨帧的 Track 对象：
累积历史中心点、对短暂消失的目标做老化处理，供轨迹预测使用。
"""
from __future__ import annotations

from typing import Dict, List

from src.core.types import Detection, Track


class ByteTracker:
    def __init__(self, config: str = "bytetrack.yaml", max_age: int = 30) -> None:
        self.config = config
        self.max_age = max_age          # 连续丢失多少帧后丢弃该轨迹
        self.tracks: Dict[int, Track] = {}
        self._missed: Dict[int, int] = {}

    def update(self, detections: List[Detection]) -> List[Track]:
        """用当前帧带 id 的检测更新轨迹，返回本帧活跃轨迹。"""
        seen = set()
        active: List[Track] = []
        for det in detections:
            tid = det.track_id
            if tid is None:
                continue
            seen.add(tid)
            self._missed[tid] = 0
            if tid in self.tracks:
                self.tracks[tid].update(det.bbox, det.conf)
            else:
                trk = Track(track_id=tid, bbox=det.bbox, cls=det.cls,
                            conf=det.conf, label=det.label)
                trk.history.append(trk.center)
                self.tracks[tid] = trk
            active.append(self.tracks[tid])

        # 本帧未出现的轨迹累计丢失帧数，超龄则删除
        for tid in list(self.tracks):
            if tid in seen:
                continue
            self._missed[tid] = self._missed.get(tid, 0) + 1
            if self._missed[tid] > self.max_age:
                del self.tracks[tid]
                self._missed.pop(tid, None)
        return active
