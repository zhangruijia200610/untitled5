"""YOLOv8 检测封装。

对外只暴露 detect(frame) -> List[Detection]，屏蔽 Ultralytics 细节，
便于上层模块替换检测实现。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from ultralytics import YOLO

from src.core.types import Detection


class YoloDetector:
    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "",
        classes: Optional[Sequence[int]] = None,
        tracker: str = "bytetrack.yaml",
        track_conf: float = 0.1,
    ) -> None:
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device or None
        self.classes = list(classes) if classes else None
        self.tracker = tracker
        # 关联阶段用更低的置信度，保留 ByteTrack 二次匹配需要的低分框（稳 ID）；
        # 对外只返回 >= conf 的框用于显示/选目标。
        self.track_conf = min(track_conf, conf)
        self.names = self.model.names  # {id: label}

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections
        for xyxy, conf, cls in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy(),
        ):
            cls_id = int(cls)
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy),
                    conf=float(conf),
                    cls=cls_id,
                    label=self.names.get(cls_id, str(cls_id)),
                )
            )
        return detections

    def track(self, frame: np.ndarray) -> List[Detection]:
        """检测 + ByteTrack 关联，返回带 track_id 的 Detection 列表。

        依赖 Ultralytics 内置 ByteTrack，persist=True 跨帧保持轨迹状态，
        因此同一 detector 实例必须按视频帧顺序连续调用。
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            conf=self.track_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections
        ids = boxes.id.cpu().numpy() if boxes.id is not None else None
        for i, (xyxy, conf, cls) in enumerate(
            zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy(),
            )
        ):
            # 不在此硬过滤：低分框也带 track_id 返回，供"已锁定目标低分保持"；
            # 选新目标/显示时再由上层按 conf 阈值过滤。
            cls_id = int(cls)
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy),
                    conf=float(conf),
                    cls=cls_id,
                    label=self.names.get(cls_id, str(cls_id)),
                    track_id=int(ids[i]) if ids is not None else None,
                )
            )
        return detections
