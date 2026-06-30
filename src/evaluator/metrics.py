"""离线指标评估（阶段四/各阶段配套）。

- 检测: mAP（直接用 YOLO model.val()）
- 追踪: MOTA / MOTP / IDF1
- 预测: ADE / FDE

阶段一提供轨迹预测的 ADE/FDE 实现，其余为占位。
"""
from __future__ import annotations

import math
from typing import List, Sequence

from src.core.types import Point


def ade(pred: Sequence[Point], gt: Sequence[Point]) -> float:
    """平均位移误差：各对应点欧氏距离的均值。"""
    n = min(len(pred), len(gt))
    if n == 0:
        return float("nan")
    total = sum(math.dist(pred[i], gt[i]) for i in range(n))
    return total / n


def fde(pred: Sequence[Point], gt: Sequence[Point]) -> float:
    """最终位移误差：终点的欧氏距离。"""
    n = min(len(pred), len(gt))
    if n == 0:
        return float("nan")
    return math.dist(pred[n - 1], gt[n - 1])
