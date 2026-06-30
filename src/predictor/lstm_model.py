"""LSTM 序列轨迹预测（阶段三进阶）。

输入历史 M 个坐标点，输出未来 K 个点；从物理外推升级为学习运动模式
（如路口转弯倾向）。损失用 ADE/FDE。

阶段一/二暂不调用；此处为模型与接口占位。
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from src.core.types import Point


class TrajectoryLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 64,
        num_layers: int = 2,
        predict_len: int = 15,
    ) -> None:
        super().__init__()
        self.predict_len = predict_len
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, predict_len * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, M, 2) -> (B, predict_len, 2)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        pred = self.head(last)
        return pred.view(-1, self.predict_len, 2)


class LstmPredictor:
    def __init__(self, weights: str | None = None, predict_len: int = 15) -> None:
        self.predict_len = predict_len
        self.model = TrajectoryLSTM(predict_len=predict_len)
        # TODO(阶段三): 加载训练好的权重 weights，切换 eval 模式

    def predict(self, history: List[Point]) -> List[Point]:
        """输入历史点序列，返回未来 predict_len 个预测点。"""
        raise NotImplementedError("LstmPredictor 将在阶段三实现")
