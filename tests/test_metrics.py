"""轨迹预测指标的单元测试。"""
import math

from src.evaluator.metrics import ade, fde


def test_ade_zero_when_identical():
    pts = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]
    assert ade(pts, pts) == 0.0
    assert fde(pts, pts) == 0.0


def test_ade_known_value():
    pred = [(0.0, 0.0), (0.0, 0.0)]
    gt = [(3.0, 4.0), (6.0, 8.0)]
    # 距离分别为 5 和 10，均值 7.5
    assert math.isclose(ade(pred, gt), 7.5)
    assert math.isclose(fde(pred, gt), 10.0)
