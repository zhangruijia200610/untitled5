"""模型评估入口。

检测评估直接复用 Ultralytics 的 val()，输出 P/R/mAP@0.5 / mAP@0.5:0.95。
追踪/预测指标在对应阶段补充。

用法:
    python scripts/eval.py --weights runs/detect/train/weights/best.pt --data configs/ebike.yaml
"""
from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="检测模型评估")
    parser.add_argument("--weights", required=True, help="待评估权重")
    parser.add_argument("--data", required=True, help="数据集 yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device or None)
    print("mAP@0.5     :", metrics.box.map50)
    print("mAP@0.5:0.95:", metrics.box.map)


if __name__ == "__main__":
    main()
