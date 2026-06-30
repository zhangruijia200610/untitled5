"""YOLOv8 迁移学习训练入口。

默认从 configs/default.yaml 的 `train` 段读取参数，命令行可逐项覆盖。

用法:
    # 全部用配置文件默认值
    python scripts/train.py

    # 覆盖部分参数
    python scripts/train.py --epochs 300 --batch 32 --imgsz 416
    python scripts/train.py --weights yolov8s.pt --device 0
    python scripts/train.py --resume        # 断点续训

数据集 yaml（默认 configs/ebike.yaml）需定义 train/val 路径与类别。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许从项目根目录导入 src
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from src.core.config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 电动车检测迁移学习")
    p.add_argument("--config", default="configs/default.yaml", help="主配置文件")
    # 以下默认 None：未传则回退到配置文件中的 train 段
    p.add_argument("--weights", default=None, help="预训练权重")
    p.add_argument("--data", default=None, help="数据集 yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="批大小，-1 自动")
    p.add_argument("--patience", type=int, default=None, help="早停轮数")
    p.add_argument("--device", default=None, help='"" 自动 / "cpu" / "0"')
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--lrf", type=float, default=None)
    p.add_argument("--project", default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--resume", action="store_true", help="断点续训")
    return p.parse_args()


def resolve(args: argparse.Namespace, tcfg: dict) -> dict:
    """命令行优先，缺省回退到配置文件 train 段。"""
    def pick(key, default=None):
        val = getattr(args, key)
        return val if val is not None else tcfg.get(key, default)

    return {
        "weights": pick("weights", "yolov8n.pt"),
        "data": pick("data", "configs/ebike.yaml"),
        "epochs": pick("epochs", 200),
        "imgsz": pick("imgsz", 640),
        "batch": pick("batch", 16),
        "patience": pick("patience", 50),
        "device": pick("device", ""),
        "workers": pick("workers", 8),
        "lr0": pick("lr0", 0.01),
        "lrf": pick("lrf", 0.01),
        "project": pick("project", "runs/detect"),
        "name": pick("name", "ebike_yolov8n"),
        "resume": args.resume or bool(tcfg.get("resume", False)),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    params = resolve(args, cfg.get("train", {}))

    print("训练参数:")
    for k, v in params.items():
        print(f"  {k}: {v}")

    model = YOLO(params["weights"])
    model.train(
        data=params["data"],
        epochs=params["epochs"],
        imgsz=params["imgsz"],
        batch=params["batch"],
        patience=params["patience"],
        device=params["device"] or None,
        workers=params["workers"],
        lr0=params["lr0"],
        lrf=params["lrf"],
        project=params["project"],
        name=params["name"],
        resume=params["resume"],
    )
    metrics = model.val()
    print("验证指标:")
    print("  mAP@0.5     :", metrics.box.map50)
    print("  mAP@0.5:0.95:", metrics.box.map)


if __name__ == "__main__":
    main()
