"""实时推理入口（阶段一）。

用预训练 YOLOv8n 对视频/摄像头跑检测，实时显示检测框与 FPS。

用法:
    python main.py                          # 用 configs/default.yaml
    python main.py --source path/to/v.mp4   # 指定视频
    python main.py --source 0               # 摄像头
    python main.py --classes 1 3            # 仅看 bicycle/motorcycle
    python main.py --save                   # 同时保存结果视频

按 q 或 ESC 退出。
"""
from __future__ import annotations

import argparse

from src.core.config import load_config
from src.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="电动车实时检测（阶段一）")
    p.add_argument("--config", default="configs/default.yaml", help="配置文件路径")
    p.add_argument("--source", default=None, help="视频文件 / 摄像头索引 / rtsp 地址")
    p.add_argument("--weights", default=None, help="覆盖配置中的权重")
    p.add_argument("--conf", type=float, default=None, help="覆盖置信度阈值")
    p.add_argument("--classes", type=int, nargs="*", default=None, help="只检测的类别 id")
    p.add_argument("--save", action="store_true", help="保存结果视频")
    p.add_argument("--no-show", action="store_true", help="不弹窗显示")
    p.add_argument("--mouse", action="store_true", help="鼠标跟随锁定目标车（Windows）")
    return p.parse_args()


def _coerce_source(value: str):
    # 纯数字按摄像头索引处理
    return int(value) if value.isdigit() else value


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.source is not None:
        cfg["source"]["path"] = _coerce_source(args.source)
    if args.weights is not None:
        cfg["model"]["weights"] = args.weights
    if args.conf is not None:
        cfg["model"]["conf"] = args.conf
    if args.classes is not None:
        cfg["model"]["classes"] = args.classes or None
    if args.save:
        cfg["visualizer"]["save"] = True
    if args.no_show:
        cfg["visualizer"]["show"] = False
    if args.mouse:
        cfg.setdefault("controller", {})["enabled"] = True

    Pipeline(cfg).run()


if __name__ == "__main__":
    main()
