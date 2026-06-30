"""视频抽帧导出脚本，用于生成待标注图片。

从单个视频或一个目录下的所有视频按间隔抽帧，保存为 JPG。
支持按「每 N 帧」或「每 T 秒」采样、限制总数、时间区间裁剪、可选缩放。

用法:
    # 每 30 帧抽 1 张，输出到默认目录
    python scripts/extract_frames.py --source D:\picture\clip.mp4

    # 每 0.5 秒抽 1 张（按视频 FPS 换算）
    python scripts/extract_frames.py --source D:\picture\clip.mp4 --interval 0.5

    # 处理整个文件夹，每个视频最多抽 200 张，统一缩放到 1280x720
    python scripts/extract_frames.py --source D:\picture\videos --every 15 --max 200 --resize 1280x720

    # 只抽 10~60 秒区间
    python scripts/extract_frames.py --source clip.mp4 --start 10 --end 60

输出文件名: {视频名}_{帧号:06d}.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="视频抽帧导出（生成待标注图片）")
    p.add_argument("--source", required=True, help="视频文件或包含视频的目录")
    p.add_argument("--output", default="data/ebike/raw", help="输出图片目录")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--every", type=int, default=30, help="每 N 帧抽 1 张（默认 30）")
    g.add_argument("--interval", type=float, default=None, help="每 T 秒抽 1 张（覆盖 --every）")
    p.add_argument("--max", type=int, default=0, help="每个视频最多抽多少张，0=不限")
    p.add_argument("--start", type=float, default=0.0, help="起始秒")
    p.add_argument("--end", type=float, default=None, help="结束秒，默认到结尾")
    p.add_argument("--resize", default=None, help="缩放尺寸，如 1280x720")
    p.add_argument("--quality", type=int, default=95, help="JPG 质量 1-100")
    return p.parse_args()


def collect_videos(source: Path) -> List[Path]:
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if source.is_file():
        return [source]
    raise FileNotFoundError(f"找不到视频或目录: {source}")


def parse_resize(value: Optional[str]) -> Optional[Tuple[int, int]]:
    if not value:
        return None
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise ValueError(f"--resize 格式应为 WxH，如 1280x720，收到: {value}")


def extract_one(
    video: Path,
    out_dir: Path,
    every: int,
    max_frames: int,
    start_s: float,
    end_s: Optional[float],
    resize: Optional[Tuple[int, int]],
    quality: int,
) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  [跳过] 无法打开: {video.name}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start_frame = int(start_s * fps)
    end_frame = int(end_s * fps) if end_s is not None else None
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    idx = start_frame
    saved = 0
    enc = [cv2.IMWRITE_JPEG_QUALITY, max(1, min(100, quality))]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if end_frame is not None and idx > end_frame:
            break
        if (idx - start_frame) % every == 0:
            if resize is not None:
                frame = cv2.resize(frame, resize)
            name = f"{video.stem}_{idx:06d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, enc)
            saved += 1
            if max_frames and saved >= max_frames:
                break
        idx += 1

    cap.release()
    print(f"  {video.name}: 抽取 {saved} 张 (fps={fps:.1f}, every={every})")
    return saved


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    resize = parse_resize(args.resize)

    videos = collect_videos(source)
    if not videos:
        print(f"目录中没有找到视频: {source}")
        sys.exit(1)

    print(f"待处理 {len(videos)} 个视频，输出到 {out_dir.resolve()}")
    total = 0
    for v in videos:
        # interval 优先：按该视频自身 FPS 换算成帧间隔
        every = args.every
        if args.interval is not None:
            cap = cv2.VideoCapture(str(v))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            every = max(1, round(args.interval * fps))
        total += extract_one(
            v, out_dir, every, args.max, args.start, args.end, resize, args.quality
        )

    print(f"完成，共导出 {total} 张图片 -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
