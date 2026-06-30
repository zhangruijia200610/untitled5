"""数据集划分脚本：把已标注的图片+标签按比例分到 train/val/test。

默认 7:2:1，把图片与同名 .txt 标签成对放入：
    data/ebike/images/{train,val,test}/
    data/ebike/labels/{train,val,test}/

防数据泄漏：用 --group 时，按「视频名前缀」分组（去掉文件名末尾的 _数字），
保证同一段视频抽出的帧不跨集（配合 extract_frames.py 的命名 {视频名}_{帧号}）。

用法:
    # images 与 labels 在同一目录（如 Roboflow YOLO 导出）
    python scripts/split_dataset.py --images data/ebike/raw

    # images 与 labels 分开
    python scripts/split_dataset.py --images path/imgs --labels path/lbls

    # 自定义比例 + 分组防泄漏 + 移动而非复制
    python scripts/split_dataset.py --images data/ebike/raw --ratios 0.8 0.1 0.1 --group --move
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
_GROUP_RE = re.compile(r"_\d+$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="数据集 train/val/test 划分")
    p.add_argument("--images", required=True, help="图片目录")
    p.add_argument("--labels", default=None, help="标签目录（默认同 images）")
    p.add_argument("--output", default="data/ebike", help="数据集根目录")
    p.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1],
                   metavar=("TRAIN", "VAL", "TEST"), help="划分比例，默认 0.7 0.2 0.1")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--group", action="store_true",
                   help="按视频前缀分组，防止同段视频跨集泄漏")
    p.add_argument("--move", action="store_true", help="移动文件（默认复制）")
    return p.parse_args()


def collect_pairs(images_dir: Path, labels_dir: Path) -> Tuple[List[Tuple[Path, Path]], List[Path]]:
    """返回 [(图片, 标签)] 与缺标签的图片列表。"""
    pairs: List[Tuple[Path, Path]] = []
    missing: List[Path] = []
    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            missing.append(img)
    return pairs, missing


def assign_grouped(pairs, ratios, seed) -> Dict[str, list]:
    """整组分配：同前缀的帧进同一集，贪心逼近目标比例。"""
    groups: Dict[str, list] = defaultdict(list)
    for img, lbl in pairs:
        key = _GROUP_RE.sub("", img.stem)
        groups[key].append((img, lbl))

    total = len(pairs)
    targets = [r * total for r in ratios]
    counts = [0, 0, 0]
    result: Dict[str, list] = {s: [] for s in SPLITS}

    rng = random.Random(seed)
    keys = list(groups)
    rng.shuffle(keys)
    # 大组优先分配，减小比例偏差
    keys.sort(key=lambda k: len(groups[k]), reverse=True)
    for k in keys:
        deficits = [targets[i] - counts[i] for i in range(3)]
        i = max(range(3), key=lambda j: deficits[j])
        result[SPLITS[i]].extend(groups[k])
        counts[i] += len(groups[k])
    return result


def assign_flat(pairs, ratios, seed) -> Dict[str, list]:
    rng = random.Random(seed)
    items = list(pairs)
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }


def main() -> None:
    args = parse_args()
    if abs(sum(args.ratios) - 1.0) > 1e-6:
        raise SystemExit(f"比例之和必须为 1，收到 {args.ratios}")

    images_dir = Path(args.images)
    labels_dir = Path(args.labels) if args.labels else images_dir
    out_root = Path(args.output)

    pairs, missing = collect_pairs(images_dir, labels_dir)
    if not pairs:
        raise SystemExit(f"在 {images_dir} 未找到带标签的图片")
    if missing:
        print(f"警告: {len(missing)} 张图片无对应标签，已跳过")

    splits = (assign_grouped if args.group else assign_flat)(pairs, args.ratios, args.seed)

    op = shutil.move if args.move else shutil.copy2
    for split in SPLITS:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, lbl in splits[split]:
            op(str(img), str(out_root / "images" / split / img.name))
            op(str(lbl), str(out_root / "labels" / split / lbl.name))

    print(f"划分完成（{'分组' if args.group else '随机'}，{'移动' if args.move else '复制'}）-> {out_root.resolve()}")
    for split in SPLITS:
        print(f"  {split}: {len(splits[split])} 张")


if __name__ == "__main__":
    main()
