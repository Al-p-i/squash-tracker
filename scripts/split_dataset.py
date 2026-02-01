#!/usr/bin/env python3
import argparse
import random
from collections import defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split dataset by video ID with optional label checks."
    )
    parser.add_argument(
        "--frames-dir",
        default="data/frames",
        help="Directory containing extracted frames.",
    )
    parser.add_argument(
        "--labels-dir",
        default="data/labels",
        help="Directory containing YOLO label files.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/splits",
        help="Directory to write split lists.",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.8, 0.1, 0.1),
        metavar=("TRAIN", "VAL", "TEST"),
        help="Split ratios that sum to 1.0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for deterministic splits.",
    )
    parser.add_argument(
        "--check-labels",
        action="store_true",
        help="Report missing labels for frames.",
    )
    parser.add_argument(
        "--require-labels",
        action="store_true",
        help="Fail if any label is missing.",
    )
    parser.add_argument(
        "--exclude-missing",
        action="store_true",
        help="Exclude frames with missing labels from splits.",
    )
    parser.add_argument(
        "--path-root",
        default=".",
        help="Root path to make image paths relative to.",
    )
    return parser.parse_args()


def video_id_from_name(name: str) -> str:
    if "_frame_" in name:
        return name.split("_frame_")[0]
    return Path(name).stem


def collect_frames(frames_dir: Path) -> list[Path]:
    frames = []
    for path in frames_dir.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS:
            frames.append(path)
    return sorted(frames)


def label_path_for(image_path: Path, labels_dir: Path) -> Path:
    return labels_dir / f"{image_path.stem}.txt"


def split_videos(
    video_ids: list[str], ratios: tuple[float, float, float], seed: int
) -> tuple[set[str], set[str], set[str]]:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    rng = random.Random(seed)
    ids = video_ids[:]
    rng.shuffle(ids)

    total = len(ids)
    train_end = int(total * ratios[0])
    val_end = train_end + int(total * ratios[1])

    train_ids = set(ids[:train_end])
    val_ids = set(ids[train_end:val_end])
    test_ids = set(ids[val_end:])

    return train_ids, val_ids, test_ids


def main() -> None:
    args = parse_args()
    frames_dir = Path(args.frames_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir)
    path_root = Path(args.path_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = collect_frames(frames_dir)
    if not frames:
        raise SystemExit(f"No frames found in: {frames_dir}")

    frames_by_video: dict[str, list[Path]] = defaultdict(list)
    for frame in frames:
        frames_by_video[video_id_from_name(frame.name)].append(frame)

    train_ids, val_ids, test_ids = split_videos(
        sorted(frames_by_video.keys()), tuple(args.ratios), args.seed
    )

    missing_labels: list[Path] = []
    split_lists = {"train": [], "val": [], "test": []}
    for video_id, video_frames in frames_by_video.items():
        if video_id in train_ids:
            split_name = "train"
        elif video_id in val_ids:
            split_name = "val"
        else:
            split_name = "test"

        for frame in sorted(video_frames):
            if args.check_labels or args.require_labels or args.exclude_missing:
                label_path = label_path_for(frame, labels_dir)
                if not label_path.exists():
                    missing_labels.append(frame)
                    if args.exclude_missing:
                        continue
            rel_path = frame.relative_to(path_root).as_posix()
            split_lists[split_name].append(rel_path)

    if args.check_labels and missing_labels:
        print(f"Missing labels: {len(missing_labels)}")
        for path in missing_labels[:20]:
            print(f"  {path}")
        if len(missing_labels) > 20:
            print("  ...")

    if args.require_labels and missing_labels:
        raise SystemExit("Missing labels found. Aborting.")

    for split_name, items in split_lists.items():
        list_path = output_dir / f"{split_name}.txt"
        list_path.write_text("\n".join(items) + "\n")
        print(f"{split_name}: {len(items)} frames -> {list_path}")


if __name__ == "__main__":
    main()
