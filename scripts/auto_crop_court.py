#!/usr/bin/env python3
import argparse
import math
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-crop left/right borders based on court edges."
    )
    parser.add_argument(
        "--input-dir",
        default="data/frames",
        help="Directory with frames to crop.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/frames_cropped",
        help="Directory to write cropped frames.",
    )
    parser.add_argument(
        "--samples-per-group",
        type=int,
        default=10,
        help="Number of frames sampled per group to estimate crop.",
    )
    parser.add_argument(
        "--group-by-video",
        action="store_true",
        help="Estimate crop per video using filename prefix before _frame_.",
    )
    parser.add_argument(
        "--left-margin",
        type=int,
        default=0,
        help="Extra pixels to keep on left after detected border.",
    )
    parser.add_argument(
        "--right-margin",
        type=int,
        default=0,
        help="Extra pixels to keep on right after detected border.",
    )
    parser.add_argument(
        "--min-width",
        type=int,
        default=200,
        help="Minimum cropped width to keep.",
    )
    parser.add_argument(
        "--write-visuals",
        action="store_true",
        help="Write debug images with detected borders.",
    )
    return parser.parse_args()


def iter_images(input_dir: Path) -> list[Path]:
    images = []
    for path in input_dir.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTS:
            images.append(path)
    return sorted(images)


def video_id_from_name(name: str) -> str:
    if "_frame_" in name:
        return name.split("_frame_")[0]
    return Path(name).stem


def sample_indices(total: int, n: int) -> list[int]:
    if total <= n:
        return list(range(total))
    step = total / float(n)
    return [int(math.floor(i * step)) for i in range(n)]


def column_edge_strength(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    strength = np.sum(np.abs(sobel_x), axis=0)
    return strength


def detect_borders(gray: np.ndarray) -> tuple[int, int]:
    strength = column_edge_strength(gray)
    w = strength.shape[0]
    left_half = strength[: w // 2]
    right_half = strength[w // 2 :]

    left_idx = int(np.argmax(left_half))
    right_idx = int(np.argmax(right_half)) + w // 2
    return left_idx, right_idx


def median_border(borders: list[tuple[int, int]]) -> tuple[int, int]:
    lefts = [b[0] for b in borders]
    rights = [b[1] for b in borders]
    left = int(np.median(lefts))
    right = int(np.median(rights))
    return left, right


def ensure_crop_bounds(left: int, right: int, width: int, min_width: int) -> tuple[int, int]:
    left = max(0, min(left, width - 1))
    right = max(left + 1, min(right, width))
    if right - left < min_width:
        pad = min_width - (right - left)
        left = max(0, left - pad // 2)
        right = min(width, left + min_width)
    return left, right


def write_debug_image(image: np.ndarray, left: int, right: int, out_path: Path) -> None:
    debug = image.copy()
    cv2.line(debug, (left, 0), (left, debug.shape[0] - 1), (0, 255, 0), 2)
    cv2.line(debug, (right, 0), (right, debug.shape[0] - 1), (0, 255, 0), 2)
    cv2.imwrite(str(out_path), debug)


def process_group(
    images: list[Path],
    input_dir: Path,
    output_dir: Path,
    samples: int,
    left_margin: int,
    right_margin: int,
    min_width: int,
    write_visuals: bool,
) -> None:
    sample_idxs = sample_indices(len(images), samples)
    borders = []
    for idx in sample_idxs:
        image = cv2.imread(str(images[idx]))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        borders.append(detect_borders(gray))

    if not borders:
        raise RuntimeError("No valid frames to estimate borders.")

    left, right = median_border(borders)
    left += left_margin
    right -= right_margin

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        crop_left, crop_right = ensure_crop_bounds(left, right, w, min_width)
        cropped = image[:, crop_left:crop_right]

        rel_path = image_path.relative_to(input_dir)
        out_path = output_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cropped)

        if write_visuals:
            debug_path = out_path.with_name(out_path.stem + "_debug" + out_path.suffix)
            write_debug_image(image, crop_left, crop_right, debug_path)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = iter_images(input_dir)
    if not images:
        raise SystemExit(f"No images found in: {input_dir}")

    if args.group_by_video:
        groups: dict[str, list[Path]] = defaultdict(list)
        for path in images:
            groups[video_id_from_name(path.name)].append(path)
        for _, group_images in groups.items():
            process_group(
                sorted(group_images),
                input_dir,
                output_dir,
                args.samples_per_group,
                args.left_margin,
                args.right_margin,
                args.min_width,
                args.write_visuals,
            )
    else:
        process_group(
            images,
            input_dir,
            output_dir,
            args.samples_per_group,
            args.left_margin,
            args.right_margin,
            args.min_width,
            args.write_visuals,
        )


if __name__ == "__main__":
    main()
