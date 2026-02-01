#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import cv2


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract frames from videos at a target FPS."
    )
    parser.add_argument(
        "--input-dir",
        default="data/raw_videos",
        help="Directory containing source videos.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/frames",
        help="Directory to write extracted frames.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=12.0,
        help="Target frames per second to sample.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Resize scale factor (e.g., 0.5 halves width/height).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for saved frames (1-100).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional max frames to save per video (0 for no limit).",
    )
    return parser.parse_args()


def iter_videos(input_dir: Path) -> list[Path]:
    videos: list[Path] = []
    for root, _, files in os.walk(input_dir):
        for name in files:
            ext = Path(name).suffix.lower()
            if ext in VIDEO_EXTS:
                videos.append(Path(root) / name)
    return sorted(videos)


def safe_video_id(path: Path) -> str:
    return path.stem.replace(" ", "_")


def extract_frames(
    video_path: Path,
    output_dir: Path,
    target_fps: float,
    scale: float,
    jpeg_quality: int,
    max_frames: int,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0:
        source_fps = 30.0

    sample_every = max(int(round(source_fps / target_fps)), 1)
    video_id = safe_video_id(video_path)

    frame_idx = 0
    saved_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            if scale != 1.0:
                new_w = int(frame.shape[1] * scale)
                new_h = int(frame.shape[0] * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            filename = f"{video_id}_frame_{saved_idx:06d}.jpg"
            out_path = output_dir / filename
            cv2.imwrite(
                str(out_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)],
            )
            saved_idx += 1
            if max_frames and saved_idx >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return saved_idx


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = iter_videos(input_dir)
    if not videos:
        raise SystemExit(f"No videos found in: {input_dir}")

    total_saved = 0
    for video in videos:
        saved = extract_frames(
            video,
            output_dir,
            args.fps,
            args.scale,
            args.jpeg_quality,
            args.max_frames,
        )
        total_saved += saved
        print(f"{video.name}: {saved} frames")

    print(f"Total frames saved: {total_saved}")


if __name__ == "__main__":
    main()
