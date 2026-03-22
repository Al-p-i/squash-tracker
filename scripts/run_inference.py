#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO inference or tracking.")
    parser.add_argument(
        "--weights",
        default="runs/train/squash_ball/weights/best.pt",
        help="Path to trained weights.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Image, video, or directory to run inference on.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/infer",
        help="Directory to save outputs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable tracking (ByteTrack).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")

    model = YOLO(str(weights))
    if args.track:
        model.track(
            source=args.source,
            imgsz=args.imgsz,
            conf=args.conf,
            project=args.output_dir,
            name="track",
            persist=True,
        )
    else:
        model.predict(
            source=args.source,
            imgsz=args.imgsz,
            conf=args.conf,
            project=args.output_dir,
            name="predict",
            save=True,
        )


if __name__ == "__main__":
    main()
