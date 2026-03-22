#!/usr/bin/env python3
"""
Process a squash game video offline: run ball detection (Roboflow) and output
a new video with the ball highlighted.

Requires: internet (Roboflow Hosted API), inference-sdk, opencv-python.
Usage:
  python scripts/highlight_ball_video.py --video path/to/game.mp4 --out path/to/highlighted.mp4
  python scripts/highlight_ball_video.py --video path/to/game.mp4   # writes to same dir with _highlighted suffix
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
from inference_sdk import InferenceHTTPClient
from inference_sdk.http.errors import HTTPCallErrorError


# Format: project_id/model_version_id (no workspace prefix)
ROBOFLOW_MODEL_ID = "squash-ball-detection-1lbti/1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run squash ball detection on a video and save it with the ball highlighted."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video file.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path to output video. Default: same as input with _highlighted before extension.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (or set ROBOFLOW_API_KEY).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Minimum confidence to draw a detection (0–1).",
    )
    parser.add_argument(
        "--style",
        choices=["circle", "box"],
        default="circle",
        help="Highlight style: circle around ball or bounding box.",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=1,
        help="Process every N-th frame (1 = all). Use 2 or 3 to speed up.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Max retries per frame on 502/503/429 (with backoff).",
    )
    return parser.parse_args()


def get_video_info(video_path: str) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, w, h


def infer_with_retry(client, frame, model_id: str, max_retries: int):
    """Call client.infer with retries on transient server errors (502, 503, 429)."""
    last_error = None
    for attempt in range(max_retries):
        try:
            return client.infer(inference_input=frame, model_id=model_id)
        except HTTPCallErrorError as e:
            last_error = e
            status = getattr(e, "status_code", None)
            if status not in (502, 503, 504, 429):
                raise
            wait = 2 ** attempt  # 1, 2, 4, 8, 16 seconds
            if attempt < max_retries - 1:
                print(f"  API {status}, retry in {wait}s (attempt {attempt + 1}/{max_retries}) ...")
                time.sleep(wait)
    raise last_error


def draw_detections(
    frame,
    prediction: dict,
    conf_threshold: float,
    style: str,
) -> None:
    preds = prediction.get("predictions") or []
    for p in preds:
        if p.get("confidence", 0) < conf_threshold:
            continue
        x = p.get("x")
        y = p.get("y")
        w = p.get("width", 0)
        h = p.get("height", 0)
        if x is None or y is None:
            continue
        x, y, w, h = int(x), int(y), int(w), int(h)
        if style == "circle":
            r = max(int(max(w, h) / 2 * 1.2), 8)
            cv2.circle(frame, (x, y), r, (0, 255, 0), 2)
        else:
            x1 = x - w // 2
            y1 = y - h // 2
            cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (0, 255, 0), 2)


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        raise SystemExit(f"Video not found: {video_path}")

    if not args.api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY or pass --api-key.")

    out_path = args.out
    if out_path is None:
        out_path = str(video_path.with_stem(video_path.stem + "_highlighted"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps, width, height = get_video_info(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"Cannot create output video: {out_path}")

    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=args.api_key,
    )

    cap = cv2.VideoCapture(str(video_path))
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % args.skip == 0:
                pred = infer_with_retry(
                    client, frame, ROBOFLOW_MODEL_ID, args.retries
                )
                if isinstance(pred, list):
                    pred = pred[0] if pred else {}
                draw_detections(frame, pred, args.conf, args.style)
            writer.write(frame)
            frame_index += 1
            if frame_index % 100 == 0:
                print(f"Processed {frame_index} frames ...")
    except Exception as e:
        print(f"Error at frame {frame_index}: {e}")
        raise
    finally:
        cap.release()
        writer.release()

    print(f"Done. Wrote {out_path} ({frame_index} frames).")


if __name__ == "__main__":
    main()
