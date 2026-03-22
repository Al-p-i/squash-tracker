# Squash Tracker

A computer vision project for detecting and tracking squash balls in professional match footage using YOLOv8.

## Project Overview

- Detect squash balls in video frames using YOLOv8 object detection
- Track ball movement across frames using ByteTrack
- Support both local model training and cloud inference via Roboflow
- Process raw squash match videos into labeled datasets

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Requirements:** `ultralytics`, `opencv-python`

## Common Commands

### Data Pipeline

```bash
# Extract frames from raw videos
python scripts/extract_frames.py \
  --input-dir data/raw_videos \
  --output-dir data/frames \
  --fps 12 --scale 0.5

# After labeling in CVAT/Label Studio, create train/val/test splits
python scripts/split_dataset.py \
  --frames-dir data/frames \
  --labels-dir data/labels \
  --output-dir data/splits \
  --check-labels --require-labels

# (Optional) Auto-crop court borders
python scripts/auto_crop_court.py \
  --input-dir data/frames \
  --output-dir data/frames_cropped \
  --group-by-video
```

### Training

```bash
python scripts/train_yolo.py \
  --data configs/dataset.yaml \
  --model yolov8n.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 16
# Output: runs/train/squash_ball/weights/best.pt
```

### Inference & Tracking

```bash
# Detection on video
python scripts/run_inference.py \
  --weights runs/train/squash_ball/weights/best.pt \
  --source path/to/video.mp4

# With ByteTrack tracking
python scripts/run_inference.py \
  --weights runs/train/squash_ball/weights/best.pt \
  --source path/to/video.mp4 \
  --track
```

### Cloud Inference (Roboflow)

```bash
export ROBOFLOW_API_KEY="your_api_key"
python scripts/highlight_ball_video.py \
  --video path/to/game.mp4 \
  --out path/to/highlighted.mp4 \
  --conf 0.5 \
  --style circle   # or 'box'
```

## Project Structure

```
configs/dataset.yaml     # YOLOv8 dataset config (single class: ball)
scripts/
  train_yolo.py          # Train YOLOv8 model locally
  run_inference.py       # Run detection or tracking on video/images
  extract_frames.py      # Extract frames from raw match videos
  split_dataset.py       # Create train/val/test splits (video-grouped)
  auto_crop_court.py     # Auto-detect and crop court borders
  highlight_ball_video.py # Highlight balls in video via Roboflow API
data/
  datasets/              # Labeled YOLOv8 datasets
  raw_videos/            # Source videos (gitignored)
  frames/                # Extracted frames (gitignored)
docs/
  project.md             # Dataset sources and workflow notes
  data_prep.md           # Data preparation guide
```

## Dataset Format

YOLOv8 label format (one `.txt` per image):
```
<class_id> <x_center> <y_center> <width> <height>   # all normalized 0–1
```
Single class: `0 = ball`

Dataset config: `configs/dataset.yaml`

## Architecture Notes

- **Local training**: YOLOv8 (ultralytics) with pretrained backbone (`yolov8n.pt`)
- **Cloud inference**: Roboflow-hosted model `squash-ball-detection-1lbti/1`
- **Tracking**: ByteTrack (built into ultralytics, enabled via `--track` flag)
- **Dataset splitting**: Videos are kept together in one split to avoid data leakage
- **Python version**: 3.12
