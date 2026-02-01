# Squash Ball Data Prep

This guide sets up a labeling workflow for squash ball tracking using YOLO-format
bounding boxes. It assumes PSA-style videos from a similar camera angle.

## Directory Layout

- `data/raw_videos/` raw PSA-style videos
- `data/frames/` extracted frames for labeling
- `data/labels/` YOLO label files (`.txt`) exported from the labeling tool
- `data/splits/` train/val/test split lists

Only `data/labels/` and `data/splits/` are meant to be committed. Videos and
frames are ignored via `.gitignore`.

## 1) Extract Frames

Put source videos in `data/raw_videos/`, then run:

```sh
python scripts/extract_frames.py \
  --input-dir data/raw_videos \
  --output-dir data/frames \
  --fps 12 \
  --scale 0.5
```

Frames are named `videoId_frame_000001.jpg` to keep them unique per video.

## 2) Label with CVAT or Label Studio

### CVAT
- Create a new project with class `ball`.
- Upload images from `data/frames/`.
- Export in YOLO format and place `.txt` files in `data/labels/`.

### Label Studio
- Create a new project with class `ball`.
- Import images from `data/frames/`.
- Use YOLO export, placing `.txt` files in `data/labels/`.

## 3) Create Splits

```sh
python scripts/split_dataset.py \
  --frames-dir data/frames \
  --labels-dir data/labels \
  --output-dir data/splits \
  --check-labels \
  --require-labels
```

The script groups frames by video ID so that all frames from a given video stay
in the same split.

## Label Format (YOLO)

Each image has a matching `.txt` with one line per box:

```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized to `[0, 1]`. Use class `0` for the squash ball.

## Training Config

`configs/dataset.yaml` points to the split files and defines the class list.
Use it directly in a PyTorch/YOLO training pipeline.
