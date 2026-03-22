# Project Notes

## Datasets

- https://universe.roboflow.com/misr-international-university-ibx4j/squash-ball-detection/dataset/10
- https://universe.roboflow.com/squash-otltn/ball-detection-vamqx/dataset/8
- https://universe.roboflow.com/grad-6qy6l/squash_ball-detection

## Dataset Layout (YOLOv8)

Download YOLOv8 export into:

- `data/images/train`, `data/images/val`, `data/images/test`
- `data/labels/train`, `data/labels/val`, `data/labels/test`

The dataset config is in `configs/dataset.yaml`.

## Cloud GPU Workflow (Colab/Runpod)

1) Install dependencies:

```sh
pip install -r requirements.txt
```

2) Upload your dataset folder (`data/`) and `configs/dataset.yaml`.

3) Train a baseline model:

```sh
python scripts/train_yolo.py --model yolov8n.pt --epochs 50 --imgsz 640
```

4) Download trained weights:

`runs/train/squash_ball/weights/best.pt`

## Inference/Tracking

```sh
python scripts/run_inference.py --weights runs/train/squash_ball/weights/best.pt \
  --source path/to/video.mp4 --track
```
