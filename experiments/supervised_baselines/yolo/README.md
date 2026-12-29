# YOLO

YOLOv8 (`components.detection.yolo`) with optional distillation from ViT teachers (MAE, DINO, I-JEPA).
Part of [`supervised_baselines`](../README.md); `yolo` runs as a file (`--path-config`, flags, `--output-dir`), the tools as modules from the repository root.

| Entry point | Purpose |
| --- | --- |
| `yolo` | train (`--loss-type v2` reports COCO-style AP / AP50) |
| `yolo_inference` | draw detections from a checkpoint |
| `report_yolo`, `compare_yolo_epchos` | experiment reports and epoch comparison |

```bash
python experiments/supervised_baselines/yolo/yolo.py --help
```

YOLO training validation still computes its COCO-style AP/AP50 for `v2` loss
(not official COCO crowd/area evaluation); legacy loss does not report AP.
Image inference remains available with the checkpoint's matching decoder:

```bash
python -m experiments.supervised_baselines.yolo.yolo_inference --checkpoint runs/yolo/epoch_100.pth \

Tests: `python -m pytest experiments/supervised_baselines/yolo`. Experiment reports live in `notes/`.
