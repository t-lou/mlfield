# YOLO experiment comparison

Experiments found in `/Users/tlou/Downloads/collected_logs_5`: 15.

## Experiment setup

| Experiment | Teacher | Teacher checkpoint | Teacher variant | Teacher input size | Teacher normalization | YOLO variant | Epochs | Start epoch | Batch size | Learning rate | Loss | Distill weight | Distill loss | Distill schedule | Distill final fraction | Teacher batch fraction | Foreground floor | Augmentation | Seed | AMP | AMP dtype | EMA decay | Gradient clip | Max steps / epoch | AP interval | Validation with teacher | Data root |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo_dinov1_full_aug | dino-v1 | — | auto | — | — | s | 40 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 1 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | — | 1 | yes | data/coco2017 |
| yolo_dinov1_full_noaug | dino-v1 | — | auto | — | — | s | 40 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 1 | 1 | no | 42 | yes | bfloat16 | 0.9999 | 10 | — | 1 | yes | data/coco2017 |
| yolo_dinov2_full_aug | dino-v2 | — | auto | — | — | s | 40 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | — | 1 | yes | data/coco2017 |
| yolo_dinov2_full_noaug | dino-v2 | — | — | — | — | s | 40 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | — | — | yes | — |
| yolo_dinov2_s1_aug | dino-v2 | — | — | — | — | s | 80 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | yes | — | yes | — | 0.9999 | — | 500 | — | yes | — |
| yolo_dinov2_s1_noaug | dino-v2 | — | — | — | — | s | 80 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | 500 | — | yes | — |
| yolo_dinov2_s2_aug | dino-v2 | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_dinov2_s2_noaug | dino-v2 | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | no | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_dinov2_s3_aug | dino-v2 | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_dinov2_s3_noaug | dino-v2 | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | no | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_raw_full_aug | none | — | — | — | — | s | 40 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | yes | — | yes | — | 0.9999 | — | — | — | yes | — |
| yolo_raw_full_noaug | none | — | — | — | — | s | 40 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | — | — | yes | — |
| yolo_raw_s1_aug | none | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 1 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | 500 | 1 | yes | data/coco2017 |
| yolo_raw_s2_aug | none | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 1 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_raw_s3_aug | none | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 1 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |

## Data volume

| Experiment | Training samples | Validation samples | Samples per epoch | Samples processed | Epochs recorded |
| --- | ---: | ---: | ---: | ---: | ---: |
| yolo_dinov1_full_aug | 118,287 | 5,000 | 118,272 | 4,730,880 | 40 |
| yolo_dinov1_full_noaug | 118,287 | 5,000 | 118,272 | 4,730,880 | 40 |
| yolo_dinov2_full_aug | 118,287 | 5,000 | 118,272 | 4,730,880 | 40 |
| yolo_dinov2_full_noaug | 118,287 | — | 118,272 | 4,730,880 | 40 |
| yolo_dinov2_s1_aug | 118,287 | — | 24,000 | 1,920,000 | 80 |
| yolo_dinov2_s1_noaug | 118,287 | — | 24,000 | 1,920,000 | 80 |
| yolo_dinov2_s2_aug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |
| yolo_dinov2_s2_noaug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |
| yolo_dinov2_s3_aug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |
| yolo_dinov2_s3_noaug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |
| yolo_raw_full_aug | 118,287 | — | 118,272 | 4,730,880 | 40 |
| yolo_raw_full_noaug | 118,287 | — | 118,272 | 4,730,880 | 40 |
| yolo_raw_s1_aug | 118,287 | 5,000 | 24,000 | 1,920,000 | 80 |
| yolo_raw_s2_aug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |
| yolo_raw_s3_aug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |

## Loss by epoch

### wo_dino

![wo_dino: Training and evaluation loss](comparison_report_wo_dino_1_loss.png)

### dinov2_per_subsets

![dinov2_per_subsets: Training and evaluation loss](comparison_report_dinov2_per_subsets_2_loss.png)

### raw_vs_dino_per_subsets

![raw_vs_dino_per_subsets: Training and evaluation loss](comparison_report_raw_vs_dino_per_subsets_3_loss.png)


## mAP by epoch

### wo_dino

![wo_dino: Validation mAP](comparison_report_wo_dino_1_map.png)

### dinov2_per_subsets

![dinov2_per_subsets: Validation mAP](comparison_report_dinov2_per_subsets_2_map.png)

### raw_vs_dino_per_subsets

![raw_vs_dino_per_subsets: Validation mAP](comparison_report_raw_vs_dino_per_subsets_3_map.png)


## AP50 by epoch

### wo_dino

![wo_dino: Validation AP50](comparison_report_wo_dino_1_ap50.png)

### dinov2_per_subsets

![dinov2_per_subsets: Validation AP50](comparison_report_dinov2_per_subsets_2_ap50.png)

### raw_vs_dino_per_subsets

![raw_vs_dino_per_subsets: Validation AP50](comparison_report_raw_vs_dino_per_subsets_3_ap50.png)

Metrics come from each experiment's JSON training report when available, with text logs filling gaps.
