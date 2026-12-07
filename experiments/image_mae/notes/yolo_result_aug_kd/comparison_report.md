# YOLO experiment comparison

Experiments found in `/Users/tlou/Downloads/collected_logs_1`: 9.

## Experiment setup

| Experiment | Teacher | Teacher checkpoint | Teacher variant | Teacher input size | Teacher normalization | YOLO variant | Epochs | Start epoch | Batch size | Learning rate | Loss | Distill weight | Distill loss | Distill schedule | Distill final fraction | Teacher batch fraction | Foreground floor | Augmentation | Seed | AMP | AMP dtype | EMA decay | Gradient clip | Max steps / epoch | AP interval | Validation with teacher | Data root |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo_dinov1_full_noaug | dino-v1 | — | — | — | — | s | 40 | — | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | — | — | — | — |
| yolo_dinov2_full_aug | dino-v2 | — | auto | — | — | s | 40 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | — | 1 | yes | data/coco2017 |
| yolo_dinov2_full_noaug | dino-v2 | — | — | — | — | s | 40 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | — | — | yes | — |
| yolo_dinov2_s1_aug | dino-v2 | — | — | — | — | s | 80 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | yes | — | yes | — | 0.9999 | — | 500 | — | yes | — |
| yolo_dinov2_s1_noaug | dino-v2 | — | — | — | — | s | 80 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | 500 | — | yes | — |
| yolo_dinov2_s2_aug | dino-v2 | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | yes | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_dinov2_s2_noaug | dino-v2 | — | auto | — | — | s | 80 | 0 | 48 | 0.01 | v2 | 0.1 | cosine_mse | cosine | 0 | 0.288005 | 1 | no | 42 | yes | bfloat16 | 0.9999 | 10 | 1000 | 1 | yes | data/coco2017 |
| yolo_raw_full_aug | none | — | — | — | — | s | 40 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | yes | — | yes | — | 0.9999 | — | — | — | yes | — |
| yolo_raw_full_noaug | none | — | — | — | — | s | 40 | 0 | 48 | 0.01 | v2 | — | — | — | — | — | — | no | — | yes | — | 0.9999 | — | — | — | yes | — |

## Data volume

| Experiment | Training samples | Validation samples | Samples per epoch | Samples processed | Epochs recorded |
| --- | ---: | ---: | ---: | ---: | ---: |
| yolo_dinov1_full_noaug | — | — | — | 0 | 0 |
| yolo_dinov2_full_aug | 118,287 | 5,000 | 118,272 | 4,730,880 | 40 |
| yolo_dinov2_full_noaug | 118,287 | — | 118,272 | 4,730,880 | 40 |
| yolo_dinov2_s1_aug | 118,287 | — | 24,000 | 1,920,000 | 80 |
| yolo_dinov2_s1_noaug | 118,287 | — | 24,000 | 1,920,000 | 80 |
| yolo_dinov2_s2_aug | 118,287 | 5,000 | 48,000 | 3,840,000 | 80 |
| yolo_dinov2_s2_noaug | 118,287 | 5,000 | 48,000 | 432,000 | 9 |
| yolo_raw_full_aug | 118,287 | — | 118,272 | 4,730,880 | 40 |
| yolo_raw_full_noaug | 118,287 | — | 118,272 | 4,730,880 | 40 |

## Loss by epoch

Experiments 1–8: yolo_dinov1_full_noaug, yolo_dinov2_full_aug, yolo_dinov2_full_noaug, yolo_dinov2_s1_aug, yolo_dinov2_s1_noaug, yolo_dinov2_s2_aug, yolo_dinov2_s2_noaug, yolo_raw_full_aug

![Training and evaluation loss](comparison_report_loss_part_01-08.png)

Experiments 9–9: yolo_raw_full_noaug

![Training and evaluation loss](comparison_report_loss_part_09-09.png)


## mAP by epoch

Experiments 1–8: yolo_dinov1_full_noaug, yolo_dinov2_full_aug, yolo_dinov2_full_noaug, yolo_dinov2_s1_aug, yolo_dinov2_s1_noaug, yolo_dinov2_s2_aug, yolo_dinov2_s2_noaug, yolo_raw_full_aug

![Validation mAP](comparison_report_map_part_01-08.png)

Experiments 9–9: yolo_raw_full_noaug

![Validation mAP](comparison_report_map_part_09-09.png)


## AP50 by epoch

Experiments 1–8: yolo_dinov1_full_noaug, yolo_dinov2_full_aug, yolo_dinov2_full_noaug, yolo_dinov2_s1_aug, yolo_dinov2_s1_noaug, yolo_dinov2_s2_aug, yolo_dinov2_s2_noaug, yolo_raw_full_aug

![Validation AP50](comparison_report_ap50_part_01-08.png)

Experiments 9–9: yolo_raw_full_noaug

![Validation AP50](comparison_report_ap50_part_09-09.png)

Metrics come from each experiment's JSON training report when available, with text logs filling gaps.
