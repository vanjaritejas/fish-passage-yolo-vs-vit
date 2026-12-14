# YOLO vs Vision Transformer (RF-DETR) — results

All numbers are produced by `scripts/06_evaluate.py` with one shared protocol (pycocotools mAP, IoU 0.5 matching at conf 0.25, batch-1 latency incl. pre/post-processing).

## Temporal split (both videos)
Test set: 119 frames, 1237 labelled fish.

| Model | mAP50 | mAP50_95 | precision | recall | f1 | f1_best | conf_best | count_MAE | latency_ms | fps | params_M | weights_MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11s (CNN) | 0.967 | 0.817 | 0.811 | 0.985 | 0.890 | 0.925 | 0.600 | 2.286 | 14.028 | 71.288 | 9.428 | 19.158 |
| RF-DETR-S (ViT) | 0.975 | 0.839 | 0.806 | 0.987 | 0.887 | 0.935 | 0.550 | 2.353 | 44.753 | 22.345 | 31.791 | 127.486 |

## Train vid 2 → test vid 1
Test set: 551 frames, 1390 labelled fish.

| Model | mAP50 | mAP50_95 | precision | recall | f1 | f1_best | conf_best | count_MAE | latency_ms | fps | params_M | weights_MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11s (CNN) | 0.926 | 0.715 | 0.814 | 0.949 | 0.876 | 0.902 | 0.700 | 0.626 | 14.096 | 70.941 | 9.428 | 19.157 |
| RF-DETR-S (ViT) | 0.940 | 0.802 | 0.816 | 0.938 | 0.873 | 0.907 | 0.700 | 0.637 | 42.619 | 23.464 | 31.791 | 127.486 |

## Train vid 1 → test vid 2
Test set: 287 frames, 5307 labelled fish.

| Model | mAP50 | mAP50_95 | precision | recall | f1 | f1_best | conf_best | count_MAE | latency_ms | fps | params_M | weights_MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11s (CNN) | 0.784 | 0.488 | 0.757 | 0.762 | 0.759 | 0.764 | 0.200 | 2.139 | 16.074 | 62.214 | 9.428 | 19.149 |
| RF-DETR-S (ViT) | 0.880 | 0.596 | 0.897 | 0.669 | 0.766 | 0.816 | 0.150 | 4.941 | 41.495 | 24.099 | 31.791 | 127.486 |
