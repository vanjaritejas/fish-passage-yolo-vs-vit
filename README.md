# Fish Passage Detection: YOLO vs Vision Transformer

An end-to-end computer-vision pipeline that detects, tracks and counts fish in
fishway viewing-window footage. It compares a **CNN detector (Ultralytics YOLO11)**
with a **Vision Transformer detector (RF-DETR, DINOv2 ViT backbone)** under one
shared training, evaluation and tracking protocol.

![side by side](results/temporal/videos/passage_2_test_side_by_side.gif)

## Results

![comparison](results/comparison.png)

Main experiment (time-based split, 119 held-out frames, 1,237 labelled fish):

| Model | Backbone | mAP@50 | mAP@50:95 | Best F1 | FPS (M5) | Params | Weights |
|---|---|---|---|---|---|---|---|
| YOLO11s | CNN | 0.967 | 0.817 | 0.925 | **71** | **9.4 M** | **19 MB** |
| RF-DETR-S | DINOv2 ViT | **0.975** | **0.839** | **0.935** | 22 | 31.8 M | 127 MB |

Generalisation to an unseen camera (cross-video):

| Train → Test | YOLO mAP@50:95 | RF-DETR mAP@50:95 | YOLO best F1 | RF-DETR best F1 |
|---|---|---|---|---|
| video 2 → video 1 | 0.715 | **0.802** | 0.902 | **0.907** |
| video 1 → video 2 | 0.488 | **0.596** | 0.764 | **0.816** |

Full tables, including precision, recall, counting error and latency: [`results/COMPARISON.md`](results/COMPARISON.md).

### Takeaways

1. **On frames from cameras it has seen, accuracy is nearly tied.** RF-DETR leads by +0.8 mAP@50 and +2.2 mAP@50:95, so its boxes are tighter.
2. **The ViT generalises better.** On a camera and scene it never trained on, RF-DETR is +8.7 and +10.8 mAP@50:95 ahead. The hardest case is learning from the sparse video 1 and testing on the dense school in video 2. The DINOv2 backbone's pre-training seems to carry over better than YOLO's CNN features.
3. **YOLO is about 3× faster and about 3.4× smaller.** At 71 FPS it runs well above real time on a laptop. RF-DETR at 22 FPS is near real time for 30 fps footage.
4. **Confidence calibration differs under domain shift.** In the video 1 → video 2 test, RF-DETR at the shared conf 0.25 has high precision (0.90) but low recall (0.67). Its best-F1 threshold drops to 0.15. Tune the threshold per deployment site.
5. **Both models "over-count" by about 2 fish per frame in the dense school.** Visual checks show many of those extra boxes are real fish the auto-labeller missed, which lowers the measured precision for both models (see Labels below).

### Tracking and counting (test segments)

| Video segment | Model | Mean fish in frame | Max in frame |
|---|---|---|---|
| video 2, last 4.3 s | YOLO11s | 29.1 | 35 |
| video 2, last 4.3 s | RF-DETR-S | 27.8 | 36 |
| video 1, last 8.3 s | YOLO11s | 2.5 | 5 |
| video 1, last 8.3 s | RF-DETR-S | 2.5 | 5 |

In the dense, milling school, ByteTrack IDs fragment: there are many more unique track IDs than real fish. Count fish per frame or across a crossing line, not by unique IDs. The `*_counts.json` files in `results/temporal/videos/` hold the raw numbers.

## Testing on new, unseen sites

Both models (trained only on the two Milford videos) were run unchanged on two
videos from other fishways, with no labels. `scripts/09_infer_video.py` writes
an annotated side-by-side video, a per-detection CSV (frame, time, track ID,
box, detection confidence) and a summary.

| Video | Footage | YOLO11s | RF-DETR-S (ViT) |
|---|---|---|---|
| Nemasket River, 17 s, 426×240 fixed underwater cam | few, clearly visible fish | **Flags a white tag on the wall as a fish in 470/512 frames** (mean conf 0.68); finds 340 other detections | Tag flagged in 39 frames (conf 0.43); 1,155 fish detections |
| `IMG_0043`, 45 s, 1080×1920 handheld phone, turbulent water | dense, motion-blurred school | 8.7 fish/frame, extra large boxes on the orange grating | 7.3 fish/frame, tighter boxes, 0.80–0.94 conf on clear fish |

This repeats the cross-video finding: **the ViT detector transfers to new
cameras far better than the CNN**. On the Nemasket camera, YOLO is unusable
without retraining. Raw numbers are in `results/unseen/*/summary.json` and
`detections_*.csv`.

```bash
python scripts/09_infer_video.py --video path/to/video.mp4 --name mysite
```

## Herring vs non-herring

Each tracked fish can be labelled **herring** (river herring: alewife or
blueback herring) or **non-herring**, with a probability. The probability is
averaged over the track, so one blurry frame cannot flip the label.

**Zero-shot does not work here.** BioCLIP 2 prompted with species names gave
clearly visible river herring a herring probability of only 0.01–0.09, and
mostly predicted salmon, eel or lamprey. So the classifier is a
logistic-regression probe on BioCLIP 2 (ViT-L/14) image embeddings, trained
from a few hundred hand-labelled fish:

```bash
# 1. track fish and export up to 4 crops per fish (264 fish from the 4 videos)
python scripts/10_export_crops.py --video passage_1=data/videos/passage_1.mov \
    --video passage_2=data/videos/passage_2.mp4 --video site3=IMG_0043.MOV --video nemasket=nemasket.mp4
# 2. open data/crops/label.html, press H / N / U per fish, download herring_labels.json into data/crops/
# 3. train + cross-validate (grouped by fish, and leave-one-video-out)
python scripts/11_train_species.py
# 4. re-run inference: boxes are now green "herring 0.93" / orange "non-herring 0.81"
python scripts/09_infer_video.py --video IMG_0043.MOV --name site3
```

## Pipeline

```
 2 videos ──► 01 frame sampling (10 fps) ──► 02 zero-shot auto-labels (Grounding DINO)
                                                     │
                       03 leakage-safe splits ◄──────┘  (YOLO + COCO formats)
                         │                │
             04 YOLO11s (CNN)      05 RF-DETR-S (ViT)
                         │                │
                         └──► 06 shared evaluator ◄──┘   mAP, P/R/F1, count error, FPS
                                      │
                    07 ByteTrack tracking + counting ──► side-by-side demo video
                                      │
                    08 report ──► results/COMPARISON.md, results/comparison.png
```

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_extract_frames.py` | Keeps 1 of every 3 frames (30 → 10 fps): 838 frames from 84 s of video |
| 2 | `scripts/02_autolabel.py` | Grounding DINO, prompt `"a fish."`, size filter, NMS and "whole-school" box removal → YOLO labels in `data/labels/` |
| 3 | `scripts/03_make_splits.py` | Time-based and cross-video splits with a 1 s gap, exported as YOLO and COCO |
| 4 | `scripts/04_train_yolo.py` | Fine-tunes `yolo11s.pt` (COCO-pretrained) |
| 5 | `scripts/05_train_rfdetr.py` | Fine-tunes RF-DETR Small (COCO-pretrained, DINOv2 ViT backbone) |
| 6 | `scripts/06_evaluate.py` | Same code scores both models: pycocotools mAP, P/R/F1 at conf 0.25, counting MAE, latency |
| 7 | `scripts/07_track_count.py` | Each detector + ByteTrack → unique-fish counts and a side-by-side video/GIF |
| 8 | `scripts/08_report.py` | Markdown tables and the comparison chart |
| 9 | `scripts/09_infer_video.py` | Any new video → tracked detections with confidence (+ herring label once trained) |
| 10 | `scripts/10_export_crops.py` | Per-track fish crops + a one-key labelling page |
| 11 | `scripts/11_train_species.py` | BioCLIP 2 embeddings + logistic-regression herring probe, grouped CV |

All settings live in [`configs/config.yaml`](configs/config.yaml).

## Data and splits

| Video | Length | Resolution | Scene |
|---|---|---|---|
| `passage_1` | 55 s, 1,651 frames | 1348×662 | 1–4 large fish, dark grating background |
| `passage_2` | 29 s, 859 frames | 1628×1080 | dense school (10+ fish), scale bar |

Consecutive video frames are near-duplicates, so a **random split leaks** test
frames into training and inflates every metric. Instead:

| Experiment | Train | Val | Test | What it measures |
|---|---|---|---|---|
| `temporal` | first 70% of each video | next 15% | last 15% | same cameras, unseen moments |
| `cross_2to1` | video 2 (85%) | video 2 (15%) | **all of video 1** | generalisation to a new camera and scene |
| `cross_1to2` | video 1 (85%) | video 1 (15%) | **all of video 2** | sparse scene → dense school |

A gap of 10 sampled frames (1 s) separates consecutive blocks.

## Labels: read this before quoting numbers

No human annotations came with the videos. Labels were generated zero-shot by
Grounding DINO (6,697 boxes over 838 frames). Grounding DINO sometimes draws one
box around a whole school as well as the individual fish. Those 140 "group"
boxes are removed automatically: any box that mostly contains two or more
smaller boxes is dropped (`fishpipe.drop_group_boxes`). The labels were then
spot-checked visually: boxes are precise, but some fish are
missed (dark fish behind the grating, heavy overlap in the school). Both models
train *and* are tested against these labels, so the results are a fair
**relative** comparison of YOLO and ViT learning from the same teacher, not an
absolute accuracy claim. See [`docs/LABELING.md`](docs/LABELING.md) to review
the labels in Label Studio or CVAT and re-run.

## Quick start

```bash
git clone https://github.com/vanjaritejas/fish-passage-yolo-vs-vit.git
cd fish-passage-yolo-vs-vit
pip install -r requirements.txt
# put your videos at data/videos/passage_1.mov and data/videos/passage_2.mp4
./run_pipeline.sh                       # everything, all three experiments
EXPS=temporal ./run_pipeline.sh         # just the main experiment
```

Individual steps:

```bash
python scripts/04_train_yolo.py   --exp temporal
python scripts/05_train_rfdetr.py --exp temporal
python scripts/06_evaluate.py     --exp temporal
python scripts/07_track_count.py  --exp temporal --video passage_2 --test-only
python scripts/08_report.py
```

No local GPU? Use [`notebooks/colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb).
The device is picked automatically (CUDA → Apple MPS → CPU).

## Tools and platform

- **Frameworks:** PyTorch, Ultralytics (YOLO11), RF-DETR (Roboflow, Apache-2.0), Hugging Face Transformers (Grounding DINO)
- **Tracking and visualisation:** supervision (ByteTrack), OpenCV
- **Evaluation:** pycocotools, matplotlib
- **Hardware used for the reported results:** Apple M5 MacBook, 16 GB unified memory, PyTorch MPS backend

## Repository layout

```
configs/config.yaml     all hyper-parameters and paths
fishpipe/               shared helpers + unified detector wrappers
scripts/01..08_*.py     pipeline steps
data/labels/            auto-generated YOLO labels (committed; edit these to improve)
results/                metrics.json per experiment, COMPARISON.md, comparison.png, demo GIFs
docs/LABELING.md        how labels were made and how to review them
notebooks/              Colab notebook
```

## Limitations

- About 84 s of footage from two cameras: enough to compare architectures, not to deploy.
- Labels are machine-generated (see above).
- Single class (`fish`); species classification would need expert labels.
- Laptop-scale training budget on a 16 GB Apple M5: YOLO 40 epochs at 640 px (30 for cross-video),
  RF-DETR 12 epochs at 512 px (10 for cross-video). Both may improve with longer schedules on a CUDA GPU.
- Speed is batch-1 on Apple MPS, including pre- and post-processing. CUDA/TensorRT numbers would differ.

## License

Code: MIT. Model weights inherit their upstream licenses (Ultralytics YOLO: AGPL-3.0; RF-DETR: Apache-2.0).
