# Labels: how they were made and how to improve them

## Current state

`data/labels/` holds one YOLO-format `.txt` per sampled frame
(`class cx cy w h`, normalised, class `0 = fish`). They were produced **zero-shot**
by Grounding DINO (`IDEA-Research/grounding-dino-base`, prompt `"a fish."`,
box threshold 0.22) via `scripts/02_autolabel.py`, with size filtering, NMS and
removal of "group" boxes that enclose two or more fish (140 removed).

Spot checks show the boxes are precise but **recall is incomplete**: dark fish
behind the grating and heavily overlapping fish in dense schools are sometimes
missed. Because both the training targets *and* the test ground truth come
from this labeller, the reported metrics measure "how well each model learns
and generalises from the same noisy teacher", not absolute accuracy. Treat
them as a fair *relative* comparison of YOLO vs ViT.

## Reviewing the labels (recommended before quoting absolute numbers)

The test frames matter most. List them with:

```bash
ls data/datasets/temporal/yolo/images/test
```

### Option A: Label Studio (local, free)

```bash
pip install label-studio label-studio-converter
label-studio-converter import yolo -i data/datasets/temporal/yolo \
    -o ls_tasks.json --image-root-url /data/local-files/?d=images
LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true label-studio
```

Create a project with a `RectangleLabels` config containing one label `fish`,
import `ls_tasks.json`, fix the boxes, export as **YOLO**, and copy the `.txt`
files back into `data/labels/<video>/`.

### Option B: CVAT

Create a task from `data/frames/<video>`, upload annotations as
"YOLO 1.1", correct them, export "YOLO 1.1", and copy them back.

### After editing

```bash
python scripts/03_make_splits.py      # rebuild datasets from data/labels
./run_pipeline.sh                     # retrain + re-evaluate everything
```

`02_autolabel.py` never overwrites an existing `data/labels/`, so your edits are safe.
