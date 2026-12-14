#!/usr/bin/env bash
# End-to-end: frames -> auto-labels -> splits -> train YOLO + RF-DETR -> evaluate -> track/count -> report
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
EXPS=${EXPS:-"temporal cross_2to1 cross_1to2"}

$PY scripts/01_extract_frames.py
[ -d data/labels ] || $PY scripts/02_autolabel.py
$PY scripts/03_make_splits.py
for exp in $EXPS; do
  if [ "$exp" = temporal ]; then Y=(); R=(); else Y=(--epochs 30); R=(--epochs 10); fi  # budgets used for the reported results
  $PY scripts/04_train_yolo.py   --exp "$exp" ${Y[@]+"${Y[@]}"}
  $PY scripts/05_train_rfdetr.py --exp "$exp" ${R[@]+"${R[@]}"}
  $PY scripts/06_evaluate.py     --exp "$exp"
done
$PY scripts/07_track_count.py --exp temporal --video passage_2 --test-only
$PY scripts/07_track_count.py --exp temporal --video passage_1 --test-only
$PY scripts/08_report.py
