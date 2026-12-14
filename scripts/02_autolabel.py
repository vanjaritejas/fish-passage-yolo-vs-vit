"""Step 2: zero-shot auto-labelling with Grounding DINO (text prompt "a fish.").

Writes YOLO-format labels to data/labels_auto/<video>/<frame>.txt and, unless
--no-copy, copies them to data/labels/ which is what training reads. Review /
correct data/labels/ in Label Studio or CVAT (see docs/LABELING.md) before
trusting the metrics.

  python scripts/02_autolabel.py                 # all frames
  python scripts/02_autolabel.py --limit 6 --viz # quick visual check
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import (drop_group_boxes, load_config, p, pick_device, read_yolo_labels,  # noqa: E402
                      write_yolo_labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only N frames per video (debug)")
    ap.add_argument("--viz", action="store_true", help="save box overlays to results/autolabel_viz")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--clean-only", action="store_true",
                    help="apply the group-box filter to existing label files, no model run")
    args = ap.parse_args()
    if args.clean_only:
        return clean_existing()

    cfg = load_config()
    ac = cfg["autolabel"]
    device = pick_device()
    proc = AutoProcessor.from_pretrained(ac["model"])
    model = AutoModelForZeroShotObjectDetection.from_pretrained(ac["model"]).to(device).eval()

    frames_root = p(cfg["frames"]["out_dir"])
    out_root = p(ac["out_dir"])
    viz_dir = p("results/autolabel_viz")
    stats = []
    for vid_dir in sorted(frames_root.iterdir()):
        imgs = sorted(vid_dir.glob("*.jpg"))
        if args.limit:
            imgs = imgs[:: max(1, len(imgs) // args.limit)][: args.limit]
        for img_path in tqdm(imgs, desc=vid_dir.name):
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            inputs = proc(images=img, text=ac["prompt"], return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            res = proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=ac["box_threshold"],
                text_threshold=ac["text_threshold"], target_sizes=[(h, w)])[0]
            boxes, scores = res["boxes"].float().cpu(), res["scores"].float().cpu()
            if len(boxes):
                area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (w * h)
                keep = (area >= ac["min_area_frac"]) & (area <= ac["max_area_frac"])
                boxes, scores = boxes[keep], scores[keep]
                k = nms(boxes, scores, ac["nms_iou"])
                boxes, scores = boxes[k], scores[k]
                g = torch.from_numpy(drop_group_boxes(boxes.numpy()))  # remove "whole school" boxes
                boxes, scores = boxes[g], scores[g]
            b = boxes.numpy().clip(0, [w, h, w, h])
            write_yolo_labels(out_root / vid_dir.name / f"{img_path.stem}.txt", b, w, h)
            stats.append(len(b))
            if args.viz:
                viz_dir.mkdir(parents=True, exist_ok=True)
                im = cv2.imread(str(img_path))
                for (x1, y1, x2, y2), s in zip(b.astype(int), scores.numpy()):
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(im, f"{s:.2f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imwrite(str(viz_dir / img_path.name), im)

    print(f"frames: {len(stats)}  boxes: {sum(stats)}  mean/frame: {np.mean(stats):.2f}")
    if not args.no_copy and not args.limit:
        dst = p(ac["review_dir"])
        if dst.exists():
            print(f"{dst} already exists - not overwriting (it may contain human edits).")
        else:
            shutil.copytree(out_root, dst)
            print(f"copied auto labels -> {dst}  (review these before final evaluation)")


def clean_existing():
    from PIL import Image
    cfg = load_config()
    frames_root = p(cfg["frames"]["out_dir"])
    for root in (p(cfg["autolabel"]["out_dir"]), p(cfg["autolabel"]["review_dir"])):
        removed = total = 0
        for txt in sorted(root.glob("*/*.txt")):
            w, h = Image.open(frames_root / txt.parent.name / f"{txt.stem}.jpg").size
            b = read_yolo_labels(txt, w, h)
            keep = drop_group_boxes(b)
            total += len(b); removed += int((~keep).sum())
            if (~keep).any():
                write_yolo_labels(txt, b[keep], w, h)
        print(f"{root}: removed {removed} group boxes of {total}")


if __name__ == "__main__":
    main()
