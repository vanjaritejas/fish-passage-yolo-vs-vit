"""Step 3: build leakage-safe train/val/test splits in YOLO and COCO formats.

Experiments (configs/config.yaml -> splits.experiments):
  temporal   : each video is cut in time into train | gap | val | gap | test
  cross_AtoB : train/val on video A (temporal 85/15 cut + gap), test on all of video B

Why not random? Neighbouring frames are near-duplicates; a random split puts
copies of test frames in train and inflates every metric.

Layout written per experiment:
  data/datasets/<exp>/yolo/{images,labels}/{train,val,test}/  + data.yaml
  data/datasets/<exp>/coco/{train,valid,test}/_annotations.coco.json (+ images)
Images are symlinks to data/frames.
"""
import json
import os
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import load_config, p, read_yolo_labels  # noqa: E402


def temporal_cut(items, fracs, gap):
    """Split an ordered list into consecutive blocks with `gap` items dropped between blocks."""
    n = len(items)
    usable = n - gap * (len(fracs) - 1)
    out, start = [], 0
    for i, f in enumerate(fracs):
        size = round(usable * f) if i < len(fracs) - 1 else n - start
        out.append(items[start:start + size])
        start += size + gap
    return out


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main():
    cfg = load_config()
    sc = cfg["splits"]
    frames_root = p(cfg["frames"]["out_dir"])
    labels_root = p(cfg["autolabel"]["review_dir"])
    if not labels_root.exists():
        raise SystemExit(f"{labels_root} missing - run 02_autolabel.py first")
    videos = sorted(cfg["videos"])
    frames = {v: sorted((frames_root / v).glob("*.jpg")) for v in videos}
    gap = sc["gap_frames"]

    summary = {}
    for exp, spec in sc["experiments"].items():
        split = {"train": [], "val": [], "test": []}
        if exp == "temporal":
            for v in videos:
                tr, va, te = temporal_cut(frames[v], [sc["train"], sc["val"], sc["test"]], gap)
                split["train"] += tr; split["val"] += va; split["test"] += te
        else:
            for v in spec["train"]:
                tr, va = temporal_cut(frames[v], [0.85, 0.15], gap)
                split["train"] += tr; split["val"] += va
            for v in spec["test"]:
                split["test"] += frames[v]

        root = p(sc["out_dir"]) / exp
        if root.exists():
            shutil.rmtree(root)
        # ---- YOLO ----
        for s, imgs in split.items():
            for img in imgs:
                link(img, root / "yolo" / "images" / s / img.name)
                lab = labels_root / img.parent.name / f"{img.stem}.txt"
                dst = root / "yolo" / "labels" / s / f"{img.stem}.txt"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(lab.read_text() if lab.exists() else "")
        (root / "yolo" / "data.yaml").write_text(
            f"path: {root / 'yolo'}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(cfg["classes"])))
        # ---- COCO ----
        for s, imgs in split.items():
            cs = "valid" if s == "val" else s
            images, anns = [], []
            for i, img in enumerate(imgs):
                w, h = Image.open(img).size
                link(img, root / "coco" / cs / img.name)
                images.append({"id": i, "file_name": img.name, "width": w, "height": h})
                for x1, y1, x2, y2 in read_yolo_labels(labels_root / img.parent.name / f"{img.stem}.txt", w, h):
                    bw, bh = float(x2 - x1), float(y2 - y1)
                    anns.append({"id": len(anns), "image_id": i, "category_id": 0,
                                 "bbox": [float(x1), float(y1), bw, bh], "area": bw * bh, "iscrowd": 0})
            coco = {"images": images, "annotations": anns,
                    "categories": [{"id": 0, "name": "fish", "supercategory": "none"}]}
            (root / "coco" / cs / "_annotations.coco.json").write_text(json.dumps(coco))
        summary[exp] = {s: {"images": len(v),
                            "boxes": sum(len((labels_root / i.parent.name / f"{i.stem}.txt").read_text().split("\n")) - 1
                                         for i in v if (labels_root / i.parent.name / f"{i.stem}.txt").exists())}
                        for s, v in split.items()}
        print(exp, summary[exp])
    p("results").mkdir(exist_ok=True)
    (p("results") / "split_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
