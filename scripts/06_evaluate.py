"""Step 6: evaluate YOLO and RF-DETR with ONE shared protocol on the held-out test frames.

Metrics (identical code path for both models):
  * COCO mAP@50 and mAP@50:95 (pycocotools)
  * precision / recall / F1 at a fixed operating point (eval.conf, IoU 0.5)
  * per-frame counting error: MAE and MAPE of predicted vs labelled fish count
  * latency / FPS on this machine (batch 1, after warm-up), parameters, weight-file size

  python scripts/06_evaluate.py --exp temporal --models yolo rfdetr
Writes results/<exp>/metrics.json and results/<exp>/preds_<model>.json
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import ROOT, load_config, p, pick_device  # noqa: E402
from fishpipe.detectors import default_weights, load_detector  # noqa: E402


def match_counts(pred, gt, iou_thr):
    """Greedy one-to-one matching by score order. Returns TP, FP, FN."""
    if len(gt) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(gt)
    iou = box_iou(torch.tensor(pred), torch.tensor(gt)).numpy()
    tp = 0
    for i in range(len(pred)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= iou_thr:
            iou[:, j] = -1  # gt j is taken
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def evaluate(kind, exp, cfg, device):
    ec = cfg["eval"]
    test_dir = p(cfg["splits"]["out_dir"]) / exp / "coco" / "test"
    gt_path = test_dir / "_annotations.coco.json"
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
    weights = default_weights(kind, exp, ROOT)
    det = load_detector(kind, weights, cfg, device)

    dets, tp = [], np.zeros(3, int)
    count_err, count_gt, lat, per_img = [], [], [], []
    for img_id in coco_gt.getImgIds():
        info = coco_gt.loadImgs(img_id)[0]
        rgb = np.array(Image.open(test_dir / info["file_name"]).convert("RGB"))
        gt = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                       for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=img_id))], dtype=np.float32).reshape(-1, 4)
        boxes, scores = det(rgb, conf=0.01)           # low threshold -> full PR curve for mAP
        order = np.argsort(-scores); boxes, scores = boxes[order], scores[order]
        for b, s in zip(boxes, scores):
            dets.append({"image_id": img_id, "category_id": 0, "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
        per_img.append((boxes, scores, gt))
        keep = scores >= ec["conf"]
        tp += np.array(match_counts(boxes[keep], gt, ec["iou_match"]))
        count_err.append(int(keep.sum()) - len(gt)); count_gt.append(len(gt))

    # COCO mAP
    stats = [0.0] * 12
    if dets:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(dets)
            E = COCOeval(coco_gt, coco_dt, "bbox"); E.params.maxDets = [1, 10, 100]  # <=25 fish/frame
            E.evaluate(); E.accumulate(); E.summarize()
        stats = [float(x) for x in E.stats]

    # speed (batch 1, includes pre/post-processing — what you'd see in a real deployment loop)
    info = coco_gt.loadImgs(coco_gt.getImgIds()[0])[0]
    rgb = np.array(Image.open(test_dir / info["file_name"]).convert("RGB"))
    for _ in range(ec["speed_warmup"]):
        det(rgb, conf=ec["conf"])
    for _ in range(ec["speed_iters"]):
        t = time.perf_counter(); det(rgb, conf=ec["conf"])
        if device == "mps":
            torch.mps.synchronize()
        lat.append(time.perf_counter() - t)

    # best-F1 operating point per model (thresholds swept on the test set, reported for reference)
    best = (0.0, None)
    for thr in np.arange(0.05, 0.96, 0.05):
        c = np.zeros(3, int)
        for b, s, g in per_img:
            c += np.array(match_counts(b[s >= thr], g, ec["iou_match"]))
        f1 = 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)
        if f1 > best[0]:
            best = (f1, float(round(thr, 2)))

    TP, FP, FN = tp.tolist()
    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
    ce = np.array(count_err); cg = np.array(count_gt)
    res = {
        "model": det.name, "exp": exp, "weights": str(Path(weights).relative_to(ROOT)),
        "test_images": len(coco_gt.getImgIds()), "test_boxes": len(coco_gt.getAnnIds()),
        "mAP50": stats[1], "mAP50_95": stats[0], "mAP75": stats[2], "AR100": stats[8],
        "precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "TP": TP, "FP": FP, "FN": FN,
        "count_MAE": float(np.abs(ce).mean()), "count_bias": float(ce.mean()),
        "count_MAPE": float((np.abs(ce)[cg > 0] / cg[cg > 0]).mean()) if (cg > 0).any() else None,
        "latency_ms": float(np.median(lat) * 1000), "fps": float(1 / np.median(lat)),
        "params_M": det.n_params() / 1e6, "weights_MB": Path(weights).stat().st_size / 1e6,
        "device": device, "conf": ec["conf"], "f1_best": best[0], "conf_best": best[1],
    }
    out = p("results") / exp
    out.mkdir(parents=True, exist_ok=True)
    (out / f"preds_{kind}.json").write_text(json.dumps(dets))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="temporal")
    ap.add_argument("--models", nargs="+", default=["yolo", "rfdetr"])
    args = ap.parse_args()
    cfg = load_config()
    device = pick_device("mps")
    out = p("results") / args.exp
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "metrics.json"
    allres = json.loads(mpath.read_text()) if mpath.exists() else {}
    for k in args.models:
        r = evaluate(k, args.exp, cfg, device)
        allres[k] = r
        print(json.dumps(r, indent=2))
    mpath.write_text(json.dumps(allres, indent=2))


if __name__ == "__main__":
    main()
