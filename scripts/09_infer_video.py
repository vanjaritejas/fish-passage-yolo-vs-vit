"""Step 9: run the trained detectors on ANY new video (no labels needed).

For every frame: YOLO and RF-DETR detections + ByteTrack IDs + confidence scores.
If a herring classifier has been trained (scripts/11_train_species.py), each
tracked fish also gets a herring / non-herring label with its probability,
averaged over the track so a single blurry frame cannot flip it.

  python scripts/09_infer_video.py --video ~/Downloads/IMG_0043.MOV --name site3
Outputs in results/unseen/<name>/:
  <name>_side_by_side.mp4 / .gif   annotated video (both models)
  detections_<model>.csv           frame, time, track_id, box, det_conf[, herring_prob, label]
  summary.json                     per-model statistics
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import ROOT, load_config, p, pick_device  # noqa: E402
from fishpipe.detectors import default_weights, load_detector  # noqa: E402

GREEN, RED, GREY = sv.Color.from_hex("#00b894"), sv.Color.from_hex("#f47230"), sv.Color.from_hex("#9c9c9c")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--exp", default="temporal", help="which trained models to use")
    ap.add_argument("--models", nargs="+", default=["yolo", "rfdetr"])
    ap.add_argument("--conf", type=float, default=None, help="detection threshold (default: eval.conf)")
    ap.add_argument("--width", type=int, default=640, help="panel width in the output video")
    ap.add_argument("--gif-seconds", type=float, default=6)
    ap.add_argument("--no-species", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    device = pick_device("mps")
    conf = args.conf if args.conf is not None else cfg["eval"]["conf"]

    dets = {k: load_detector(k, default_weights(k, args.exp, ROOT), cfg, device) for k in args.models}
    species = None
    if not args.no_species:
        from fishpipe.species import HerringClassifier
        species = HerringClassifier.load_if_trained(device)
        print("species classifier:", "loaded" if species else "not trained yet -> detection only")

    cap = cv2.VideoCapture(str(Path(args.video).expanduser()))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    trackers = {k: ByteTrackTracker(frame_rate=fps, lost_track_buffer=int(fps), track_activation_threshold=0.5,
                                    high_conf_det_threshold=0.5, minimum_consecutive_frames=3) for k in dets}
    traces = {k: sv.TraceAnnotator(trace_length=30, thickness=2) for k in dets}
    track_probs = {k: defaultdict(list) for k in dets}   # track id -> herring probs seen so far
    rows = {k: [] for k in dets}
    per_frame = {k: [] for k in dets}

    out = p("results") / "unseen" / args.name
    out.mkdir(parents=True, exist_ok=True)
    writer, gif, fi = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = args.width / w
        small = cv2.resize(frame, (args.width, int(h * s)))
        rgb = frame[..., ::-1].copy()
        panels = []
        for k, det in dets.items():
            boxes, scores = det(rgb, conf=conf)
            d = sv.Detections(xyxy=boxes.reshape(-1, 4), confidence=scores, class_id=np.zeros(len(scores), int))
            d = trackers[k].update(d)
            d = d[d.tracker_id >= 0]
            hp = species.herring_prob(rgb, d.xyxy) if (species is not None and len(d)) else None
            labels, colors = [], []
            for i, (tid, c) in enumerate(zip(d.tracker_id, d.confidence)):
                row = {"frame": fi, "time_s": round(fi / fps, 3), "track_id": int(tid),
                       "x1": round(float(d.xyxy[i, 0]), 1), "y1": round(float(d.xyxy[i, 1]), 1),
                       "x2": round(float(d.xyxy[i, 2]), 1), "y2": round(float(d.xyxy[i, 3]), 1),
                       "det_conf": round(float(c), 4)}
                if hp is not None:
                    track_probs[k][tid].append(float(hp[i]))
                    tp = float(np.mean(track_probs[k][tid]))   # track-level herring probability
                    lab = "herring" if tp >= 0.5 else "non-herring"
                    row.update(herring_prob_frame=round(float(hp[i]), 4), herring_prob_track=round(tp, 4), label=lab)
                    labels.append(f"#{tid} {lab} {max(tp, 1 - tp):.2f} | det {c:.2f}")
                    colors.append(GREEN if lab == "herring" else RED)
                else:
                    labels.append(f"#{tid} fish {c:.2f}")
                    colors.append(GREY)
                rows[k].append(row)
            per_frame[k].append(len(d))
            ds = sv.Detections(xyxy=d.xyxy * s, confidence=d.confidence, class_id=np.arange(len(d)),
                               tracker_id=d.tracker_id)
            pal = sv.ColorPalette(colors or [GREY])
            im = traces[k].annotate(small.copy(), ds)
            im = sv.BoxAnnotator(color=pal, thickness=2, color_lookup=sv.ColorLookup.INDEX).annotate(im, ds)
            im = sv.LabelAnnotator(color=pal, text_scale=0.4, text_padding=2,
                                   color_lookup=sv.ColorLookup.INDEX).annotate(im, ds, labels=labels)
            cv2.rectangle(im, (0, 0), (args.width, 26), (0, 0, 0), -1)
            cv2.putText(im, f"{det.name} | fish in frame: {len(d)}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            panels.append(im)
        combo = np.hstack(panels)
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{args.name}_side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (combo.shape[1], combo.shape[0]))
        writer.write(combo)
        if len(gif) < args.gif_seconds * 10 and fi % 3 == 0:
            g = cv2.resize(combo, (combo.shape[1] // 2, combo.shape[0] // 2)) if combo.shape[1] > 1000 else combo
            gif.append(g[..., ::-1])
        fi += 1
    writer.release()
    from PIL import Image
    ims = [Image.fromarray(g) for g in gif]
    ims[0].save(out / f"{args.name}_side_by_side.gif", save_all=True, append_images=ims[1:], duration=100, loop=0)

    summary = {"video": Path(args.video).name, "frames": fi, "fps": fps, "conf": conf}
    for k, det in dets.items():
        with open(out / f"detections_{k}.csv", "w", newline="") as f:
            if rows[k]:
                wr = csv.DictWriter(f, fieldnames=list(rows[k][-1].keys()))
                wr.writeheader(); wr.writerows(rows[k])
        confs = np.array([r["det_conf"] for r in rows[k]]) if rows[k] else np.zeros(0)
        sm = {"model": det.name, "detections": len(rows[k]),
              "mean_det_conf": float(confs.mean()) if len(confs) else None,
              "median_det_conf": float(np.median(confs)) if len(confs) else None,
              "mean_in_frame": float(np.mean(per_frame[k])), "max_in_frame": int(np.max(per_frame[k])),
              "frames_with_fish": int(np.sum(np.array(per_frame[k]) > 0))}
        if species is not None and track_probs[k]:
            tp = {t: float(np.mean(v)) for t, v in track_probs[k].items() if len(v) >= 5}  # ignore very short tracks
            sm.update(tracks_classified=len(tp), herring_tracks=sum(v >= 0.5 for v in tp.values()),
                      non_herring_tracks=sum(v < 0.5 for v in tp.values()))
        summary[k] = sm
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
