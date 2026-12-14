"""Step 7: run each trained detector + ByteTrack over a video, count unique fish,
and write a side-by-side YOLO | RF-DETR demo video and GIF.

  python scripts/07_track_count.py --exp temporal --video passage_2
  python scripts/07_track_count.py --exp temporal --video passage_1 --test-only
--test-only renders just the held-out test segment (last `splits.test` fraction).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import ROOT, load_config, p, pick_device  # noqa: E402
from fishpipe.detectors import default_weights, load_detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="temporal")
    ap.add_argument("--video", default="passage_2")
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--width", type=int, default=800, help="width of each panel in the output")
    ap.add_argument("--gif-seconds", type=float, default=6)
    args = ap.parse_args()
    cfg = load_config()
    device = pick_device("mps")
    conf = cfg["eval"]["conf"]

    kinds = ["yolo", "rfdetr"]
    dets = {k: load_detector(k, default_weights(k, args.exp, ROOT), cfg, device) for k in kinds}
    cap = cv2.VideoCapture(str(p(cfg["videos"][args.video])))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = int(n * (1 - cfg["splits"]["test"])) if args.test_only else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    trackers = {k: ByteTrackTracker(frame_rate=fps, lost_track_buffer=int(fps), track_activation_threshold=0.5,
                                    high_conf_det_threshold=0.5, minimum_consecutive_frames=3) for k in kinds}
    ids = {k: set() for k in kinds}
    per_frame = {k: [] for k in kinds}
    box_ann = sv.BoxAnnotator(thickness=2)
    lab_ann = sv.LabelAnnotator(text_scale=0.5, text_padding=3)
    trace_ann = {k: sv.TraceAnnotator(trace_length=30, thickness=2) for k in kinds}

    out_dir = p("results") / args.exp / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.video}{'_test' if args.test_only else ''}"
    writer, gif_frames = None, []
    fi = start
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = args.width / w
        small = cv2.resize(frame, (args.width, int(h * s)))
        rgb = frame[..., ::-1].copy()
        panels = []
        for k in kinds:
            boxes, scores = dets[k](rgb, conf=conf)
            d = sv.Detections(xyxy=boxes.reshape(-1, 4) * s, confidence=scores,
                              class_id=np.zeros(len(scores), int))
            d = trackers[k].update(d)
            d = d[d.tracker_id >= 0]  # drop not-yet-confirmed tracks
            ids[k].update(d.tracker_id.tolist())
            per_frame[k].append(len(d))
            im = small.copy()
            im = trace_ann[k].annotate(im, d)
            im = box_ann.annotate(im, d)
            im = lab_ann.annotate(im, d, labels=[f"#{t} {c:.2f}" for t, c in zip(d.tracker_id, d.confidence)])
            cv2.rectangle(im, (0, 0), (args.width, 34), (0, 0, 0), -1)
            cv2.putText(im, f"{dets[k].name} | in frame: {len(d)} | unique: {len(ids[k])}", (8, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            panels.append(im)
        combo = np.hstack(panels)
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / f"{tag}_side_by_side.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (combo.shape[1], combo.shape[0]))
        writer.write(combo)
        if len(gif_frames) < args.gif_seconds * 10 and (fi - start) % 3 == 0:
            gif_frames.append(cv2.resize(combo, (combo.shape[1] // 2, combo.shape[0] // 2))[..., ::-1])
        fi += 1
    writer.release()

    from PIL import Image
    imgs = [Image.fromarray(g) for g in gif_frames]
    imgs[0].save(out_dir / f"{tag}_side_by_side.gif", save_all=True, append_images=imgs[1:],
                 duration=100, loop=0, optimize=True)
    summary = {k: {"model": dets[k].name, "unique_tracks": len(ids[k]),
                   "mean_in_frame": float(np.mean(per_frame[k])), "max_in_frame": int(np.max(per_frame[k]))}
               for k in kinds}
    summary["frames"] = fi - start
    (out_dir / f"{tag}_counts.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
