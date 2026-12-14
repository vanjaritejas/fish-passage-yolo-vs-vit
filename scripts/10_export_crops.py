"""Step 10: export fish crops per TRACK for herring / non-herring labelling.

Runs RF-DETR + ByteTrack over each video and saves up to --per-track crops
(highest-confidence frames, spread over the track) for tracks seen in at least
--min-len frames. Writes data/crops/<video>/<video>_t<track>_f<frame>.jpg,
data/crops/manifest.json and the labelling page data/crops/label.html.

  python scripts/10_export_crops.py \
      --video passage_1=data/videos/passage_1.mov --video passage_2=data/videos/passage_2.mp4 \
      --video img0043=~/Downloads/IMG_0043.MOV --video nemasket="~/Downloads/nemasket_normal 2.mp4"

Open data/crops/label.html in a browser, press H / N / U per fish, click
"Download labels" and save herring_labels.json into data/crops/.
"""
import argparse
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
from fishpipe.species import crop  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="append", required=True, help="name=path (repeatable)")
    ap.add_argument("--exp", default="temporal")
    ap.add_argument("--per-track", type=int, default=4)
    ap.add_argument("--min-len", type=int, default=8)
    ap.add_argument("--max-tracks", type=int, default=120, help="per video; longest tracks first")
    ap.add_argument("--stride", type=int, default=2, help="process every Nth frame")
    args = ap.parse_args()
    cfg = load_config()
    device = pick_device("mps")
    det = load_detector("rfdetr", default_weights("rfdetr", args.exp, ROOT), cfg, device)
    root = p("data/crops")
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}

    for spec in args.video:
        name, path = spec.split("=", 1)
        cap = cv2.VideoCapture(str(Path(path).expanduser()))
        fps = (cap.get(cv2.CAP_PROP_FPS) or 30) / args.stride
        trk = ByteTrackTracker(frame_rate=fps, lost_track_buffer=int(fps), track_activation_threshold=0.5,
                               high_conf_det_threshold=0.5, minimum_consecutive_frames=3)
        seen = defaultdict(list)  # track -> [(conf, frame_idx, box)]
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % args.stride == 0:
                rgb = frame[..., ::-1].copy()
                b, s = det(rgb, conf=0.4)
                d = trk.update(sv.Detections(xyxy=b.reshape(-1, 4), confidence=s, class_id=np.zeros(len(s), int)))
                for box, c, t in zip(d.xyxy, d.confidence, d.tracker_id):
                    if t >= 0:
                        seen[int(t)].append((float(c), fi, box.copy()))
            fi += 1
        tracks = sorted([t for t, v in seen.items() if len(v) >= args.min_len], key=lambda t: -len(seen[t]))
        tracks = tracks[: args.max_tracks]
        # pick crops: split track into per_track time chunks, take best-conf frame of each
        want = {}
        for t in tracks:
            v = seen[t]
            for chunk in np.array_split(np.arange(len(v)), min(args.per_track, len(v))):
                c, f, box = max((v[i] for i in chunk), key=lambda x: x[0])
                want.setdefault(f, []).append((t, box, c))
        out = root / name
        out.mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(Path(path).expanduser()))
        entries = defaultdict(list)
        fi = 0
        while want:
            ok, frame = cap.read()
            if not ok:
                break
            for t, box, c in want.pop(fi, []):
                im = crop(frame, box)
                fn = f"{name}/{name}_t{t:04d}_f{fi:05d}.jpg"
                cv2.imwrite(str(root / fn), im)
                entries[t].append({"file": fn, "frame": fi, "det_conf": round(c, 3)})
            fi += 1
        manifest[name] = {str(t): entries[t] for t in tracks if entries[t]}
        print(f"{name}: {len(manifest[name])} tracks, {sum(len(e) for e in entries.values())} crops")

    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    write_label_page(root, manifest)
    print(f"open {root / 'label.html'}")


def write_label_page(root: Path, manifest: dict):
    items = [{"video": v, "track": t, "crops": [e["file"] for e in es]}
             for v, tr in manifest.items() for t, es in tr.items()]
    html = (Path(__file__).with_name("label_template.html").read_text()
            .replace("/*ITEMS*/[]", json.dumps(items)))
    (root / "label.html").write_text(html)


if __name__ == "__main__":
    main()
