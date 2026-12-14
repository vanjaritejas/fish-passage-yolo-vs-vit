"""Step 1: sample frames from each video.

Output: data/frames/<video>/<video>_f000123.jpg  (frame index = original video frame number)
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import load_config, p  # noqa: E402


def main():
    cfg = load_config()
    fc = cfg["frames"]
    for name, vpath in cfg["videos"].items():
        cap = cv2.VideoCapture(str(p(vpath)))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {vpath}")
        out = p(fc["out_dir"]) / name
        out.mkdir(parents=True, exist_ok=True)
        idx = kept = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % fc["every_n"] == 0:
                h, w = frame.shape[:2]
                s = fc["max_side"] / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / f"{name}_f{idx:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                kept += 1
            idx += 1
        print(f"{name}: {idx} frames read, {kept} kept -> {out}")


if __name__ == "__main__":
    main()
