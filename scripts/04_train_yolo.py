"""Step 4: fine-tune Ultralytics YOLO (CNN detector) on one experiment split.

  python scripts/04_train_yolo.py --exp temporal
  python scripts/04_train_yolo.py --exp cross_2to1 --epochs 60
Best weights -> runs/yolo/<exp>/weights/best.pt
"""
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import load_config, p, pick_device, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="temporal")
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    cfg = load_config()
    yc = cfg["yolo"]
    seed_everything(cfg["seed"])
    data = p(cfg["splits"]["out_dir"]) / args.exp / "yolo" / "data.yaml"
    model = YOLO(yc["model"])
    model.train(
        data=str(data), epochs=args.epochs or yc["epochs"], imgsz=yc["imgsz"], batch=yc["batch"],
        patience=yc["patience"], device=pick_device(yc["device"]), seed=cfg["seed"], deterministic=False,
        project=str(p("runs/yolo")), name=args.exp, exist_ok=True, workers=4,
        # augmentation suited to a fixed underwater camera
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, fliplr=0.5, flipud=0.0, degrees=3.0,
        translate=0.1, scale=0.5, mosaic=1.0, close_mosaic=10, mixup=0.1,
        plots=True,
    )


if __name__ == "__main__":
    main()
