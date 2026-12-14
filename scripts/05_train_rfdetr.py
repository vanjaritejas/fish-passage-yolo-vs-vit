"""Step 5: fine-tune RF-DETR (DETR-style detector with a DINOv2 Vision Transformer backbone).

  python scripts/05_train_rfdetr.py --exp temporal
Best weights -> runs/rfdetr/<exp>/checkpoint_best_total.pth
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for any op MPS lacks

import rfdetr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import load_config, p, pick_device, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="temporal")
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    cfg = load_config()
    rc = cfg["rfdetr"]
    seed_everything(cfg["seed"])
    device = pick_device(rc["device"])
    Model = getattr(rfdetr, rc["variant"])
    model = Model(resolution=rc["resolution"], device=device)
    model.train(
        dataset_dir=str(p(cfg["splits"]["out_dir"]) / args.exp / "coco"),
        output_dir=str(p("runs/rfdetr") / args.exp),
        epochs=args.epochs or rc["epochs"], batch_size=rc["batch_size"],
        grad_accum_steps=rc["grad_accum_steps"], lr=rc["lr"], device=device,
        num_workers=rc.get("num_workers", 2), expanded_scales=rc.get("expanded_scales", True),
        checkpoint_interval=10,
    )


if __name__ == "__main__":
    main()
