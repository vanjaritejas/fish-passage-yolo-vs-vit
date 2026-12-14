"""Thin wrappers so YOLO and RF-DETR expose the same interface:

    det = load_detector("yolo", weights)            # or "rfdetr"
    boxes_xyxy, scores = det(rgb_numpy_image, conf)
"""
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


class YoloDetector:
    name = "YOLO11s (CNN)"

    def __init__(self, weights, device, imgsz):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device, self.imgsz = device, imgsz

    def __call__(self, rgb, conf=0.25):
        r = self.model.predict(rgb[..., ::-1], conf=conf, imgsz=self.imgsz, device=self.device,
                               verbose=False, max_det=300)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def n_params(self):
        return sum(x.numel() for x in self.model.model.parameters())


class RFDETRDetector:
    name = "RF-DETR-S (ViT)"

    def __init__(self, weights, device, variant, resolution):
        import rfdetr
        # our own checkpoint -> trusted; variant/resolution are read from it
        self.model = rfdetr.RFDETR.from_checkpoint(str(weights), trust_checkpoint=True, device=device)
        # inference snapshot (eval mode, fused); torch.compile gave no speed-up on MPS
        self.infer = self.model.inference(compile=False)

    def __call__(self, rgb, conf=0.25):
        d = self.infer.predict(rgb, threshold=conf)
        return np.asarray(d.xyxy, dtype=np.float32).reshape(-1, 4), np.asarray(d.confidence, dtype=np.float32)

    def n_params(self):
        m = self.model.model.model
        return sum(x.numel() for x in m.parameters())


def default_weights(kind: str, exp: str, root: Path) -> Path:
    if kind == "yolo":
        return root / "runs" / "yolo" / exp / "weights" / "best.pt"
    d = root / "runs" / "rfdetr" / exp
    for n in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "checkpoint.pth"):
        if (d / n).exists():
            return d / n
    return d / "checkpoint_best_total.pth"


def load_detector(kind: str, weights, cfg: dict, device: str):
    if kind == "yolo":
        return YoloDetector(weights, device, cfg["yolo"]["imgsz"])
    return RFDETRDetector(weights, device, cfg["rfdetr"]["variant"], cfg["rfdetr"]["resolution"])
