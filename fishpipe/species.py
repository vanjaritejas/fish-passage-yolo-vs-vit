"""Herring vs non-herring classification of detected fish crops.

Image embeddings come from BioCLIP 2 (a ViT-L/14 trained on the Tree of Life);
a small logistic-regression probe on top is trained from labelled crops
(scripts/10_export_crops.py -> label -> scripts/11_train_species.py).

Zero-shot text prompts were tried first and rejected: on fishway crops BioCLIP
gave clearly visible river herring a herring probability of only 0.01-0.09.
"""
import json
from pathlib import Path

import numpy as np

from fishpipe import ROOT

EMBEDDER = "hf-hub:imageomics/bioclip-2"
PROBE_PATH = ROOT / "models" / "herring_probe.json"


def crop(rgb: np.ndarray, box, pad: float = 0.1) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = pad * (x2 - x1), pad * (y2 - y1)
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
    return rgb[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]


class Embedder:
    def __init__(self, device: str = "mps"):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.pre = open_clip.create_model_and_transforms(EMBEDDER)
        self.model = self.model.to(device).eval()
        self.device = device

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        from PIL import Image
        if not crops:
            return np.zeros((0, self.model.visual.output_dim), np.float32)
        x = self.torch.stack([self.pre(Image.fromarray(c)) for c in crops]).to(self.device)
        with self.torch.no_grad():
            e = self.model.encode_image(x)
            e = e / e.norm(dim=-1, keepdim=True)
        return e.float().cpu().numpy()


class HerringClassifier:
    def __init__(self, embedder: Embedder, coef: np.ndarray, intercept: float, meta: dict):
        self.embed, self.coef, self.intercept, self.meta = embedder, coef, intercept, meta

    @classmethod
    def load_if_trained(cls, device: str = "mps"):
        if not PROBE_PATH.exists():
            return None
        d = json.loads(PROBE_PATH.read_text())
        return cls(Embedder(device), np.array(d["coef"], np.float32), float(d["intercept"]), d)

    def herring_prob(self, rgb: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        e = self.embed([crop(rgb, b) for b in boxes_xyxy])
        return 1 / (1 + np.exp(-(e @ self.coef + self.intercept)))
