"""Shared helpers for the fish-passage YOLO vs ViT pipeline."""
from pathlib import Path
import random

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "configs" / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def p(rel: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    rel = Path(rel)
    return rel if rel.is_absolute() else ROOT / rel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def pick_device(pref: str = "mps") -> str:
    import torch
    if pref == "cuda" and torch.cuda.is_available():
        return "cuda"
    if pref in ("mps", "cuda") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def read_yolo_labels(txt: Path, w: int, h: int) -> np.ndarray:
    """YOLO txt -> Nx4 xyxy pixel boxes."""
    txt = Path(txt)
    if not txt.exists():
        return np.zeros((0, 4), dtype=np.float32)
    rows = [l.split() for l in txt.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4), dtype=np.float32)
    a = np.array(rows, dtype=np.float32)[:, 1:5]
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def write_yolo_labels(txt: Path, boxes_xyxy: np.ndarray, w: int, h: int, cls: int = 0) -> None:
    txt.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for x1, y1, x2, y2 in boxes_xyxy:
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    txt.write_text("\n".join(lines) + ("\n" if lines else ""))


def drop_group_boxes(boxes: np.ndarray, ioa_thr: float = 0.85, min_children: int = 2) -> np.ndarray:
    """Remove 'group' boxes: a box that mostly contains >= min_children smaller boxes.

    Zero-shot detectors sometimes draw one box around a whole school of fish in
    addition to the individual fish. Returns a boolean keep-mask.
    """
    n = len(boxes)
    keep = np.ones(n, dtype=bool)
    if n < 3:
        return keep
    b = np.asarray(boxes, dtype=np.float32)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix1 = np.maximum(b[:, None, 0], b[None, :, 0]); iy1 = np.maximum(b[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(b[:, None, 2], b[None, :, 2]); iy2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ioa = inter / np.maximum(area[None, :], 1e-9)          # [i, j]: share of box j inside box i
    smaller = area[None, :] < 0.6 * area[:, None]
    inside = (ioa > ioa_thr) & smaller
    np.fill_diagonal(inside, False)
    keep[inside.sum(1) >= min_children] = False
    return keep
