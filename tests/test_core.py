"""Fast CPU tests for the leakage-safe split and the box matching used in evaluation."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_temporal_cut_no_overlap_and_gap():
    cut = _load("03_make_splits").temporal_cut
    items = list(range(100))
    tr, va, te = cut(items, [0.7, 0.15, 0.15], gap=10)
    assert set(tr).isdisjoint(va) and set(va).isdisjoint(te)
    assert va[0] - tr[-1] == 11 and te[0] - va[-1] == 11   # 10 frames dropped between blocks
    assert te[-1] == 99                                     # test block runs to the end
    assert max(tr) < min(va) < min(te)                      # strictly ordered in time


def test_yolo_label_roundtrip(tmp_path):
    from fishpipe import read_yolo_labels, write_yolo_labels
    boxes = np.array([[10, 20, 110, 70], [200, 50, 260, 150]], dtype=np.float32)
    f = tmp_path / "a.txt"
    write_yolo_labels(f, boxes, 640, 480)
    np.testing.assert_allclose(read_yolo_labels(f, 640, 480), boxes, atol=0.01)


def test_match_counts():
    match = _load("06_evaluate").match_counts
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    pred = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    # first pred matches gt0, second is a duplicate of gt0 (FP), third is FP; gt1 missed
    assert match(pred, gt, 0.5) == (1, 2, 1)
    assert match(pred[:0], gt, 0.5) == (0, 0, 2)
    assert match(pred, gt[:0], 0.5) == (0, 3, 0)


def test_drop_group_boxes():
    from fishpipe import drop_group_boxes
    fish = [[10, 10, 30, 20], [40, 10, 60, 20], [10, 40, 30, 50]]
    school = [[5, 5, 65, 55]]                    # encloses all three fish
    keep = drop_group_boxes(np.array(fish + school, dtype=np.float32))
    assert keep.tolist() == [True, True, True, False]
    # two overlapping fish, no enclosing box -> nothing dropped
    assert drop_group_boxes(np.array([[0, 0, 10, 10], [5, 5, 15, 15], [30, 30, 40, 40]], np.float32)).all()
