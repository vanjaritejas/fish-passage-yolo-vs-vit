"""Step 11: train the herring / non-herring classifier from labelled tracks.

Embeds every crop with BioCLIP 2 (ViT-L/14), fits a logistic-regression probe,
and reports grouped cross-validation (crops of one fish never sit in both the
train and the test fold) plus leave-one-video-out results.

  python scripts/11_train_species.py            # reads data/crops/herring_labels.json
Writes models/herring_probe.json and results/species/metrics.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import p, pick_device, seed_everything  # noqa: E402
from fishpipe.species import EMBEDDER, PROBE_PATH, Embedder  # noqa: E402


def scores(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1_herring": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob) if len(set(y)) == 2 else None, "n": int(len(y))}


def main():
    seed_everything(42)
    root = p("data/crops")
    labels = json.loads((root / "herring_labels.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    files, y, groups, vids = [], [], [], []
    for key, lab in labels.items():
        if lab not in ("herring", "non_herring"):
            continue
        v, t = key.split(":")
        for e in manifest.get(v, {}).get(t, []):
            files.append(e["file"]); y.append(int(lab == "herring")); groups.append(key); vids.append(v)
    y, groups, vids = np.array(y), np.array(groups), np.array(vids)
    n_h, n_n = int(y.sum()), int((1 - y).sum())
    print(f"{len(files)} crops from {len(set(groups))} fish: {n_h} herring / {n_n} non-herring crops")
    if min(n_h, n_n) < 10:
        raise SystemExit("need at least ~10 crops of each class (more is better) - label more fish")

    emb = Embedder(pick_device("mps"))
    X = np.concatenate([emb([cv2.imread(str(root / f))[..., ::-1].copy() for f in files[i:i + 32]])
                        for i in range(0, len(files), 32)])

    def clf():
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)

    # grouped 5-fold CV (by fish)
    oof = np.zeros(len(y))
    k = min(5, len(set(groups[y == 1])), len(set(groups[y == 0])))
    for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42).split(X, y, groups):
        oof[te] = clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    # fish-level (average crops of each track)
    g_ids = sorted(set(groups))
    g_y = np.array([y[groups == g][0] for g in g_ids]); g_p = np.array([oof[groups == g].mean() for g in g_ids])
    res = {"embedder": EMBEDDER, "crops": len(y), "fish": len(g_ids), "herring_fish": int(g_y.sum()),
           "non_herring_fish": int((1 - g_y).sum()),
           "cv_crop_level": scores(y, oof), "cv_fish_level": scores(g_y, g_p), "leave_one_video_out": {}}
    for v in sorted(set(vids)):
        tr, te = vids != v, vids == v
        if len(set(y[tr])) < 2:
            continue
        pv = clf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        res["leave_one_video_out"][v] = scores(y[te], pv)

    final = clf().fit(X, y)
    PROBE_PATH.parent.mkdir(exist_ok=True)
    PROBE_PATH.write_text(json.dumps({"embedder": EMBEDDER, "coef": final.coef_[0].tolist(),
                                      "intercept": float(final.intercept_[0]), "trained_on": res["fish"]}))
    out = p("results/species"); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
