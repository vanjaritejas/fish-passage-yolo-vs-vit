"""Step 8: collect results/*/metrics.json into results/COMPARISON.md + results/comparison.png."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fishpipe import p  # noqa: E402

MODELS = {"yolo": ("YOLO11s (CNN)", "#257de0"), "rfdetr": ("RF-DETR-S (ViT)", "#f47230")}
EXP_ORDER = ["temporal", "cross_2to1", "cross_1to2"]
EXP_LABEL = {"temporal": "Temporal split\n(both videos)", "cross_2to1": "Train vid 2\n→ test vid 1",
             "cross_1to2": "Train vid 1\n→ test vid 2"}
PANELS = [("mAP50", "mAP@50", "{:.3f}"), ("mAP50_95", "mAP@50:95", "{:.3f}"),
          ("f1_best", "Best F1 (threshold swept)", "{:.3f}"), ("fps", "Speed (FPS, Apple M5)", "{:.0f}")]
TEXT, GRID = "#1f1f1f", "#e6e6e6"


def main():
    res = {}
    for exp in EXP_ORDER:
        f = p("results") / exp / "metrics.json"
        if f.exists():
            res[exp] = json.loads(f.read_text())
    if not res:
        raise SystemExit("no results/*/metrics.json yet")
    exps = [e for e in EXP_ORDER if e in res]

    # ---------- markdown table ----------
    cols = ["mAP50", "mAP50_95", "precision", "recall", "f1", "f1_best", "conf_best", "count_MAE", "latency_ms", "fps", "params_M", "weights_MB"]
    lines = ["# YOLO vs Vision Transformer (RF-DETR) — results", "",
             "All numbers are produced by `scripts/06_evaluate.py` with one shared protocol "
             "(pycocotools mAP, IoU 0.5 matching at conf 0.25, batch-1 latency incl. pre/post-processing).", ""]
    for exp in exps:
        r = res[exp]
        any_r = next(iter(r.values()))
        lines += [f"## {EXP_LABEL[exp].replace(chr(10), ' ')}",
                  f"Test set: {any_r['test_images']} frames, {any_r['test_boxes']} labelled fish.", "",
                  "| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for k in MODELS:
            if k in r:
                lines.append(f"| {MODELS[k][0]} | " + " | ".join(
                    f"{r[k][c]:.3f}" if isinstance(r[k][c], float) else str(r[k][c]) for c in cols) + " |")
        lines.append("")
    (p("results") / "COMPARISON.md").write_text("\n".join(lines))

    # ---------- chart: small multiples, one metric per panel ----------
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.2 * len(PANELS), 4.2))
    x = np.arange(len(exps)); bw = 0.36
    for ax, (key, title, fmt) in zip(axes, PANELS):
        for i, k in enumerate(MODELS):
            vals = [res[e][k][key] if k in res[e] else np.nan for e in exps]
            xs = x + (i - 0.5) * (bw + 0.02)  # small surface gap between adjacent bars
            ax.bar(xs, vals, bw, color=MODELS[k][1], label=MODELS[k][0], zorder=3)
            for xx, v in zip(xs, vals):
                if not np.isnan(v):
                    ax.text(xx, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=11, loc="left", color=TEXT)
        ax.set_xticks(x, [EXP_LABEL[e] for e in exps], fontsize=8)
        ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if key != "fps":
            ax.set_ylim(0, 1.08)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22), ncol=2)
    fig.tight_layout()
    fig.savefig(p("results") / "comparison.png", dpi=150, bbox_inches="tight")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
