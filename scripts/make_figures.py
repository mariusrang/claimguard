"""Figures of the report, made from the JSON results.

    python scripts/make_figures.py --results results

Creates (when the needed file exists) in results/figures/:
- reliability.png    reliability diagram before / after temperature scaling
- risk_coverage.png  risk-coverage curve (abstention)
- ablation_k.png     macro-F1 against the number of evidence passages
- confusion.png      confusion matrix of the main system
- errors.png         error categories (from the annotated CSV)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed (Colab / CI)
import matplotlib.pyplot as plt
import numpy as np

from claimguard import LABELS
from claimguard.utils import load_json

BLUE, ORANGE, GREY = "#2a6fbb", "#e07b39", "#888888"


def save(fig, path: Path) -> None:
    """Save a figure as PNG in results/figures/."""
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def fig_calibration(calib: dict, out: Path) -> None:
    """Reliability diagram and risk-coverage curve, before and after temperature scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, name in zip(axes, ("before", "after")):
        bins = calib[name]["reliability_bins"]
        ax.plot([0, 1], [0, 1], "--", color=GREY, linewidth=1, label="perfect calibration")
        ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", color=BLUE, label="model")
        ax.set_title(f"{name} temperature scaling (ECE = {calib[name]['ece']:.3f})", fontsize=10)
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, out / "reliability.png")

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for name, color in (("before", GREY), ("after", BLUE)):
        curve = calib[name]["risk_coverage"]
        ax.plot(curve["coverage"], curve["risk"], color=color, label=f"{name} (AURC = {calib[name]['aurc']:.3f})")
    ax.set_xlabel("coverage (share of claims answered)")
    ax.set_ylabel("risk (error rate on answered claims)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out / "risk_coverage.png")


def fig_pipeline(pipe: dict, out: Path) -> None:
    """Architecture of the pipeline."""
    rows = pipe["A3_number_of_evidence"]
    ks = [m["k"] for m in rows]
    f1 = np.array([m["macro_f1"]["value"] for m in rows])
    low = np.array([m["macro_f1"]["low"] for m in rows])
    high = np.array([m["macro_f1"]["high"] for m in rows])
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.errorbar(ks, f1, yerr=[f1 - low, high - f1], fmt="o-", color=BLUE, capsize=3)
    ax.set_xticks(ks)
    ax.set_xlabel("number of evidence passages (k)")
    ax.set_ylabel("macro-F1 (95% CI)")
    save(fig, out / "ablation_k.png")

    cm = np.array(pipe["main"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    save(fig, out / "confusion.png")


def fig_errors(two_axis: dict, out: Path) -> None:
    """Error analysis: stage x phenomenon counts as a heat map (results/errors_two_axis.json)."""
    stages = list(two_axis["cross"])
    phenomena = list(next(iter(two_axis["cross"].values())))
    grid = np.array([[two_axis["cross"][s][p] for p in phenomena] for s in stages])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(grid, cmap="Blues")
    for i in range(len(stages)):
        for j in range(len(phenomena)):
            ax.text(
                j,
                i,
                int(grid[i, j]),
                ha="center",
                va="center",
                fontsize=10,
                color="white" if grid[i, j] > grid.max() / 2 else "black",
            )
    ax.set_xticks(
        range(len(phenomena)),
        [p.split("_", 1)[1].replace("_", " ") for p in phenomena],
        rotation=25,
        ha="right",
        fontsize=10,
    )
    ax.set_yticks(range(len(stages)), [s.split("_", 1)[1].replace("_", " ") for s in stages], fontsize=10)
    ax.set_title(f"{two_axis['n']} errors: where the pipeline failed x what made the claim hard", fontsize=11)
    save(fig, out / "errors.png")


def main() -> None:
    """Draw every figure of the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    res = Path(args.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if (res / "calibration.json").exists():
        fig_calibration(load_json(res / "calibration.json"), out)
    if (res / "pipeline.json").exists():
        fig_pipeline(load_json(res / "pipeline.json"), out)
    if (res / "errors_two_axis.json").exists():  # written by scripts/annotation_kit.py tables
        fig_errors(load_json(res / "errors_two_axis.json"), out)


if __name__ == "__main__":
    main()
