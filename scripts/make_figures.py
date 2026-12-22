"""Figures of the report, made from the JSON results.

    python scripts/make_figures.py --results results

Creates (when the needed file exists) in results/figures/:
- reliability.png    reliability diagram before / after temperature scaling
- risk_coverage.png  risk-coverage curve (abstention)
- ablation_k.png     macro-F1 against the number of evidence passages
- confusion.png      confusion matrix of the main system
- errors.png         error categories (from the annotated CSV)
- session7.png       after the hand-in: official SciFact metrics next to the papers, and the seeds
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


# official SciFact dev set, open setting, as reported by Li, Burns & Peng (2021), Table 4
PUBLISHED = {
    "VeriSci": (0.521, 0.500, 0.431),
    "ParagraphJoint\n(SciFact only)": (0.597, 0.553, 0.502),
    "ParagraphJoint\n(full model)": (0.651, 0.599, 0.552),
}


def fig_session7(s7: dict, out: Path) -> None:
    """Left: official SciFact metrics of ClaimGuard next to published systems.
    Right: macro-F1 of each seed, verifier of the report vs the session-7 recipe."""
    ev = s7["evaluate"]
    names = ["abstract_label_only", "abstract_label_rationale", "sentence_selection_label"]

    def three(m: dict) -> tuple:
        return tuple(m[n]["f1"] for n in names)

    rows = dict(PUBLISHED)
    rows["ClaimGuard\n(report)"] = three(ev["report_main_system"]["official_scifact"])
    rows["ClaimGuard\n(session 7)"] = three(s7["rationale"]["test_after"])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [2.3, 1]})
    x = np.arange(len(rows))
    width = 0.26
    labels = ["abstract, label", "abstract, label + rationale", "sentence, selection + label"]
    for j, (label, color) in enumerate(zip(labels, (BLUE, "#7fa7d6", ORANGE))):
        vals = [v[j] for v in rows.values()]
        bars = ax.bar(x + (j - 1) * width, vals, width, color=color, label=label)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(rows.keys(), fontsize=8)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("F1 (official SciFact metrics)")
    ax.set_title("Same 300 claims (official dev set), open setting", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)

    seed_files = sorted(out.parent.glob("pipeline_seed*.json"))   # the 3 seeds of the report (0.693 +- 0.012)
    old = [load_json(f)["main"]["macro_f1"]["value"] for f in seed_files]
    new = [v["test_macro_f1"]["value"] for v in ev["new_verifier_per_seed"].values()]
    for i, (vals, color) in enumerate(((old, GREY), (new, BLUE))):
        ax2.scatter([i] * len(vals), vals, color=color, s=28, zorder=3)
        ax2.hlines(np.mean(vals), i - 0.2, i + 0.2, color=color, linewidth=2)
        ax2.text(i + 0.24, np.mean(vals), f"{np.mean(vals):.3f}", va="center", fontsize=8)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["report\n(3 seeds)", "session 7\n(5 seeds)"], fontsize=8)
    ax2.set_xlim(-0.5, 1.7)
    ax2.set_ylim(0.66, 0.74)
    ax2.set_ylabel("test macro-F1")
    ax2.set_title("One dot per seed", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, out / "session7.png")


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
    s7 = res / "session7.json"
    if s7.exists() and "rationale" in load_json(s7) and "evaluate" in load_json(s7):
        fig_session7(load_json(s7), out)
    if (res / "pipeline.json").exists():
        fig_pipeline(load_json(res / "pipeline.json"), out)
    if (res / "errors_two_axis.json").exists():  # written by scripts/annotation_kit.py tables
        fig_errors(load_json(res / "errors_two_axis.json"), out)


if __name__ == "__main__":
    main()
