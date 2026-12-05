"""Does an abstention threshold chosen on a small in-domain sample transfer? (RQ2 follow-up)

The dev threshold (0.5) does not transfer to test, because dev is easier than test. A
deployment would instead label a small sample of its own claims and pick the threshold there.
This script simulates that on the saved SciFact test predictions, without new inference:

    python scripts/abstention_transfer.py

For n in (50, 100, 150) labelled claims, it draws n test claims at random (1000 times), picks
the lowest threshold whose alert precision reaches the target on those n claims, and measures
coverage, alert precision and alert recall on the OTHER test claims. The threshold is never
read on the claims it is scored on. Output: results/abstention_transfer.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import evaluate as ev  # noqa: E402

from claimguard.calibrate import alert_metrics  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402

GRID = [round(float(t), 2) for t in np.arange(0.40, 0.96, 0.05)]
TARGET = 0.9  # same target alert precision as the dev choice (configs/config.yaml)
REPEATS = 1000


def pick_threshold(pred: np.ndarray, gold: np.ndarray, conf: np.ndarray, target: float) -> float | None:
    """Lowest threshold of the grid whose alert precision reaches the target (None if none does)."""
    for t in GRID:
        m = alert_metrics(pred, gold, conf, t)
        if m["n_alerts"] >= 5 and m["alert_precision"] >= target:
            return t
    return None


def simulate(s: dict, n_calib: int, rng: np.random.Generator) -> dict:
    n = len(s["gold"])
    rows = []
    for _ in range(REPEATS):
        idx = rng.permutation(n)
        cal, held = idx[:n_calib], idx[n_calib:]
        t = pick_threshold(s["pred"][cal], s["gold"][cal], s["conf"][cal], TARGET)
        if t is None:
            rows.append({"found": False})
            continue
        m = alert_metrics(s["pred"][held], s["gold"][held], s["conf"][held], t)
        rows.append(
            {
                "found": True,
                "threshold": t,
                "coverage": float((s["conf"][held] >= t).mean()),
                "alert_precision": m["alert_precision"],
                "alert_recall": m["alert_recall"],
                "target_met": m["alert_precision"] >= TARGET,
            }
        )
    ok = [r for r in rows if r["found"]]

    def q(key: str) -> list[float]:
        v = np.array([r[key] for r in ok], dtype=float)
        return [float(np.percentile(v, 5)), float(np.median(v)), float(np.percentile(v, 95))]

    return {
        "n_labelled": n_calib,
        "share_threshold_found": len(ok) / REPEATS,
        "share_target_met_on_held_out": float(np.mean([r["target_met"] for r in ok])) if ok else 0.0,
        "threshold_p5_median_p95": q("threshold") if ok else None,
        "coverage_p5_median_p95": q("coverage") if ok else None,
        "alert_precision_p5_median_p95": q("alert_precision") if ok else None,
        "alert_recall_p5_median_p95": q("alert_recall") if ok else None,
    }


def main() -> None:
    calib = json.loads((ROOT / "results/calibration.json").read_text(encoding="utf-8"))
    k = calib["chosen_on_dev"]["top_k"]
    strategy = calib["chosen_on_dev"]["aggregation"]
    temperature = calib["temperature"]
    records = read_jsonl(ROOT / "results/predictions.jsonl")
    s = ev.score(records, k, strategy, temperature)
    rng = np.random.default_rng(13)
    dev_t = calib["threshold"]
    dev = alert_metrics(s["pred"], s["gold"], s["conf"], dev_t)
    out = {
        "protocol": (
            f"Saved SciFact test predictions (k={k}, {strategy}, T={temperature:.2f}). For each size n, "
            f"{REPEATS} random draws of n labelled test claims; on them, the lowest threshold of "
            f"{GRID[0]}..{GRID[-1]} (step 0.05) with alert precision >= {TARGET} and at least 5 alerts; "
            "scored on the remaining test claims only."
        ),
        "dev_threshold_on_all_test": {
            "threshold": dev_t,
            "coverage": float((s["conf"] >= dev_t).mean()),
            "alert_precision": dev["alert_precision"],
            "alert_recall": dev["alert_recall"],
        },
        "in_domain_sample": [simulate(s, n, rng) for n in (50, 100, 150)],
    }
    save_json(ROOT / "results/abstention_transfer.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
