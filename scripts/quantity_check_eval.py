"""Quantity check, before and after, on the saved predictions (CPU, no model).

    python scripts/quantity_check_eval.py            # -> results/quantity_check.json

v1 = exact value match (sessions 6), v2 = values compared with their bound, scale and precision.
v2 was first written after reading v1's failures on VitaminC test pairs, then refined on the
VitaminC DEV pairs only (session 6b): bare numbers (dates, titles) are skipped, counted nouns
share one unit, a lower bound accepts any larger value. It was frozen before being scored once
on the test pairs, SciFact test and the hand-checked Climate-FEVER edits.

For each set: share of correct claims still SUPPORTED (originals) and share of edited claims
no longer SUPPORTED (edits caught), for the fine-tuned verifier alone, with v1, with v2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from claimguard.guards import quantity_problem, quantity_problem_v1  # noqa: E402
from claimguard.stats import bootstrap_ci  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402

RES = Path("results")
CHECKS = {"none": None, "v1": quantity_problem_v1, "v2": quantity_problem}


def score(rows: list[dict], system: str = "finetuned") -> dict:
    """Originals kept and edits caught, with each version of the check."""
    out = {}
    for name, check in CHECKS.items():
        orig, edit = [], []
        for r in rows:
            pred = r[system]
            if check and pred == "SUPPORTED" and check(r["claim"], [r["evidence"]]):
                pred = "UNCERTAIN"
            (orig if r["expected"] == "SUPPORTED" else edit).append(pred == "SUPPORTED")
        out[name] = {
            "originals_supported": float(np.mean(orig)) if orig else None,
            "edits_caught": bootstrap_ci(lambda a: float(a.mean()), 1 - np.array(edit, float)) if edit else None,
            "n_originals": len(orig),
            "n_edits": len(edit),
        }
    return out


def climate_checked() -> list[dict] | None:
    """Climate-FEVER rows kept after my hand check (None if the sheet is not filled)."""
    from openpyxl import load_workbook

    ws = load_workbook(RES / "contrast_v2_review.xlsx").active
    head = [c.value for c in ws[1]]
    review = {r[0]: dict(zip(head, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
    yes = lambda v: str(v or "").strip().lower() in ("yes", "y", "oui")  # noqa: E731
    if not any(r[head[6]] for r in review.values()):
        return None
    valid_pairs = {r["pair"] for r in review.values() if r["kind"] == "original" and yes(r[head[6]])}
    rows = []
    for p in read_jsonl(RES / "contrast_v2_climate.jsonl"):
        if p["pair"] not in valid_pairs:
            continue
        if p["kind"] != "original" and not yes(review.get(p["id"], {}).get(head[7])):
            continue
        rows.append(p)
    return rows


def main() -> None:
    out = {"note": " ".join(__doc__.split("\n\n")[2].split())}
    for name, path in (
        ("vitaminc_dev", "contrast_v2_vitaminc_dev.jsonl"),
        ("vitaminc_test", "contrast_v2_vitaminc.jsonl"),
    ):
        if (RES / path).exists():
            out[name] = score(read_jsonl(RES / path))
    rows = climate_checked()
    out["climate_checked"] = score(rows) if rows else "hand check not done yet"
    re_ = json.loads((RES / "reanalysis.json").read_text())
    out["scifact_test_v2"] = re_["checks_on_test"]["quantity_check"]
    save_json(RES / "quantity_check.json", out)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
