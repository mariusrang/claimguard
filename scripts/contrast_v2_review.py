"""Hand check of the rule-edited numeric contrast set (Climate-FEVER part of contrast v2).

    python scripts/contrast_v2_review.py sheet   # -> results/contrast_v2_review.xlsx (to fill by hand)
    python scripts/contrast_v2_review.py score   # after the check + session 6: scores on the valid rows only

For each row of the sheet I read the evidence and answer two questions:
  original_supported  yes/no   does the evidence really support the ORIGINAL claim?
  edit_breaks_support yes/no   after the edit, is the claim really NOT supported any more?
A pair is kept only if both answers are "yes" (for the edit rows). The rules cannot know
that, for example, "more than 1 degree" stays true when the source says 1.5 degrees.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from claimguard.contrast import build_numeric_contrast  # noqa: E402
from claimguard.stats import bootstrap_ci  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402

SHEET = Path("results/contrast_v2_review.xlsx")


def cmd_sheet() -> None:
    """Write the sheet of rule-made edits to check by hand."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from session6 import climate_pairs

    rows = build_numeric_contrast(climate_pairs(), seed=13)
    wb = Workbook()
    ws = wb.active
    ws.title = "check"
    head = [
        "id",
        "pair",
        "kind",
        "changed",
        "evidence",
        "claim",
        "original_supported (yes/no)",
        "edit_breaks_support (yes/no)",
        "comment",
    ]
    ws.append(head)
    for r in rows:
        ws.append([r["id"], r["pair"], r["kind"], r["changed"], r["evidence"], r["claim"], "", "", ""])
    for col, width in zip("ABCDEFGHI", (16, 10, 9, 18, 70, 55, 14, 14, 30)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    SHEET.parent.mkdir(exist_ok=True)
    wb.save(SHEET)
    print(f"{len(rows)} rows ({len({r['pair'] for r in rows})} pairs) -> {SHEET}")


def cmd_score() -> None:
    """Score the systems on the rows kept after the hand check."""
    from openpyxl import load_workbook

    ws = load_workbook(SHEET).active
    head = [c.value for c in ws[1]]
    review = {r[0]: dict(zip(head, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}
    yes = lambda v: str(v or "").strip().lower() in ("yes", "y", "oui", "o")  # noqa: E731
    filled = [r for r in review.values() if r[head[6]] or r[head[7]]]
    if not filled:
        raise SystemExit("The sheet is not filled yet.")
    valid_pairs = {r["pair"] for r in review.values() if r["kind"] == "original" and yes(r[head[6]])}
    preds = read_jsonl("results/contrast_v2_climate.jsonl")
    systems = [k for k in ("finetuned", "zeroshot", "lexical") if k in preds[0]]
    from session6 import guarded

    out = {"n_pairs_checked": len({r["pair"] for r in filled}), "n_pairs_valid": len(valid_pairs), "systems": {}}
    for system in systems:
        for use_guard in (False, True):
            orig_ok, edit_ok = [], []
            for p in preds:
                if p["pair"] not in valid_pairs:
                    continue
                pred = guarded(p[system], p["claim"], p["evidence"]) if use_guard else p[system]
                if p["kind"] == "original":
                    orig_ok.append(pred == "SUPPORTED")
                elif yes(review.get(p["id"], {}).get(head[7])):
                    edit_ok.append(pred != "SUPPORTED")
            out["systems"][system + ("+quantity_check" if use_guard else "")] = {
                "originals_supported": float(np.mean(orig_ok)) if orig_ok else None,
                "edits_not_supported": bootstrap_ci(lambda a: float(a.mean()), np.array(edit_ok, float))
                if edit_ok
                else None,
                "n_edits_valid": len(edit_ok),
            }
    save_json("results/contrast_v2_climate_checked.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sheet", "score"])
    {"sheet": cmd_sheet, "score": cmd_score}[parser.parse_args().command]()
