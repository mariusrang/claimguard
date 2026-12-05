"""Hand check of the rule-made negation and direction edits (Section 3.4).

The 105 edits (64 negations, 41 antonyms) were made by rules and never read by a person. This
script writes a sheet to fill by hand, then scores the verifiers on the edits judged valid only:

    python scripts/negation_review.py sheet   # -> results/negation_review.xlsx
    python scripts/negation_review.py score   # -> results/negation_review.json

In the sheet, column "valid" takes "yes" when the edited claim says the opposite of the original
claim (so the evidence that supports the original cannot support the edit), and "no" otherwise
(ungrammatical, same meaning, or a change that the evidence could still support).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from claimguard.utils import read_jsonl, save_json  # noqa: E402

SHEET = ROOT / "results/negation_review.xlsx"
KINDS = ("negation", "antonym")
SYSTEMS = {
    "fine_tuned": ROOT / "results/predictions_given_contrast.jsonl",
    "zero_shot": ROOT / "results/predictions_given_contrast_zeroshot.jsonl",
}


def edits(path: Path) -> list[dict]:
    return [r for r in read_jsonl(path) if r["perturbation"] in KINDS]


def cmd_sheet(_args) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "edits"
    head = ["row", "claim_id", "kind", "original_claim", "edited_claim", "valid", "note"]
    ws.append(head)
    for n, r in enumerate(edits(SYSTEMS["fine_tuned"]), start=1):
        ws.append([n, r["claim_id"], r["perturbation"], r["original_claim"], r["claim"], None, None])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for col, width in zip("ABCDEFG", (5, 14, 10, 60, 60, 8, 40)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:F{ws.max_row}")
    guide = wb.create_sheet("guide")
    for line in (
        "valid = yes: the edited claim says the opposite of the original claim.",
        "valid = no: ungrammatical, same meaning, or the original evidence could still support it.",
        "Do not look at the model predictions: they are not in this sheet on purpose.",
    ):
        guide.append([line])
    wb.save(SHEET)
    print(f"wrote {SHEET} ({ws.max_row - 1} edits)")


def cmd_score(_args) -> None:
    from openpyxl import load_workbook

    ws = load_workbook(SHEET)["edits"]
    verdict = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        value = str(row[5] or "").strip().lower()
        if value not in ("yes", "no"):
            raise SystemExit(f"row {row[0]}: 'valid' must be yes or no")
        verdict[str(row[1])] = value == "yes"
    out = {"n_edits": len(verdict), "n_valid": sum(verdict.values()), "by_kind": {}}
    for kind in KINDS:
        entry = {}
        for name, path in SYSTEMS.items():
            rows = [r for r in edits(path) if r["perturbation"] == kind]
            valid = [r for r in rows if verdict.get(str(r["claim_id"]))]
            entry[name] = {
                "all_edits_flagged": sum(r["pred"] != "SUPPORTED" for r in rows) / len(rows),
                "valid_edits": len(valid),
                "valid_edits_flagged": (sum(r["pred"] != "SUPPORTED" for r in valid) / len(valid)) if valid else None,
            }
        out["by_kind"][kind] = entry
    save_json(ROOT / "results/negation_review.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sheet").set_defaults(func=cmd_sheet)
    sub.add_parser("score").set_defaults(func=cmd_score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
