"""Blind human review of the French bank set (60 claims), then agreement with the stored labels.

    python scripts/french_review.py kit     # writes results/annotation/french_review.xlsx
    (fill the column "my_label" by hand, without looking at the jsonl file, then save)
    python scripts/french_review.py score   # reads it back -> results/french_review.json

Why: the documents and claims were drafted with an AI assistant and only reviewed with it, so
the labels of this set were never checked by a human on their own. The kit shows each document
and claim in a random order and hides the label. The score compares my labels with the stored
ones (Cohen's kappa) and lists every disagreement, to fix in fr_bank_claims.jsonl by hand.
If someone else fills the sheet, it is a real second annotator (better than me).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from claimguard.metrics import cohen_kappa  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402

DATA = Path("data/french_bank/fr_bank_claims.jsonl")
SHEET = Path("results/annotation/french_review.xlsx")
KEY = Path("results/annotation/french_review_key.json")   # item -> id (the ids end with -s / -r / -n: they give the label away)
OUT = Path("results/french_review.json")
LABELS = ("SUPPORTED", "REFUTED", "NEI")


def cmd_kit() -> None:
    """Shuffled sheet with the label hidden, plus a short guide on the first sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    rows = read_jsonl(DATA)
    random.Random(2026).shuffle(rows)

    wb = Workbook()
    guide = wb.active
    guide.title = "how to"
    for line in [
        "Read the document, then the claim. Use ONLY the document, not what you know about banks.",
        "SUPPORTED = the document says it. REFUTED = the document says something incompatible.",
        "NEI = the document does not say it (even if it is true in real life).",
        "Fill my_label with the drop-down list. Write a comment if the claim or the document is unclear,",
        "or if the French sounds unnatural. Do not open fr_bank_claims.jsonl while doing it.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 110

    ws = wb.create_sheet("claims")
    ws.append(["item", "document", "claim", "my_label", "comment"])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    key = {}
    for n, r in enumerate(rows, start=1):
        key[f"q{n:02d}"] = r["id"]
        ws.append([f"q{n:02d}", r["document"], r["claim"], "", ""])
    save_json(KEY, key)

    check = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    ws.add_data_validation(check)
    check.add(f"D2:D{len(rows) + 1}")
    for col, width in zip("ABCDE", (10, 70, 45, 14, 40)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    SHEET.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SHEET)
    print(f"{SHEET} written ({len(rows)} claims, labels hidden). Fill 'my_label', then run: score")


def cmd_score() -> None:
    """Agreement between the filled sheet and the stored labels, and the list of disagreements."""
    import json

    from openpyxl import load_workbook

    stored = {r["id"]: r for r in read_jsonl(DATA)}
    key = json.loads(KEY.read_text())
    ws = load_workbook(SHEET)["claims"]
    mine = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] and row[3]:
            mine[key[str(row[0])]] = (str(row[3]).strip().upper(), row[4] or "")

    ids = sorted(mine)
    if not ids:
        raise SystemExit("no label found in the sheet: fill the column my_label first")

    a = [stored[i]["label"] for i in ids]
    b = [mine[i][0] for i in ids]
    disagreements = [
        {"id": i, "stored": stored[i]["label"], "mine": mine[i][0], "comment": mine[i][1], "claim": stored[i]["claim"]}
        for i in ids
        if stored[i]["label"] != mine[i][0]
    ]
    result = {
        "n_reviewed": len(ids),
        "n_total": len(stored),
        "agreement": sum(x == y for x, y in zip(a, b)) / len(ids),
        "cohen_kappa": cohen_kappa(a, b),
        "disagreements": disagreements,
        "comments": {i: mine[i][1] for i in ids if mine[i][1]},
    }
    save_json(OUT, result)
    print(f"{len(ids)} claims reviewed: agreement {result['agreement']:.2f}, kappa {result['cohen_kappa']:.2f}, "
          f"{len(disagreements)} disagreements -> {OUT}")
    for d in disagreements:
        print(f"  {d['id']}: stored {d['stored']}, me {d['mine']} | {d['claim']}")


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["kit", "score"])
    args = parser.parse_args()
    cmd_kit() if args.command == "kit" else cmd_score()


if __name__ == "__main__":
    main()
