"""Error analysis, done again with the full context (second review, points 7-9 and 15).

    python scripts/annotation_kit.py export   # -> results/annotation/pass1.xlsx (+ pass2.xlsx, 30 rows)
    python scripts/annotation_kit.py kappa    # pass1 vs pass2 -> results/kappa.json
    python scripts/annotation_kit.py tables   # pass1 -> results/errors_two_axis.json + results/errors_table.md
    python scripts/annotation_kit.py export-b # pass2 rows without labels -> results/annotation/annotator_b.xlsx
    python scripts/annotation_kit.py kappa-b  # pass1 vs annotator B -> results/kappa_two_annotators.json

Why again. The first annotation was made on a CSV that showed ONE passage (the most decisive
one), not the three passages the verifier read, nor the gold sentences. Several labels were
therefore impossible ("wrong sentences" for claims whose gold sentences HAD been read).

What the sheet gives for each of the 110 errors (all 95 SciFact test errors, and the same 15
Climate-FEVER errors as before, drawn at random among its 604):
- the claim, the gold label, the prediction and its confidence;
- the k = 3 passages the verifier read: abstract id, title, which sentences, the text, and the
  verifier's probabilities for that passage alone; a flag when the passage is a gold abstract;
- the gold rationale sentences (with the abstract title), and a COMPUTED column saying
  whether the verifier read all / some / none of them (a fact, not a judgement);
- for Climate-FEVER: the 5 evidence sentences with their annotator labels.

Two axes, each label chosen by me from a closed list (definitions in the "guide" sheet):
- stage      : where the pipeline went wrong
- phenomenon : what in the claim / evidence made it hard
The second pass (30 rows drawn at random, other order, no first labels) was planned one week
after the first; it was done three days later (1 and 4 December 2026). `kappa` then gives
Cohen's kappa for each axis.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

from claimguard import LABELS  # noqa: E402
from claimguard.data import load_corpus  # noqa: E402
from claimguard.utils import read_jsonl, save_json, softmax  # noqa: E402

OUT = Path("results/annotation")
PASS2_SIZE, PASS2_SEED = 30, 2026

STAGES = {
    "S1_not_retrieved": "No gold abstract among the k passages read (retrieval / reranking failed).",
    "S2_sentences_missed": "A gold abstract was read, but none of its gold sentences (sentence selection failed).",
    "S3_verifier": "The verifier read gold sentences (all or some) and still gave the wrong label.",
    "S4_nei_distractor": "Gold is NEI: the claim has no evidence, the verifier read a related passage as support or "
    "contradiction.",
    "S5_label_questionable": "After reading everything, I think the gold label of the dataset is debatable.",
}
PHENOMENA = {
    "P1_quantity": "The decision depends on a number, a unit, a dose or a bound.",
    "P2_negation_direction": "Negation, or the direction of an effect (increase / decrease, more / less).",
    "P3_specificity": "The passage is about a related but different population, condition, drug or outcome "
    "(related but insufficient).",
    "P4_vocabulary": "Paraphrase or domain vocabulary: the same thing said with other words, acronyms.",
    "P5_several_sentences": "The decision needs two sentences together (or two passages).",
    "P6_causal_hedge": "Association vs causation, 'may' vs 'does', a hedge or a study design detail.",
    "P7_other": "None of the above (explain in the note).",
}
HEAD = [
    "row",
    "claim_id",
    "dataset",
    "claim",
    "gold",
    "pred",
    "confidence",
    "gold_sentences_read (computed)",
    "gold_sentences",
    "passage_1",
    "passage_2",
    "passage_3",
    "stage",
    "phenomenon",
    "note",
]


def _passage(e: dict, corpus, gold_docs, temp: float) -> str:
    """Text shown for one passage: abstract, title, sentences read and the verifier's probabilities."""
    p = softmax(np.array(e["logits"], dtype=float) / temp)
    doc = corpus.get(e["source"])
    title = doc.title if doc else ""
    flag = "  [GOLD ABSTRACT]" if e["source"] in gold_docs else ""
    probs = ", ".join(f"{LABELS[i]} {p[i]:.2f}" for i in range(3))
    return f"[{e['source']}] {title}{flag}\nsentences {e['sentence_ids']} | verifier: {probs}\n{e['text']}"


def scifact_rows() -> list[dict]:
    """The 95 SciFact test errors of the main system, with full context."""
    records = read_jsonl("results/predictions.jsonl")
    meta = json.loads(Path("results/pipeline.json").read_text())
    k, strategy, temp = meta["chosen_on_dev"]["top_k"], meta["chosen_on_dev"]["aggregation"], meta["temperature"]
    s = ev.score(records, k, strategy, temp)
    corpus = load_corpus("data/processed/scifact/corpus.jsonl")
    rows = []
    for r, pred, conf in zip(records, s["pred"], s["conf"]):
        if LABELS[pred] == r["gold"]:
            continue
        gold = {(d, i) for d, ids in r["gold_evidence"].items() for i in ids}
        read = {(e["source"], i) for e in r["evidence"][:k] for i in e["sentence_ids"]}
        if not gold:
            computed = "no gold evidence (gold is NEI)"
        elif gold <= read:
            computed = "ALL gold sentences read"
        elif gold & read:
            computed = f"SOME gold sentences read ({len(gold & read)}/{len(gold)})"
        elif {e["source"] for e in r["evidence"][:k]} & set(r["gold_evidence"]):
            computed = "gold abstract read, NO gold sentence"
        else:
            computed = "gold abstract NOT read"
        gold_text = "\n".join(
            f"[{d}] {corpus[d].title} - sentence {i}: {corpus[d].sentences[i]}"
            for d, ids in r["gold_evidence"].items()
            if d in corpus
            for i in ids
            if i < len(corpus[d].sentences)
        )
        passages = [_passage(e, corpus, set(r["gold_evidence"]), temp) for e in r["evidence"][:k]]
        rows.append(
            {
                "claim_id": r["claim_id"],
                "dataset": "SciFact",
                "claim": r["claim"],
                "gold": r["gold"],
                "pred": LABELS[pred],
                "confidence": round(float(conf), 3),
                "computed": computed,
                "gold_text": gold_text or "-",
                "passages": passages + [""] * (3 - len(passages)),
            }
        )
    return rows


def climate_rows() -> list[dict]:
    """The 15 Climate-FEVER errors of the first analysis, with their 5 evidence sentences."""
    raw = {}
    for line in Path("data/raw/climate_fever/climate-fever.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        raw[str(c["claim_id"])] = c
    # the same 15 Climate-FEVER errors as in the first analysis (drawn at random among 604)
    with open("results/errors_to_annotate_climate.csv", encoding="utf-8") as f:
        sampled = {row["claim_id"] for row in csv.DictReader(f)}
    rows = []
    for r in read_jsonl("results/predictions_given_climate.jsonl"):
        if r["pred"] == r["gold"] or f"cf-{r['claim_id']}" not in sampled:
            continue
        c = raw.get(str(r["claim_id"]))
        sentences = (
            "\n".join(f"[{e['evidence_label']}] {e['article']}: {e['evidence']}" for e in c["evidences"]) if c else ""
        )
        rows.append(
            {
                "claim_id": f"cf-{r['claim_id']}",
                "dataset": "Climate-FEVER",
                "claim": r["claim"],
                "gold": r["gold"],
                "pred": r["pred"],
                "confidence": r["confidence"],
                "computed": "given evidence (the 5 sentences below were all read)",
                "gold_text": sentences,
                "passages": [f"most decisive sentence for the verifier:\n{r['top_evidence']}", "", ""],
            }
        )
    return rows


def write_sheet(path: Path, rows: list[dict], title: str) -> None:
    """Excel sheet with drop-down lists for the two axes and a guide sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "errors"
    ws.append(HEAD)
    for n, r in enumerate(rows, start=1):
        ws.append(
            [
                n,
                r["claim_id"],
                r["dataset"],
                r["claim"],
                r["gold"],
                r["pred"],
                r["confidence"],
                r["computed"],
                r["gold_text"],
                *r["passages"],
                "",
                "",
                "",
            ]
        )
    widths = (5, 10, 11, 40, 9, 9, 8, 18, 55, 60, 60, 60, 20, 20, 35)
    for col, width in zip("ABCDEFGHIJKLMNO", widths):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "E2"
    for col, values in (("M", STAGES), ("N", PHENOMENA)):
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(rows) + 1}")
    guide = wb.create_sheet("guide")
    guide.append([title])
    guide.append(["Read the claim, the gold sentences and the 3 passages, then choose ONE stage and ONE phenomenon."])
    guide.append(
        [
            "Stage: the first step that went wrong. The 'computed' column is a fact: S2 is impossible when it "
            "says that all gold sentences were read."
        ]
    )
    guide.append([])
    for name, text in [*STAGES.items(), ("", ""), *PHENOMENA.items()]:
        guide.append([name, text])
    guide.column_dimensions["A"].width = 26
    guide.column_dimensions["B"].width = 110
    wb.save(path)


def cmd_export(_args) -> None:
    """Write pass1.xlsx (all errors) and pass2.xlsx (30 random rows)."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = scifact_rows() + climate_rows()
    print(f"{len(rows)} errors ({Counter(r['dataset'] for r in rows)})")
    write_sheet(OUT / "pass1.xlsx", rows, f"Pass 1 - exported {date.today()}")
    sample = random.Random(PASS2_SEED).sample(rows, PASS2_SIZE)  # other order, no first labels
    write_sheet(OUT / "pass2.xlsx", sample, "Pass 2 - do it at least 7 days after pass 1, without opening pass1.xlsx")
    print(f"-> {OUT / 'pass1.xlsx'} and {OUT / 'pass2.xlsx'} ({PASS2_SIZE} rows)")


def read_labels(path: Path) -> dict[str, dict]:
    """Rows of a filled sheet, by claim id."""
    from openpyxl import load_workbook

    ws = load_workbook(path).worksheets[0]
    head = [c.value for c in ws[1]]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        r = dict(zip(head, row))
        if r.get("claim_id") is not None:
            out[str(r["claim_id"])] = r
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa between two label lists."""
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(first: dict, second: dict, names: tuple[str, str]) -> dict:
    """Per-axis agreement and Cohen's kappa (bootstrap 95% interval) on the rows of `second`."""
    axes = {}
    for axis in ("stage", "phenomenon"):
        pairs = [
            (first[c][axis], second[c][axis]) for c in second if first.get(c, {}).get(axis) and second[c].get(axis)
        ]
        if not pairs:
            raise SystemExit(f"no '{axis}' label in both sheets yet")
        a, b = [x for x, _ in pairs], [y for _, y in pairs]
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, len(a), len(a))
            boot.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
        axes[axis] = {
            "n": len(pairs),
            "agreement": float(np.mean([x == y for x, y in pairs])),
            "cohen_kappa": cohen_kappa(a, b),
            "kappa_95ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "disagreements": [
                {"claim_id": c, names[0]: first[c][axis], names[1]: second[c][axis]}
                for c in second
                if first.get(c, {}).get(axis) != second[c].get(axis)
            ],
        }
    return axes


def cmd_kappa(_args) -> None:
    """Agreement between my two passes, per axis, with a bootstrap interval."""
    first, second = read_labels(OUT / "pass1.xlsx"), read_labels(OUT / "pass2.xlsx")
    out = {
        "protocol": f"{PASS2_SIZE} errors drawn at random (seed {PASS2_SEED}) among the {len(first)} of pass 1, "
        "shown in another order without the first labels. Pass 1 on 1 Dec 2026, pass 2 on 4 Dec 2026: three "
        "days later instead of the planned week, so memory of the first labels may inflate kappa.",
        "axes": agreement(first, second, ("first", "second")),
    }
    save_json("results/kappa.json", out)
    print(json.dumps(out, indent=1))


ANNOTATOR_B = OUT / "annotator_b.xlsx"


def cmd_export_b(_args) -> None:
    """The 30 rows of pass 2 for a second annotator: same context, no label of mine."""
    from openpyxl import load_workbook

    wb = load_workbook(OUT / "pass2.xlsx")
    ws = wb["errors"]
    head = [c.value for c in ws[1]]
    for name in ("stage", "phenomenon", "note"):
        col = head.index(name) + 1
        for r in range(2, ws.max_row + 1):
            ws.cell(r, col).value = None
    guide = wb["guide"]
    guide["A1"] = "Second annotator - label each error on your own, without talking to Marius about it first"
    guide["A2"] = (
        "Read the claim, the gold label, the prediction, the gold sentences and the 3 passages the model read, "
        "then choose ONE stage and ONE phenomenon (drop-down lists). Add a short note if unsure."
    )
    wb.save(ANNOTATOR_B)
    print(f"-> {ANNOTATOR_B} ({ws.max_row - 1} rows, labels cleared)")


def cmd_kappa_b(_args) -> None:
    """Agreement between two people: my pass 1 (the labels behind Table 8) and annotator B."""
    mine, other = read_labels(OUT / "pass1.xlsx"), read_labels(ANNOTATOR_B)
    out = {
        "protocol": f"The {PASS2_SIZE} errors of pass 2, labelled by a second annotator who did not see my labels; "
        "compared with my pass 1 labels (those of Table 8).",
        "axes": agreement(mine, other, ("marius", "annotator_b")),
    }
    save_json("results/kappa_two_annotators.json", out)
    print(json.dumps(out, indent=1))


def cmd_tables(_args) -> None:
    """Counts per axis and the stage x phenomenon table of the report."""
    rows = list(read_labels(OUT / "pass1.xlsx").values())
    missing = [r["claim_id"] for r in rows if not r.get("stage") or not r.get("phenomenon")]
    if missing:
        raise SystemExit(f"{len(missing)} rows without a label, e.g. {missing[:5]}")
    stages, phenomena = list(STAGES), list(PHENOMENA)
    cross = {s: {p: 0 for p in phenomena} for s in stages}
    examples: dict[str, str] = {}
    for r in rows:
        cross[r["stage"]][r["phenomenon"]] += 1
        examples.setdefault(r["phenomenon"], r["claim_id"])
        examples.setdefault(r["stage"], r["claim_id"])
    by_dataset = {
        d: Counter((r["stage"], r["phenomenon"]) for r in rows if r["dataset"] == d)
        for d in sorted({r["dataset"] for r in rows})
    }
    out = {
        "n": len(rows),
        "stage": Counter(r["stage"] for r in rows),
        "phenomenon": Counter(r["phenomenon"] for r in rows),
        "cross": cross,
        "first_example": examples,
        "by_dataset": {d: {f"{s}|{p}": n for (s, p), n in c.items()} for d, c in by_dataset.items()},
    }
    save_json("results/errors_two_axis.json", out)
    lines = [
        "| stage \\ phenomenon | " + " | ".join(p.split("_", 1)[0] for p in phenomena) + " | total |",
        "|---" * (len(phenomena) + 2) + "|",
    ]
    for s in stages:
        lines.append(f"| {s} | " + " | ".join(str(cross[s][p]) for p in phenomena) + f" | {sum(cross[s].values())} |")
    lines.append(
        "| total | " + " | ".join(str(sum(cross[s][p] for s in stages)) for p in phenomena) + f" | {len(rows)} |"
    )
    Path("results/errors_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    with open(OUT / "pass1_labels.csv", "w", newline="", encoding="utf-8") as f:  # plain copy for git diffs
        w = csv.writer(f)
        w.writerow(["claim_id", "dataset", "stage", "phenomenon", "note"])
        for r in rows:
            w.writerow([r["claim_id"], r["dataset"], r["stage"], r["phenomenon"], r.get("note") or ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "kappa", "tables", "export-b", "kappa-b"])
    args = parser.parse_args()
    {
        "export": cmd_export,
        "kappa": cmd_kappa,
        "tables": cmd_tables,
        "export-b": cmd_export_b,
        "kappa-b": cmd_kappa_b,
    }[args.command](args)
