"""Answers to the last review, from the saved test predictions only (CPU, seconds).

    python scripts/final_review.py      # -> results/final_review.json

1. Every system on the 123 test claims whose cited abstracts were never cited in training, and
   the fine-tuned vs zero-shot gap there (paired bootstrap).
2. Confusion matrix and per-class precision / recall / F1 of the main run.
3. Four definitions of a "FEVER-style" score: label only, + a gold abstract read, + one gold
   sentence read, + every gold sentence read.
4. The deployed system: threshold, conflict check and quantity check applied exactly as in
   ClaimGuard._finish, with coverage, selective accuracy, errors withheld and right answers lost.
5. Holm-adjusted p-values for the McNemar tests of the main comparisons.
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

from claimguard import LABELS  # noqa: E402
from claimguard.aggregate import aggregate  # noqa: E402
from claimguard.guards import conflicting_passages, quantity_problem  # noqa: E402
from claimguard.metrics import macro_f1  # noqa: E402
from claimguard.utils import read_jsonl, save_json, softmax  # noqa: E402

DATA = ROOT / "data/processed/scifact"
SYSTEMS = {
    "ClaimGuard (main, calibrated)": "",
    "ClaimGuard seed 13": "_seed13",
    "ClaimGuard seed 42": "_seed42",
    "ClaimGuard seed 2026": "_seed2026",
    "Zero-shot NLI, full retrieval": "_zeroshot",
    "Zero-shot NLI, BM25 only": "_bm25_zeroshot",
    "LLM judge (Qwen 7B)": "_llm_judge",
    "Plain DeBERTa (A5)": "_plain_encoder",
    "Rules": "_lexical",
}


def setting(suffix: str) -> tuple[list[dict], int, str, float]:
    meta = json.loads((ROOT / f"results/pipeline{suffix}.json").read_text(encoding="utf-8"))
    main = meta["main"]
    records = read_jsonl(ROOT / f"results/predictions{suffix}.jsonl")
    return records, main["k"], main["aggregation"], float(meta.get("temperature", 1.0))


def unseen_mask(records: list[dict]) -> np.ndarray:
    train_docs = {str(d) for c in read_jsonl(DATA / "claims_train.jsonl") for d in c.get("cited_doc_ids", [])}
    test = {str(c["id"]): c for c in read_jsonl(DATA / "claims_test.jsonl")}
    return np.array(
        [not ({str(d) for d in test[str(r["claim_id"])].get("cited_doc_ids", [])} & train_docs) for r in records]
    )


def boot_f1(gold: np.ndarray, pred: np.ndarray, rng: np.random.Generator, n: int = 2000) -> list[float]:
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(gold), len(gold))
        vals.append(macro_f1(gold[i], pred[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def unseen_comparison() -> dict:
    rng = np.random.default_rng(13)
    out, preds = {}, {}
    for name, suffix in SYSTEMS.items():
        path = ROOT / f"results/predictions{suffix}.jsonl"
        if not path.exists():
            continue
        records, k, agg, t = setting(suffix)
        s = ev.score(records, k, agg, t)
        m = unseen_mask(records)
        preds[name] = (s, m)
        out[name] = {
            "n_unseen": int(m.sum()),
            "macro_f1_unseen": round(float(macro_f1(s["gold"][m], s["pred"][m])), 3),
            "ci_unseen": boot_f1(s["gold"][m], s["pred"][m], rng),
            "macro_f1_seen": round(float(macro_f1(s["gold"][~m], s["pred"][~m])), 3),
        }
    a, m = preds["ClaimGuard (main, calibrated)"]
    b, _ = preds["Zero-shot NLI, full retrieval"]
    diffs = []
    idx_all = np.flatnonzero(m)
    for _ in range(2000):
        i = rng.choice(idx_all, len(idx_all))
        diffs.append(macro_f1(a["gold"][i], a["pred"][i]) - macro_f1(b["gold"][i], b["pred"][i]))
    gap = macro_f1(a["gold"][m], a["pred"][m]) - macro_f1(b["gold"][m], b["pred"][m])
    out["main_minus_zero_shot_on_unseen"] = {
        "delta_macro_f1": round(float(gap), 3),
        "paired_bootstrap_95ci": [
            round(float(np.percentile(diffs, 2.5)), 3),
            round(float(np.percentile(diffs, 97.5)), 3),
        ],
    }
    return out


def per_class(s: dict) -> dict:
    cm = np.zeros((3, 3), dtype=int)
    for g, p in zip(s["gold"], s["pred"]):
        cm[g, p] += 1
    classes = {}
    for i, name in enumerate(LABELS):
        prec = cm[i, i] / max(1, cm[:, i].sum())
        rec = cm[i, i] / max(1, cm[i, :].sum())
        classes[name] = {
            "precision": round(float(prec), 3),
            "recall": round(float(rec), 3),
            "f1": round(float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0, 3),
        }
    return {"labels": LABELS, "rows_gold_columns_pred": cm.tolist(), "per_class": classes}


def fever_variants(records: list[dict], s: dict, k: int) -> dict:
    ok = s["pred"] == s["gold"]
    doc, one, every = [], [], []
    for r in records:
        gold = {(d, i) for d, ids in r["gold_evidence"].items() for i in ids}
        read = {(e["source"], i) for e in r["evidence"][:k] for i in e["sentence_ids"]}
        if not gold:  # NEI: nothing to find
            doc.append(True), one.append(True), every.append(True)
            continue
        doc.append(bool({e["source"] for e in r["evidence"][:k]} & set(r["gold_evidence"])))
        one.append(bool(gold & read))
        every.append(gold <= read)
    return {
        "label_correct": round(float(ok.mean()), 3),
        "label_and_gold_abstract_read (reported FEVER-style score)": round(float((ok & np.array(doc)).mean()), 3),
        "label_and_one_gold_sentence_read": round(float((ok & np.array(one)).mean()), 3),
        "label_and_every_gold_sentence_read": round(float((ok & np.array(every)).mean()), 3),
    }


def deployed(records: list[dict], k: int, agg: str, t: float, threshold: float) -> dict:
    counts = {"SUPPORTED": 0, "REFUTED": 0, "NEI": 0, "UNCERTAIN_threshold": 0, "UNCERTAIN_quantity": 0, "CONFLICT": 0}
    decided_right = decided = withheld_wrong = withheld_right = 0
    for r in records:
        logits = np.array([e["logits"] for e in r["evidence"][:k]], dtype=float).reshape(-1, 3)
        pp = softmax(logits / t)
        probs = aggregate(pp, agg)
        idx = int(probs.argmax())
        right = LABELS[idx] == r["gold"]
        if probs[idx] < threshold:
            kind = "UNCERTAIN_threshold"
        elif conflicting_passages(pp):
            kind = "CONFLICT"
        elif LABELS[idx] == "SUPPORTED" and quantity_problem(
            r["claim"],
            [e["text"] for e, p in zip(r["evidence"][:k], pp) if int(np.argmax(p)) == 0]
            or [e["text"] for e in r["evidence"][:k]],
        ):
            kind = "UNCERTAIN_quantity"
        else:
            kind = LABELS[idx]
        counts[kind] += 1
        if kind in LABELS:
            decided += 1
            decided_right += right
        else:
            withheld_wrong += not right
            withheld_right += right
    n = len(records)
    return {
        "decisions": counts,
        "coverage": round(decided / n, 3),
        "selective_accuracy": round(decided_right / max(1, decided), 3),
        "errors_withheld": withheld_wrong,
        "right_answers_withheld": withheld_right,
    }


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda x: x[1])
    m, adj, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[name] = {"p": p, "holm": round(running, 4)}
    return adj


def main() -> None:
    records, k, agg, t = setting("")
    calib = json.loads((ROOT / "results/calibration.json").read_text(encoding="utf-8"))
    s = ev.score(records, k, agg, t)
    s1 = ev.score(records, k, agg, 1.0)
    acc_before = float((s1["pred"] == s1["gold"]).mean())
    dep = deployed(records, k, agg, t, calib["threshold"])
    dep["accuracy_without_checks"] = round(float((s["pred"] == s["gold"]).mean()), 3)
    # McNemar p-values of the main run: baselines (paired_tests.json) and ablations (pipeline.json)
    pv = {}
    paired = json.loads((ROOT / "results/paired_tests.json").read_text(encoding="utf-8"))["comparisons"]
    for name, comp in paired.items():
        if name.startswith("main_vs_"):
            pv[name] = float(comp["mcnemar"]["p_value"])
    for name, comp in json.loads((ROOT / "results/pipeline.json").read_text(encoding="utf-8"))["mcnemar"].items():
        pv["ablation_" + name] = float(comp["p_value"])
    conf_sup = (s["pred"] == 0) & (s["conf"] >= 0.8)
    out = {
        "unseen_abstracts": unseen_comparison(),
        "confusion_main": per_class(s),
        "fever_style_variants": fever_variants(records, s, k),
        "deployed_system": dep,
        "supported_at_confidence_0.8": {
            "n": int(conf_sup.sum()),
            "precision": round(float((s["gold"][conf_sup] == 0).mean()), 3),
        },
        "temperature_effect": {
            "accuracy_T1": round(acc_before, 3),
            "accuracy_T": round(float((s["pred"] == s["gold"]).mean()), 3),
        },
        "holm_mcnemar_main_run": holm(pv) if pv else "no p-values stored in results/pipeline.json",
    }
    save_json(ROOT / "results/final_review.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
