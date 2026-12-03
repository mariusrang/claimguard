"""Re-analyses asked by the second review, computed on CPU from the saved per-claim predictions.

    python scripts/reanalysis.py      # writes results/reanalysis.json and prints a summary

1. Aggregation at equal tuning: each method gets its own k and temperature chosen on dev
   (grid saved in results/calibration.json), with k = 1 (no aggregation) as the reference.
2. What the verifier actually received: for the 188 test claims with gold evidence, did the
   sentences it read contain all, some or none of the gold sentences? Accuracy and errors per
   group, and where the gold-sentence oracle fixes errors.
3. Train/test overlap: test claims that cite an abstract also cited by a training claim, and
   test claims with a near-duplicate training claim (word Jaccard >= 0.7); scores with and without.
4. Confidence of right and wrong answers, and what the abstention threshold really does.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

from claimguard import LABELS  # noqa: E402
from claimguard.calibrate import alert_metrics  # noqa: E402
from claimguard.metrics import accuracy, macro_f1  # noqa: E402
from claimguard.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402

RESULTS = Path("results")
DATA = Path("data/processed/scifact")
NEI = LABELS.index("NEI")


def aggregation_at_equal_tuning(records: list[dict]) -> dict:
    """Each aggregation with the k and T it would get on dev, compared with k = 1."""
    grid = json.loads((RESULTS / "calibration.json").read_text())["chosen_on_dev"]["grid"]
    out = {"note": "k and temperature chosen on dev for each method separately (ties -> smaller k)", "methods": {}}
    ref = None
    for strategy in ("majority", "max_conf", "noisy_or"):
        cands = [g for g in grid if g["aggregation"] == strategy]
        best = max(cands, key=lambda g: (round(g["dev_macro_f1"], 6), -g["k"]))
        s = ev.score(records, best["k"], strategy, best["temperature"])
        out["methods"][strategy] = {
            "k_chosen_on_dev": best["k"],
            "temperature": best["temperature"],
            "dev_macro_f1": best["dev_macro_f1"],
            "dev_macro_f1_by_k": {str(g["k"]): g["dev_macro_f1"] for g in cands},
            "test_macro_f1": bootstrap_ci(macro_f1, s["gold"], s["pred"]),
            "test_accuracy": float(accuracy(s["gold"], s["pred"])),
        }
        if best["k"] == 1:
            ref = s
    # the reference: one passage, no aggregation (identical for all methods)
    k1 = next(g for g in grid if g["k"] == 1 and g["aggregation"] == "noisy_or")
    ref = ev.score(records, 1, "noisy_or", k1["temperature"])
    out["k1_reference"] = {
        "temperature": k1["temperature"],
        "dev_macro_f1": k1["dev_macro_f1"],
        "test_macro_f1": bootstrap_ci(macro_f1, ref["gold"], ref["pred"]),
    }
    for strategy, m in out["methods"].items():
        best = m["k_chosen_on_dev"]
        s = ev.score(records, best, strategy, m["temperature"])
        m["mcnemar_vs_k1"] = mcnemar_test(s["pred"] == s["gold"], ref["pred"] == ref["gold"])
    # the first draft's A4: every method forced to the k and T tuned for noisy-OR
    main_t = json.loads((RESULTS / "pipeline.json").read_text())["temperature"]
    out["first_draft_A4_k3_same_T"] = {
        strategy: float(macro_f1(*(lambda s: (s["gold"], s["pred"]))(ev.score(records, 3, strategy, main_t))))
        for strategy in ("majority", "max_conf", "noisy_or")
    }
    return out


def given_sentences(record: dict, k: int) -> set:
    """(abstract, sentence) pairs the verifier read in the first k passages."""
    return {(e["source"], i) for e in record["evidence"][:k] for i in e["sentence_ids"]}


def what_the_verifier_read(records: list[dict], k: int, strategy: str, t: float) -> dict:
    """Accuracy and errors by how many gold sentences reached the verifier."""
    s = ev.score(records, k, strategy, t)
    ok = s["pred"] == s["gold"]
    oracle = {r["claim_id"]: r for r in read_jsonl(RESULTS / "oracle_predictions.jsonl")}
    groups: dict[str, list[int]] = {
        "all_gold_sentences_read": [],
        "some_gold_sentences_read": [],
        "right_abstract_no_gold_sentence": [],
        "gold_abstract_not_retrieved": [],
    }
    recall = []
    for i, r in enumerate(records):
        gold = {(d, j) for d, ids in r["gold_evidence"].items() for j in ids}
        if not gold:
            continue
        read = given_sentences(r, k)
        docs = {e["source"] for e in r["evidence"][:k]}
        hit = gold & read
        recall.append(len(hit) / len(gold))
        if hit == gold:
            g = "all_gold_sentences_read"
        elif hit:
            g = "some_gold_sentences_read"
        elif docs & set(r["gold_evidence"]):
            g = "right_abstract_no_gold_sentence"
        else:
            g = "gold_abstract_not_retrieved"
        groups[g].append(i)
    out = {"n_claims_with_evidence": len(recall), "gold_sentence_recall_mean": float(np.mean(recall)), "groups": {}}
    for g, idx in groups.items():
        idx = np.array(idx, dtype=int)
        errs = [records[i]["claim_id"] for i in idx if not ok[i]]
        fixed = [c for c in errs if oracle[c]["gold_sentences"] == oracle[c]["gold"]]
        out["groups"][g] = {
            "n": int(len(idx)),
            "accuracy": float(ok[idx].mean()) if len(idx) else None,
            "errors": len(errs),
            "errors_fixed_by_gold_sentence_oracle": len(fixed),
        }
    return out


def tokens(text: str) -> set:
    """Set of lowercase words and numbers of a text."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def overlap(records: list[dict], k: int, strategy: str, t: float) -> dict:
    """Scores of test claims that share an abstract (or nearly the wording) with a training claim, and of the others."""
    train = read_jsonl(DATA / "claims_train.jsonl")
    test = {str(c["id"]): c for c in read_jsonl(DATA / "claims_test.jsonl")}
    train_docs = {str(d) for c in train for d in c.get("cited_doc_ids", [])}
    train_tok = [tokens(c["claim"]) for c in train]
    s = ev.score(records, k, strategy, t)
    shared_doc, near_dup = [], []
    for r in records:
        c = test[str(r["claim_id"])]
        shared_doc.append(bool({str(d) for d in c.get("cited_doc_ids", [])} & train_docs))
        tt = tokens(r["claim"])
        near_dup.append(any(len(tt & x) / max(1, len(tt | x)) >= 0.7 for x in train_tok))
    out = {}
    for name, mask in (
        ("cites_an_abstract_cited_in_train", np.array(shared_doc)),
        ("near_duplicate_of_a_train_claim", np.array(near_dup)),
    ):
        out[name] = {
            "share": float(mask.mean()),
            "macro_f1_with": float(macro_f1(s["gold"][mask], s["pred"][mask])),
            "macro_f1_without": float(macro_f1(s["gold"][~mask], s["pred"][~mask])),
            "accuracy_with": float((s["pred"] == s["gold"])[mask].mean()),
            "accuracy_without": float((s["pred"] == s["gold"])[~mask].mean()),
            "n_with": int(mask.sum()),
        }
    return out


def confidence_and_abstention(records: list[dict], k: int, strategy: str, t: float, threshold: float) -> dict:
    """Confidence of right vs wrong answers and what the threshold does."""
    s = ev.score(records, k, strategy, t)
    ok = s["pred"] == s["gold"]
    conf = s["conf"]
    return {
        "mean_confidence_right": float(conf[ok].mean()),
        "mean_confidence_wrong": float(conf[~ok].mean()),
        "share_at_least_0.8_right": float((conf[ok] >= 0.8).mean()),
        "share_at_least_0.8_wrong": float((conf[~ok] >= 0.8).mean()),
        "coverage_at_threshold": float((conf >= threshold).mean()),
        "threshold": threshold,
        "alerts_at_threshold": alert_metrics(s["pred"], s["gold"], conf, threshold),
        "alerts_without_threshold": alert_metrics(s["pred"], s["gold"], conf, 0.0),
    }


def checks_on_test(records: list[dict], k: int, strategy: str, t: float) -> dict:
    """The quantity and conflict checks of the pipeline (claimguard.guards), applied to the saved
    test predictions: how many decisions they change, and whether those were errors."""
    from claimguard.guards import conflicting_passages, quantity_problem
    from claimguard.utils import softmax

    s = ev.score(records, k, strategy, t)
    quantity, conflict = [], []
    for r, pred in zip(records, s["pred"]):
        probs = np.array([softmax(np.array(e["logits"], dtype=float) / t) for e in r["evidence"][:k]])
        row = {"claim_id": r["claim_id"], "gold": r["gold"], "pred": LABELS[int(pred)]}
        if conflicting_passages(probs):
            conflict.append(row)
        elif LABELS[int(pred)] == "SUPPORTED":
            texts = [e["text"] for e, p in zip(r["evidence"][:k], probs) if p.argmax() == 0]
            problem = quantity_problem(r["claim"], texts or [e["text"] for e in r["evidence"][:k]])
            if problem:
                quantity.append({**row, "reason": problem})
    return {
        "quantity_check": {
            "n_supported_turned_uncertain": len(quantity),
            "of_which_were_errors": sum(x["gold"] != x["pred"] for x in quantity),
            "cases": quantity,
        },
        "conflict": {
            "n_conflict": len(conflict),
            "of_which_were_errors": sum(x["gold"] != x["pred"] for x in conflict),
            "cases": conflict,
        },
    }


def main() -> None:
    """Run every re-analysis and write results/reanalysis.json."""
    records = read_jsonl(RESULTS / "predictions.jsonl")
    meta = json.loads((RESULTS / "pipeline.json").read_text())
    k, strategy, t = meta["chosen_on_dev"]["top_k"], meta["chosen_on_dev"]["aggregation"], meta["temperature"]
    threshold = json.loads((RESULTS / "calibration.json").read_text())["threshold"]
    retrieval = json.loads((RESULTS / "retrieval.json").read_text())["systems"]
    out = {
        "aggregation": aggregation_at_equal_tuning(records),
        "what_the_verifier_read": what_the_verifier_read(records, k, strategy, t),
        "train_test_overlap": overlap(records, k, strategy, t),
        "confidence_and_abstention": confidence_and_abstention(records, k, strategy, t, threshold),
        "checks_on_test": checks_on_test(records, k, strategy, t),
        "precision_at_k": {name: {f"P@{n}": m[f"precision@{n}"] for n in (1, 3, 5)} for name, m in retrieval.items()},
    }
    save_json(RESULTS / "reanalysis.json", out)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
