"""Kaggle session 6: the experiments asked by the second review (1 December).

    python scripts/session6.py oracle2  --config configs/default.yaml   # GPU, ~3 min
    python scripts/session6.py a2       --config configs/default.yaml   # GPU, ~10 min
    python scripts/session6.py contrast --config configs/default.yaml   # GPU + internet (VitaminC), ~10 min
    python scripts/session6.py conflict --config configs/default.yaml   # GPU, ~2 min
    python scripts/session6.py retrain  --config configs/train_verifier.yaml   # GPU, ~3 x 6 min
    python scripts/session6.py all      ...                              # everything, in this order

Every command adds its part to results/session6.json (it is saved after each part).

oracle2   The first oracle gave the gold sentences ALONE, so it fixed two things at once: it
          added the missing gold sentences and removed the distractor passages. Three conditions
          on the claims with gold evidence, same k / aggregation / T as the main system:
            retrieved                : the main run
            gold_plus_distractors    : the same k passages, but every gold abstract among them reads
                                       its gold sentences, and if no gold abstract was retrieved the
                                       last passage is replaced by one (so the distractors stay)
            gold_only                : the gold sentences alone (the first oracle)
a2        Doc reranker x sentence selector, 2 x 2: removing the reranker used to also switch
          the sentence selector to the lexical one. Same k / aggregation / T as the main system.
contrast  Numeric contrast set v2. (a) VitaminC real contrast pairs: same evidence, one claim it
          supports and one it refutes, both with a quantity and a unit (written by annotators).
          (b) Climate-FEVER rule-edited pairs (only quantities with a unit that the evidence also
          contains; every edit is in results/contrast_v2_review.xlsx for my hand check).
          Systems: fine-tuned, zero-shot, lexical, each without and with the quantity check.
conflict  Climate-FEVER DISPUTED claims: one sentence that supports and one that refutes, as two
          sources. Controls: SUPPORTS (or REFUTES) claims with two sentences of the same label.
          How often does the CONFLICT decision fire on each?
retrain   The verifiers of the report were trained on sentences picked by the lexical picker, but
          at test time the cross-encoder picks them. Retrain the 3 seeds with the cross-encoder
          picker, choose k / aggregation / T on dev, compare on test with the same seeds.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

from claimguard import LABELS  # noqa: E402
from claimguard.contrast import build_numeric_contrast, vitaminc_numeric_pairs  # noqa: E402
from claimguard.data import load_scifact  # noqa: E402
from claimguard.guards import conflicting_passages, quantities, quantity_problem  # noqa: E402
from claimguard.metrics import macro_f1  # noqa: E402
from claimguard.pipeline import ClaimGuard, build_pipeline, build_reranker, build_verifier  # noqa: E402
from claimguard.retrieval.rerank import LexicalReranker  # noqa: E402
from claimguard.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from claimguard.utils import load_config, read_jsonl, save_json, set_seed, softmax, write_jsonl  # noqa: E402

RESULTS = Path("results")  # inputs (main run)
OUTDIR = Path("results")  # outputs (--out, so a smoke test does not overwrite the real results)
ZS = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def save_part(name: str, value) -> None:
    """Add one part to results/session6.json (saved after each part, in case the run dies)."""
    out = OUTDIR / "session6.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    data[name] = value
    save_json(out, data)
    print(f"== {name} saved to {out}")


def main_setting() -> tuple[int, str, float]:
    """k, aggregation and temperature of the main system (chosen on dev)."""
    meta = json.loads((RESULTS / "pipeline.json").read_text())
    return meta["chosen_on_dev"]["top_k"], meta["chosen_on_dev"]["aggregation"], meta["temperature"]


def load_main(args):
    """Config, pipeline and SciFact test claims of the main system."""
    cfg = ev.apply_overrides(load_config(args.config), args)
    set_seed(cfg.get("seed", 13))
    pipeline = build_pipeline(cfg)
    _, claims = load_scifact(cfg["data"]["dir"], "test")
    return cfg, pipeline, claims


def compare(variants: dict[str, list[dict]], k, strategy, temp, mask=None, ref="retrieved") -> dict:
    """Accuracy, macro-F1 and McNemar tests of several variants against a reference."""
    scored = {n: ev.score(r, k, strategy, temp) for n, r in variants.items()}
    gold = scored[ref]["gold"]
    mask = np.ones(len(gold), bool) if mask is None else mask
    ref_ok = scored[ref]["pred"] == gold
    out = {}
    for name, s in scored.items():
        ok = s["pred"] == gold
        out[name] = {
            "accuracy": bootstrap_ci(lambda a: float(a.mean()), ok[mask].astype(float)),
            "macro_f1_all_claims": bootstrap_ci(macro_f1, gold, s["pred"]),
            "errors": int((~ok[mask]).sum()),
        }
        if name != ref:
            out[name]["mcnemar_vs_" + ref] = mcnemar_test(ok[mask], ref_ok[mask])
            out[name]["errors_fixed"] = int((~ref_ok[mask] & ok[mask]).sum())
            out[name]["errors_created"] = int((ref_ok[mask] & ~ok[mask]).sum())
    return out


# --------------------------------------------------------------------------- oracle2


def cmd_oracle2(args) -> None:
    """Oracle with the same distractor passages vs gold sentences alone."""
    _, pipeline, claims = load_main(args)
    k, strategy, temp = main_setting()
    records = read_jsonl(RESULTS / "predictions.jsonl")
    claims = claims[: len(records)]
    assert [c.claim_id for c in claims] == [r["claim_id"] for r in records]
    mixed = []
    for claim, record in zip(claims, records):
        gold = {d: ids for d, ids in claim.evidence.items() if d in pipeline.corpus}
        if not gold:
            mixed.append(record)
            continue
        evidence = [dict(e) for e in record["evidence"][:k]]
        if not any(e["source"] in gold for e in evidence):
            first = next(iter(gold))
            evidence[-1] = {"source": first, "sentence_ids": gold[first], "text": ""}
        changed = []
        for e in evidence:
            if e["source"] in gold:
                ids = gold[e["source"]]
                e.update(sentence_ids=ids, text=" ".join(pipeline.corpus[e["source"]].sentences[i] for i in ids))
                changed.append(e)
        logits = pipeline.verifier.predict_logits([(claim.text, e["text"]) for e in changed])
        for e, logit in zip(changed, logits):
            e["logits"] = logit.tolist()
        mixed.append({**record, "evidence": evidence})
    variants = {
        "retrieved": records,
        "gold_plus_distractors": mixed,
        "gold_only": ev.with_oracle_evidence(pipeline, claims, records),
    }
    has_ev = np.array([bool(c.evidence) for c in claims])
    out = {
        "setting": {"k": k, "aggregation": strategy, "temperature": temp},
        "n_with_evidence": int(has_ev.sum()),
        "on_claims_with_evidence": compare(variants, k, strategy, temp, has_ev),
    }
    write_jsonl(
        OUTDIR / "oracle2_predictions.jsonl",
        [
            {
                "claim_id": r["claim_id"],
                "gold": r["gold"],
                **{n: LABELS[int(ev.score([v[i]], k, strategy, temp)["pred"][0])] for n, v in variants.items()},
            }
            for i, r in enumerate(records)
        ],
    )
    save_part("oracle2", out)


# --------------------------------------------------------------------------- a2


def cmd_a2(args) -> None:
    """Document reranker x sentence selector, 2 x 2."""
    cfg, pipeline, claims = load_main(args)
    claims = claims[: args.limit]
    k, strategy, temp = main_setting()
    cross = pipeline.reranker
    if cross is None:
        cross = build_reranker({"kind": "cross_encoder", "model": cfg["rerank"].get("model")})
    lexical = LexicalReranker()
    variants = {}
    for doc_name, doc_rr in (("rerank", cross), ("no_rerank", None)):
        for sent_name, selector in (("ce_sentences", cross), ("lexical_sentences", lexical)):
            name = f"{doc_name}+{sent_name}"
            print("A2:", name)
            p = ClaimGuard(
                pipeline.verifier,
                doc_rr,
                pipeline.retriever,
                pipeline.corpus,
                top_k=k,
                n_sentences=pipeline.n_sentences,
                depth=pipeline.depth,
                sentence_selector=selector,
            )
            variants[name] = ev.collect(p, claims)
    for name, recs in variants.items():
        write_jsonl(OUTDIR / f"a2_{name.replace('+', '_')}.jsonl", recs)
    out = {
        "setting": {"k": k, "aggregation": strategy, "temperature": temp},
        "conditions": compare(variants, k, strategy, temp, ref="rerank+ce_sentences"),
    }
    for name, recs in variants.items():
        out["conditions"][name]["main_metrics"] = ev.main_metrics(recs, k, strategy, temp)
    save_part("a2_four_conditions", out)


# --------------------------------------------------------------------------- contrast v2


def load_vitaminc(split: str = "test") -> list[dict]:
    """A VitaminC split from the Hugging Face hub."""
    try:
        from datasets import load_dataset

        return list(load_dataset("tals/vitaminc", split=split))
    except Exception as err:  # the hub layout can change: fall back to the raw file
        print("load_dataset failed:", err)
        from huggingface_hub import hf_hub_download

        names = [f"{split}.jsonl"] + (["dev.jsonl"] if split == "validation" else [])
        for name in names:
            try:
                return read_jsonl(hf_hub_download("tals/vitaminc", name, repo_type="dataset"))
            except Exception as err2:  # try the next file name
                print(name, "not found:", err2)
        raise


def climate_pairs() -> list[dict]:
    """Climate-FEVER (claim, SUPPORTS sentence) pairs whose claim holds a quantity with a unit."""
    pairs = []
    for line in Path("data/raw/climate_fever/climate-fever.jsonl").read_text().splitlines():
        c = json.loads(line)
        if not any(q["unit"] for q in quantities(c["claim"])):
            continue
        for e in c["evidences"]:
            if e["evidence_label"] == "SUPPORTS":
                pairs.append({"id": f"cf{c['claim_id']}", "claim": c["claim"], "evidence": e["evidence"]})
    return pairs


def guarded(pred: str, claim: str, evidence: str) -> str:
    """The quantity check of the pipeline: SUPPORTED with a missing quantity -> UNCERTAIN."""
    return "UNCERTAIN" if pred == "SUPPORTED" and quantity_problem(claim, [evidence]) else pred


def run_verifiers(rows: list[dict], cfg: dict) -> dict[str, list[str]]:
    """Labels of the fine-tuned, zero-shot and lexical verifiers for each (claim, evidence) row."""
    preds = {}
    for name, vcfg in (
        ("finetuned", cfg["verifier"]),
        ("zeroshot", {"kind": "nli", "model": ZS}),
        ("lexical", {"kind": "lexical"}),
    ):
        verifier = build_verifier(copy.deepcopy(vcfg))
        logits = verifier.predict_logits([(r["claim"], r["evidence"]) for r in rows])
        preds[name] = [LABELS[int(i)] for i in np.asarray(logits).argmax(axis=1)]
        del verifier
    return preds


def score_contrast(rows, preds) -> dict:
    """Originals still supported, edits no longer supported, pairs fully right; with and without the check."""
    out = {}
    for system, labels in preds.items():
        for use_guard in (False, True):
            final = [guarded(p, r["claim"], r["evidence"]) if use_guard else p for p, r in zip(labels, rows)]
            ok = np.array([(p == "SUPPORTED") == (r["expected"] == "SUPPORTED") for p, r in zip(final, rows)])
            orig = np.array([r["expected"] == "SUPPORTED" for r in rows])
            pair_ok = {}
            for r, o in zip(rows, ok):
                pair_ok.setdefault(r["pair"], []).append(bool(o))
            out[f"{system}{'+quantity_check' if use_guard else ''}"] = {
                "originals_supported": float(ok[orig].mean()),
                "edits_not_supported": bootstrap_ci(lambda a: float(a.mean()), ok[~orig].astype(float)),
                "pairs_fully_right": float(np.mean([all(v) for v in pair_ok.values()])),
            }
    return out


def cmd_contrast(args) -> None:
    """Numeric contrast set v2 (VitaminC pairs + Climate-FEVER edits)."""
    cfg = ev.apply_overrides(load_config(args.config), args)
    out = {}
    # (a) VitaminC
    try:
        vpairs = vitaminc_numeric_pairs(load_vitaminc(), n_pairs=args.n_pairs, seed=13)
        rows = []
        for p in vpairs:
            rows.append(
                {
                    "id": p["id"] + "-s",
                    "pair": p["id"],
                    "claim": p["supported"],
                    "evidence": p["evidence"],
                    "expected": "SUPPORTED",
                    "kind": "original",
                }
            )
            rows.append(
                {
                    "id": p["id"] + "-r",
                    "pair": p["id"],
                    "claim": p["refuted"],
                    "evidence": p["evidence"],
                    "expected": "NOT_SUPPORTED",
                    "kind": "value",
                }
            )
        preds = run_verifiers(rows, cfg)
        write_jsonl(
            OUTDIR / "contrast_v2_vitaminc.jsonl",
            [{**r, **{s: preds[s][i] for s in preds}} for i, r in enumerate(rows)],
        )
        out["vitaminc"] = {"n_pairs": len(vpairs), "systems": score_contrast(rows, preds)}
        save_part("contrast_v2", out)
    except Exception as err:
        print("VitaminC part failed:", type(err).__name__, err)
        out["vitaminc"] = {"error": f"{type(err).__name__}: {err}"}
    # (b) Climate-FEVER, rule-edited
    rows = build_numeric_contrast(climate_pairs(), seed=13)
    preds = run_verifiers(rows, cfg)
    write_jsonl(
        OUTDIR / "contrast_v2_climate.jsonl", [{**r, **{s: preds[s][i] for s in preds}} for i, r in enumerate(rows)]
    )
    out["climate_rule_edits"] = {
        "n_pairs": len({r["pair"] for r in rows}),
        "n_rows": len(rows),
        "systems": score_contrast(rows, preds),
        "note": "before the hand check; scripts/contrast_v2_review.py rescored after it",
    }
    save_part("contrast_v2", out)


def cmd_contrast_dev(args) -> None:
    """VitaminC DEV pairs with the verifiers' labels. The quantity check v1 failed on the test
    pairs (it rejects bounded or rounded claims, "less than 30 million"); its v2 is designed on
    these dev pairs only, then applied once to the saved test predictions (CPU)."""
    cfg = ev.apply_overrides(load_config(args.config), args)
    vpairs = vitaminc_numeric_pairs(load_vitaminc("validation"), n_pairs=args.n_pairs, seed=13)
    rows = []
    for p in vpairs:
        rows.append(
            {
                "id": p["id"] + "-s",
                "pair": p["id"],
                "claim": p["supported"],
                "evidence": p["evidence"],
                "expected": "SUPPORTED",
                "kind": "original",
            }
        )
        rows.append(
            {
                "id": p["id"] + "-r",
                "pair": p["id"],
                "claim": p["refuted"],
                "evidence": p["evidence"],
                "expected": "NOT_SUPPORTED",
                "kind": "value",
            }
        )
    preds = run_verifiers(rows, cfg)
    write_jsonl(
        OUTDIR / "contrast_v2_vitaminc_dev.jsonl",
        [{**r, **{s: preds[s][i] for s in preds}} for i, r in enumerate(rows)],
    )
    save_part("contrast_v2_dev", {"n_pairs": len(vpairs), "systems": score_contrast(rows, preds)})


# --------------------------------------------------------------------------- conflict


def cmd_conflict(args) -> None:
    """How often the CONFLICT decision fires on disputed claims and on controls."""
    cfg = ev.apply_overrides(load_config(args.config), args)
    verifier = build_verifier(cfg["verifier"])
    _, _, temp = main_setting()
    groups = {"disputed": [], "two_supports": [], "two_refutes": []}
    for line in Path("data/raw/climate_fever/climate-fever.jsonl").read_text().splitlines():
        c = json.loads(line)
        sup = [e["evidence"] for e in c["evidences"] if e["evidence_label"] == "SUPPORTS"]
        ref = [e["evidence"] for e in c["evidences"] if e["evidence_label"] == "REFUTES"]
        if c["claim_label"] == "DISPUTED" and sup and ref:
            groups["disputed"].append((c["claim"], [sup[0], ref[0]]))
        elif c["claim_label"] == "SUPPORTS" and len(sup) >= 2:
            groups["two_supports"].append((c["claim"], sup[:2]))
        elif c["claim_label"] == "REFUTES" and len(ref) >= 2:
            groups["two_refutes"].append((c["claim"], ref[:2]))
    out = {"temperature": temp, "groups": {}}
    rows = []
    for name, items in groups.items():
        logits = verifier.predict_logits([(claim, t) for claim, texts in items for t in texts])
        probs = softmax(np.asarray(logits) / temp).reshape(len(items), 2, 3)
        fired = {str(m): float(np.mean([conflicting_passages(p, m) for p in probs])) for m in (0.4, 0.5, 0.6)}
        out["groups"][name] = {"n": len(items), "conflict_rate_by_min_prob": fired}
        rows += [{"group": name, "claim": c, "sources": t, "probs": p.tolist()} for (c, t), p in zip(items, probs)]
    write_jsonl(OUTDIR / "conflict_climate.jsonl", rows)
    save_part("conflict", out)


# --------------------------------------------------------------------------- retrain


def cmd_retrain(args) -> None:
    """Retrain the verifier with the cross-encoder as sentence picker and compare on test."""
    import train_verifier as tv

    cfg = load_config(args.config)
    cfg["train"]["sentence_selector"] = "cross_encoder"
    seeds = args.seeds or cfg["train"].get("seeds", [13])[: args.n_seeds]
    _, dev_claims = load_scifact(cfg["data"]["dir"], "dev")
    _, test_claims = load_scifact(cfg["data"]["dir"], "test")
    old = json.loads((OUTDIR / "session6.json").read_text()) if (OUTDIR / "session6.json").exists() else {}
    out = old.get("retrain_ce_selector") or {
        "note": "verifier trained on sentences picked by the cross-encoder (as at test time)",
        "seeds": {},
    }
    for seed in seeds:
        folder = f"models/verifier_ce-seed{seed}"
        summary = tv.run_one(cfg, seed, folder)
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_cfg = ev.apply_overrides(
            load_config("configs/default.yaml"), argparse.Namespace(verifier_model=folder, verifier_kind=None)
        )
        pipeline = build_pipeline(run_cfg)
        pipeline.top_k = max(ev.K_GRID)
        dev = ev.collect(pipeline, dev_claims)
        choice = ev.tune_on_dev(dev)
        test = ev.collect(pipeline, test_claims)
        write_jsonl(OUTDIR / f"predictions_ce_selector_seed{seed}.jsonl", test)
        k, s, t = choice["top_k"], choice["aggregation"], choice["temperature"]
        new = ev.score(test, k, s, t)
        res = {
            "train": {"best_dev_macro_f1": summary.get("best_dev_macro_f1")},
            "chosen_on_dev": {kk: choice[kk] for kk in ("top_k", "aggregation", "temperature", "dev_macro_f1")},
            "test_macro_f1": bootstrap_ci(macro_f1, new["gold"], new["pred"]),
        }
        old_path = RESULTS / (f"predictions_seed{seed}.jsonl")
        old_meta = RESULTS / f"pipeline_seed{seed}.json"
        if old_path.exists() and old_meta.exists():
            m = json.loads(old_meta.read_text())
            old = ev.score(
                read_jsonl(old_path), m["chosen_on_dev"]["top_k"], m["chosen_on_dev"]["aggregation"], m["temperature"]
            )
            res["lexical_selector_same_seed_test_macro_f1"] = float(macro_f1(old["gold"], old["pred"]))
            res["mcnemar_ce_vs_lexical_selector"] = mcnemar_test(new["pred"] == new["gold"], old["pred"] == old["gold"])
        out["seeds"][str(seed)] = res
        save_part("retrain_ce_selector", out)
        del pipeline


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["oracle2", "a2", "contrast", "contrast_dev", "conflict", "retrain", "all"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-pairs", type=int, default=200)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="retrain only these seeds")
    parser.add_argument("--out", default="results")
    for opt in ("verifier_kind", "verifier_model", "retrieval_kind", "rerank_kind"):
        parser.add_argument("--" + opt.replace("_", "-"), dest=opt, default=None)
    args = parser.parse_args()
    global OUTDIR
    OUTDIR = Path(args.out)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    commands = {
        "oracle2": cmd_oracle2,
        "a2": cmd_a2,
        "contrast": cmd_contrast,
        "conflict": cmd_conflict,
        "contrast_dev": cmd_contrast_dev,
    }
    if args.command == "all":
        for name, fn in commands.items():
            try:
                fn(args)
            except Exception as err:  # one failing part must not lose the others
                import traceback

                traceback.print_exc()
                save_part(f"{name}_error", f"{type(err).__name__}: {err}")
        train_args = copy.copy(args)
        train_args.config = "configs/train_verifier.yaml"
        cmd_retrain(train_args)
    elif args.command == "retrain":
        cmd_retrain(args)
    else:
        commands[args.command](args)


if __name__ == "__main__":
    main()
