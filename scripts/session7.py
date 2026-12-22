"""Session 7 (21 December): the improvements I tried after the hand-in, one change at a time.

    python scripts/session7.py selector   # fine-tune the sentence picker on SciFact (CPU ok, ~20 min)
    python scripts/session7.py retrieve   # cache the documents retrieved for dev + test (CPU ok)
    python scripts/session7.py collect --verifier models/verifier --name v1
                                          # verifier logits for every (picker, n sentences, doc)
    python scripts/session7.py train --seeds 13 42 2026 7 99
                                          # retrain the verifier with the new recipe (GPU better)
    python scripts/session7.py evaluate   # every choice on dev, then test: tables of the report
    python scripts/session7.py rationale  # the exact rationale instead of 3 sentences (CPU, 5 min)

Everything goes into results/session7.json (one part per command, saved as soon as it is done).

The plan, from the error analysis of the report:
1. the picker reads the right abstract but shows the verifier the wrong sentences next to the
   gold ones -> train the picker on SciFact rationales (it was trained on web search only);
2. the verifier never saw "right abstract, wrong sentences" during training -> add these
   pairs as NEI (hard negatives from the gold abstract), and use the new picker for the
   copies made of automatically picked sentences;
3. one seed is noisy -> 5 seeds, and the average of their logits (an ensemble);
4. report the official SciFact metrics too, so the numbers can be put next to the papers.

The test set is only read by `evaluate`, after every setting was chosen on dev.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from claimguard import LABELS, NEI  # noqa: E402
from claimguard.aggregate import STRATEGIES, aggregate  # noqa: E402
from claimguard.data import load_scifact  # noqa: E402
from claimguard.metrics import macro_f1, scifact_metrics  # noqa: E402
from claimguard.pipeline import build_reranker, build_retriever  # noqa: E402
from claimguard.retrieval.rerank import CrossEncoderReranker, rerank  # noqa: E402
from claimguard.selector import build_selector_pairs, selection_scores, train_selector  # noqa: E402
from claimguard.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from claimguard.utils import load_config, read_jsonl, save_json, set_seed, softmax, write_jsonl  # noqa: E402

OUT = Path("results")
PART_FILE = OUT / "session7.json"
RETRIEVAL_FILE = OUT / "session7_retrieved.json"
BASE_PICKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NEW_PICKER = "models/selector"
N_SENT_GRID = (2, 3, 5)
K_GRID = (1, 3, 5)
LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}


# --------------------------------------------------------------------------- small helpers


def save_part(name: str, value) -> None:
    """Add one part to results/session7.json (saved after each part, in case the run dies)."""
    data = json.loads(PART_FILE.read_text()) if PART_FILE.exists() else {}
    data[name] = value
    save_json(PART_FILE, data)
    print(f"== {name} saved to {PART_FILE}", flush=True)


def load_all(cfg: dict):
    """Corpus + the three SciFact splits."""
    corpus, train = load_scifact(cfg["data"]["dir"], "train")
    _, dev = load_scifact(cfg["data"]["dir"], "dev")
    _, test = load_scifact(cfg["data"]["dir"], "test")
    return corpus, train, dev, test


def picker_path(name: str) -> str:
    """'base' = the MS MARCO cross-encoder of the report, 'new' = the one fine-tuned here."""
    return BASE_PICKER if name == "base" else NEW_PICKER


# --------------------------------------------------------------------------- 1. the picker


def cmd_selector(args, cfg) -> None:
    """Fine-tune the picker, then compare it with the original one on the gold abstracts."""
    corpus, train, dev, test = load_all(cfg)
    bm25 = build_retriever({"kind": "bm25"}, corpus)

    set_seed(args.seed)
    pairs = build_selector_pairs(train, corpus, retriever=bm25, n_hard_docs=1, seed=args.seed)
    n_pos = sum(y for _, _, y in pairs)
    print(f"{len(pairs)} training pairs, {int(n_pos)} positives", flush=True)

    t0 = time.time()
    log = train_selector(pairs, dev, corpus, NEW_PICKER, epochs=args.epochs, seed=args.seed)
    log["train_minutes"] = round((time.time() - t0) / 60, 1)

    # the two pickers on the GOLD abstracts (the picker on its own, no retrieval error)
    table = {}
    for name in ("base", "new"):
        picker = CrossEncoderReranker(picker_path(name))
        table[name] = {
            split: {n: selection_scores(picker, claims, corpus, n=n) for n in N_SENT_GRID}
            for split, claims in (("dev", dev), ("test", test))
        }
        del picker

    save_part("selector", {"train": log, "gold_abstracts": table})
    for name in ("base", "new"):
        s = table[name]["test"][3]
        print(f"{name} picker, test, 3 sentences: P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} hit {s['hit']:.3f}")


# --------------------------------------------------------------------------- 2. retrieval cache


def cmd_retrieve(args, cfg) -> None:
    """Run retrieval + document reranking once for dev and test, keep the top 10 documents.

    This is exactly the first part of the main pipeline (hybrid BM25 + dense, cross-encoder
    reranking of the top 50). Caching it means the picker / verifier experiments below all
    read the same documents, so only the part that changes is compared.

    --dense-models lets me try a bigger dense encoder (bge-base instead of bge-small). The one
    kept is the best on DEV (recall@5 after reranking, claims with evidence); a tie keeps the
    small one, which is 3 times cheaper."""
    corpus, _, dev, test = load_all(cfg)
    reranker = build_reranker(cfg["rerank"])
    depth = cfg["retrieval"].get("depth", 50)

    runs, recall = {}, {}
    for model in args.dense_models:
        rcfg = {**cfg["retrieval"], "dense": {**cfg["retrieval"]["dense"], "model": model}}
        retriever = build_retriever(rcfg, corpus)
        out = {}
        for split, claims in (("dev", dev), ("test", test)):
            rows = {}
            for n, claim in enumerate(claims, start=1):
                first = [d for d, _ in retriever.search(claim.text, depth) if d in corpus]
                texts = [corpus[d].text for d in first]
                top = rerank(reranker, claim.text, texts, 10)
                rows[claim.claim_id] = {"first_stage": first[:20], "top10": [first[i] for i, _ in top]}
                if n % 100 == 0:
                    print(f"  {model} {split}: {n}/{len(claims)}", flush=True)
            out[split] = rows
        runs[model] = out

        # recall of the gold abstracts, before and after reranking
        recall[model] = {}
        for split, claims in (("dev", dev), ("test", test)):
            with_ev = [c for c in claims if c.evidence]
            r = {}
            for k in (1, 3, 5):
                r[f"first_stage_R@{k}"] = float(np.mean([bool(set(out[split][c.claim_id]["first_stage"][:k]) & set(c.evidence)) for c in with_ev]))
                r[f"reranked_R@{k}"] = float(np.mean([bool(set(out[split][c.claim_id]["top10"][:k]) & set(c.evidence)) for c in with_ev]))
            recall[model][split] = r
        print(model, json.dumps(recall[model]["dev"]), flush=True)
        del retriever

    first_model = args.dense_models[0]
    chosen = max(args.dense_models, key=lambda m: (round(recall[m]["dev"]["reranked_R@5"], 6), m == first_model))
    if args.compare_only:
        # the cache of the other experiments stays as it is: only report the comparison
        save_part("retrieval_compare", {"recall": recall, "better_on_dev": chosen})
        return
    out = runs[chosen]
    save_part("retrieval", {"recall": recall, "chosen_on_dev": chosen})
    save_json(RETRIEVAL_FILE, out)
    print(f"kept {chosen}; saved {RETRIEVAL_FILE}")

    # the picker on the RETRIEVED abstracts (top 5), like at test time
    table = {}
    for name in ("base", "new"):
        if name == "new" and not Path(NEW_PICKER).exists():
            continue
        picker = CrossEncoderReranker(picker_path(name))
        table[name] = {}
        for split, claims in (("dev", dev), ("test", test)):
            docs = {cid: r["top10"][:5] for cid, r in out[split].items()}
            table[name][split] = {n: selection_scores(picker, claims, corpus, docs, n=n) for n in N_SENT_GRID}
        del picker
    save_part("selector_on_retrieved_top5", table)


# --------------------------------------------------------------------------- 3. verifier logits


def cmd_collect(args, cfg) -> None:
    """Logits of one verifier for every claim x picker x number of sentences x top-5 document.

    With these the evaluation can try every combination without running the verifier again."""
    from claimguard.verify.nli import NLIVerifier

    corpus, _, dev, test = load_all(cfg)
    retrieved = json.loads(RETRIEVAL_FILE.read_text())
    verifier = NLIVerifier(args.verifier, cfg["verifier"].get("max_length", 384), 32)
    pickers = args.pickers

    rows = []
    for name in pickers:
        picker = CrossEncoderReranker(picker_path(name))
        t0 = time.time()
        for split, claims in (("dev", dev), ("test", test)):
            for c_idx, claim in enumerate(claims, start=1):
                if c_idx % 100 == 0:
                    print(f"  picker {name}, {split}: {c_idx}/{len(claims)}", flush=True)
                docs = retrieved[split][claim.claim_id]["top10"][: max(K_GRID)]
                # one ranking of the sentences per document, then cut at 2 / 3 / 5
                order = {d: [i for i, _ in rerank(picker, claim.text, corpus[d].sentences, len(corpus[d].sentences))] for d in docs}
                for n in N_SENT_GRID:
                    picked = {d: sorted(order[d][:n]) for d in docs}
                    texts = [" ".join(corpus[d].sentences[i] for i in picked[d]) for d in docs]
                    logits = verifier.predict_logits([(claim.text, t) for t in texts]) if texts else np.zeros((0, 3))
                    rows.append(
                        {
                            "split": split,
                            "claim_id": claim.claim_id,
                            "gold": claim.label,
                            "picker": name,
                            "n_sentences": n,
                            "evidence": [
                                {"source": d, "sentence_ids": picked[d], "ranked_ids": order[d][:n],
                                 "logits": [float(x) for x in logits[j]]}
                                for j, d in enumerate(docs)
                            ],
                        }
                    )
        print(f"picker {name}: {time.time() - t0:.0f}s", flush=True)
        del picker
    path = OUT / f"session7_logits_{args.name}.jsonl"
    write_jsonl(path, rows)
    print(f"saved {path} ({len(rows)} rows)")


def cmd_add_ranks(args, cfg) -> None:
    """Add the picker's ranking to a logits file made before collect stored it (no verifier run)."""
    corpus, _, dev, test = load_all(cfg)
    text = {c.claim_id: c.text for c in dev + test}
    path = OUT / f"session7_logits_{args.name}.jsonl"
    rows = read_jsonl(path)
    for name in {r["picker"] for r in rows}:
        picker = CrossEncoderReranker(picker_path(name))
        cache = {}
        for r in rows:
            if r["picker"] != name:
                continue
            for e in r["evidence"]:
                key = (r["claim_id"], e["source"])
                if key not in cache:
                    sents = corpus[e["source"]].sentences
                    cache[key] = [i for i, _ in rerank(picker, text[r["claim_id"]], sents, len(sents))]
                e["ranked_ids"] = cache[key][: r["n_sentences"]]
                assert sorted(e["ranked_ids"]) == e["sentence_ids"], "the ranking does not give the same sentences"
    write_jsonl(path, rows)
    print(f"ranks added to {path}")


def cmd_rationale(args, cfg) -> None:
    """Give a sharper evidence: fewer abstracts and fewer sentences (sentence-level weakness).

    The verifier and its labels do not change, only what is given as evidence:
    - how many abstracts: at most 1, 2 or 3 of those the verifier did not call NEI, in
      reranking order (the official rules allow 3, but each wrong one costs precision);
    - which sentences: the 3 picked ones as before (tau = None), or only those whose picker
      probability is at least tau (at least 1, at most 3, best first).
    Both are chosen on DEV, on the average of the three official F1, so that no metric is
    bought with another, then applied once to test.
    """
    import math

    corpus, _, dev, test = load_all(cfg)
    text = {c.claim_id: c.text for c in dev + test}
    seeds = sorted(OUT.glob("session7_logits_s7seed*.jsonl"))
    dev_rows, test_rows = ensemble_rows(seeds)
    choice = tune(dev_rows, ["new"])
    key, k = (choice["picker"], choice["n_sentences"]), choice["k"]

    # picker probability of every sentence of every abstract read (cached once)
    picker = CrossEncoderReranker(NEW_PICKER)
    probs: dict[tuple[str, str], list[float]] = {}
    for rows in (dev_rows[key], test_rows[key]):
        for r in rows:
            for e in r["evidence"][:k]:
                pair = (r["claim_id"], e["source"])
                if pair not in probs:
                    scores = picker.score(text[r["claim_id"]], corpus[e["source"]].sentences)
                    probs[pair] = [1 / (1 + math.exp(-float(x))) for x in scores]

    def with_rationale(rows: list[dict], tau: float | None) -> list[dict]:
        """Copy of the rows where each abstract keeps only its sentences above tau."""
        out = []
        for r in rows:
            ev = []
            for e in r["evidence"]:
                p = probs.get((r["claim_id"], e["source"]))
                if tau is None or p is None:
                    ev.append(e)
                    continue
                order = sorted(range(len(p)), key=lambda i: -p[i])
                kept = [i for i in order if p[i] >= tau][:3] or order[:1]
                ev.append({**e, "ranked_ids": kept})
            out.append({**r, "evidence": ev})
        return out

    gold = {"dev": load_rationale_sets(cfg, "dev"), "test": load_rationale_sets(cfg, "test")}

    def mean_f1(m: dict) -> float:
        """Average of the three official F1: no metric is improved at the cost of another."""
        return float(np.mean([v["f1"] for v in m.values()]))

    # grid on dev: tau (None = the 3 picked sentences, as before) x how many abstracts to predict
    grid = []
    pred_dev, _, _ = predict(dev_rows[key], k, choice["aggregation"], choice["temperature"])
    for n_abs in (1, 2, 3):
        for tau in [None] + [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]:
            m = official_scifact(with_rationale(dev_rows[key], tau), pred_dev, k, gold["dev"], n_abs)
            grid.append({"max_abstracts": n_abs, "tau": tau, "dev": m, "dev_mean_f1": mean_f1(m)})
    best = max(grid, key=lambda g: round(g["dev_mean_f1"], 6))

    pred_test, _, _ = predict(test_rows[key], k, choice["aggregation"], choice["temperature"])
    before = official_scifact(test_rows[key], pred_test, k, gold["test"])
    after = official_scifact(with_rationale(test_rows[key], best["tau"]), pred_test, k, gold["test"], best["max_abstracts"])
    tau_best = best["tau"]
    n_kept = [len(e["ranked_ids"]) if tau_best is not None else 3
              for r, p in zip(with_rationale(test_rows[key], tau_best), pred_test)
              if p != NEI for e in r["evidence"][:k] if int(np.argmax(e["logits"])) != NEI]
    save_part("rationale", {
        "system": "ensemble of the 5 new seeds, settings chosen on dev; labels unchanged",
        "chosen_on_dev": {"tau": best["tau"], "max_abstracts": best["max_abstracts"], "dev_mean_f1": best["dev_mean_f1"]},
        "dev_grid": grid,
        "test_before": before,
        "test_after": after,
        "mean_sentences_per_predicted_abstract": float(np.mean(n_kept)) if n_kept else 0.0,
    })
    print(f"chosen on dev: tau = {best['tau']}, at most {best['max_abstracts']} abstract(s)")
    for name, m in (("before", before), ("after", after)):
        print(f"{name}: " + " | ".join(f"{a} {v['f1']:.3f}" for a, v in m.items()))


# --------------------------------------------------------------------------- 4. new verifiers


def make_picker_for_training():
    """The new picker, on the second GPU if there is one.

    The verifier needs almost all the 15 GB of a T4 at batch 16 (session 6 ran out of memory
    with the cross-encoder on the same GPU), so the picker goes to cuda:1 on a T4 x2, and it is
    freed before training anyway."""
    import torch

    device = "cuda:1" if torch.cuda.device_count() > 1 else None
    return CrossEncoderReranker(NEW_PICKER, device=device)


def free_picker(picker) -> None:
    """Free the picker's GPU memory before the verifier is trained."""
    import torch

    del picker.model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cmd_train(args, cfg) -> None:
    """Retrain the verifier with the session-7 recipe, one model per seed.

    Changes against the verifiers of the report (everything else is the same: same base
    model, lr 2e-5, 5 epochs, batch 16, best epoch on dev):
    - the copies made of automatically picked sentences use the NEW picker (the report used
      the lexical picker at training time and the cross-encoder at test time);
    - hard negatives from the gold abstract: its non-rationale sentences that the picker
      likes best, labelled NEI.
    """
    from claimguard.retrieval.bm25 import BM25Index
    from claimguard.verify.train import build_training_pairs, train_verifier

    tcfg = load_config("configs/train_verifier.yaml")["train"]
    corpus, train, dev, _ = load_all(cfg)
    if args.limit:  # quick smoke test only
        train, dev = train[: args.limit], dev[: args.limit]
    bm25 = BM25Index().build(list(corpus), [d.text for d in corpus.values()])

    logs = {}
    for seed in args.seeds:
        set_seed(seed)
        picker = make_picker_for_training()
        kwargs = dict(
            selector=picker,
            retriever=bm25,
            n_sentences=args.train_sentences,
            n_neg=tcfg.get("n_neg", 1),
            augment_with_selected=True,
            gold_abstract_negatives=args.gold_negatives,
        )
        train_pairs = build_training_pairs(train, corpus, seed=seed, **kwargs)
        dev_pairs = build_training_pairs(dev, corpus, seed=seed, **kwargs)
        free_picker(picker)
        n_nei = sum(1 for _, _, y in train_pairs if y == NEI)
        print(f"seed {seed}: {len(train_pairs)} train pairs ({n_nei} NEI), {len(dev_pairs)} dev pairs", flush=True)

        t0 = time.time()
        summary = train_verifier(
            train_pairs,
            dev_pairs,
            f"{args.out_prefix}{seed}",
            base_model=args.base_model or tcfg["base_model"],
            lr=float(tcfg["lr"]),
            epochs=args.epochs or int(tcfg["epochs"]),
            batch_size=int(tcfg["batch_size"]),
            warmup_ratio=float(tcfg.get("warmup_ratio", 0.1)),
            weight_decay=float(tcfg.get("weight_decay", 0.01)),
            max_length=int(tcfg.get("max_length", 384)),
            seed=seed,
        )
        summary["train_minutes"] = round((time.time() - t0) / 60, 1)
        summary.pop("history", None)
        logs[str(seed)] = summary

        # add to what is already saved (seeds can be trained in several runs)
        old = json.loads(PART_FILE.read_text()).get("train_s7", {}) if PART_FILE.exists() else {}
        save_part("train_s7", {**old, **logs})


# --------------------------------------------------------------------------- 5. evaluation


def claim_probs(row: dict, k: int, strategy: str, temperature: float) -> np.ndarray:
    """Claim-level probabilities from the first k documents of a row."""
    logits = np.array([e["logits"] for e in row["evidence"][:k]], dtype=float).reshape(-1, 3)
    probs = softmax(logits / temperature) if len(logits) else logits
    return aggregate(probs, strategy)


def fit_temperature(rows: list[dict], k: int, strategy: str) -> float:
    """Temperature that minimises the claim-level NLL (same method as the report)."""
    from scipy.optimize import minimize_scalar

    gold = np.array([LABEL_TO_IDX[r["gold"]] for r in rows])

    def nll(log_t: float) -> float:
        p = np.array([claim_probs(r, k, strategy, float(np.exp(log_t))) for r in rows])
        return float(-np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, 1)).mean())

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded").x))


def predict(rows: list[dict], k: int, strategy: str, temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(predicted label, gold label, claim probabilities)."""
    probs = np.array([claim_probs(r, k, strategy, temperature) for r in rows])
    gold = np.array([LABEL_TO_IDX[r["gold"]] for r in rows])
    return probs.argmax(axis=1), gold, probs


def tune(dev_rows: dict, pickers: list[str]) -> dict:
    """Choose picker, number of sentences, k, aggregation and T on DEV (macro-F1).

    Ties go to fewer sentences, then fewer documents (cheaper)."""
    grid = []
    for p in pickers:
        for n in N_SENT_GRID:
            rows = dev_rows.get((p, n))
            if not rows:
                continue
            for k in K_GRID:
                for s in STRATEGIES:
                    t = fit_temperature(rows, k, s)
                    pred, gold, _ = predict(rows, k, s, t)
                    grid.append({"picker": p, "n_sentences": n, "k": k, "aggregation": s,
                                 "temperature": t, "dev_macro_f1": macro_f1(gold, pred)})
    best = max(grid, key=lambda g: (round(g["dev_macro_f1"], 6), -g["n_sentences"], -g["k"]))
    return {**best, "grid": grid}


def group_rows(path: Path) -> tuple[dict, dict]:
    """{(picker, n): rows} for dev and for test, rows in the same claim order."""
    dev, test = {}, {}
    for r in read_jsonl(path):
        target = dev if r["split"] == "dev" else test
        target.setdefault((r["picker"], r["n_sentences"]), []).append(r)
    return dev, test


def ensemble_rows(paths: list[Path]) -> tuple[dict, dict]:
    """Average the logits of several verifiers (same claims, same documents, same sentences)."""
    groups = [group_rows(p) for p in paths]
    out = []
    for split in (0, 1):
        merged = {}
        for key, rows in groups[0][split].items():
            others = [g[split][key] for g in groups[1:]]
            new_rows = []
            for i, r in enumerate(rows):
                ev = []
                for j, e in enumerate(r["evidence"]):
                    stack = [e["logits"]] + [o[i]["evidence"][j]["logits"] for o in others]
                    ev.append({**e, "logits": np.mean(stack, axis=0).tolist()})
                new_rows.append({**r, "evidence": ev})
            merged[key] = new_rows
        out.append(merged)
    return out[0], out[1]


def official_scifact(rows: list[dict], pred: np.ndarray, k: int, gold: dict, max_abstracts: int = 3) -> dict:
    """Official SciFact metrics (claimguard.metrics.scifact_metrics) for my pipeline.

    For each claim my system gives one label. The abstracts it "predicts" are the ones among
    the k it read that the verifier did not call NEI (at most 3, as in the official rules), each
    with its picked sentences as rationale. A NEI verdict predicts nothing.
    The SciFact test labels are hidden, so like everywhere in this project the official dev set
    is my test set: these are NOT leaderboard numbers.
    """
    predictions = []
    for r, p in zip(rows, pred):
        chosen = {}
        if p != NEI:
            for e in r["evidence"][:k]:
                if int(np.argmax(e["logits"])) != NEI and len(chosen) < max_abstracts:
                    # the rationale = the 3 sentences the picker ranked best (not the first 3 in
                    # reading order), since the official rules keep only 3 sentences
                    chosen[e["source"]] = (LABELS[p], e.get("ranked_ids", e["sentence_ids"])[:3])
        predictions.append(chosen)
    return scifact_metrics(predictions, [gold.get(r["claim_id"], {}) for r in rows])


def load_rationale_sets(cfg: dict, split: str) -> dict:
    """claim id -> {doc id: (label, [rationale sentence sets])} from the SciFact claims file."""
    out = {}
    for row in read_jsonl(Path(cfg["data"]["dir"]) / f"claims_{split}.jsonl"):
        docs = {}
        for doc_id, rats in row.get("evidence", {}).items():
            label = "SUPPORTED" if rats[0]["label"] == "SUPPORT" else "REFUTED"
            docs[str(doc_id)] = (label, [r["sentences"] for r in rats])
        out[str(row["id"])] = docs
    return out


def report_rows(name: str, dev: dict, test: dict, pickers: list[str], cfg: dict, unseen: set[str]) -> dict:
    """Dev choice, then every test number for one system."""
    choice = tune(dev, pickers)
    key = (choice["picker"], choice["n_sentences"])
    rows = test[key]
    pred, gold, probs = predict(rows, choice["k"], choice["aggregation"], choice["temperature"])
    is_unseen = np.array([r["claim_id"] in unseen for r in rows])
    out = {
        "chosen_on_dev": {k: v for k, v in choice.items() if k != "grid"},
        "test_macro_f1": bootstrap_ci(macro_f1, gold, pred),
        "test_accuracy": float((pred == gold).mean()),
        "unseen_abstracts_macro_f1": bootstrap_ci(macro_f1, gold[is_unseen], pred[is_unseen]),
        "n_unseen": int(is_unseen.sum()),
        "official_scifact": official_scifact(rows, pred, choice["k"], load_rationale_sets(cfg, "test")),
    }
    print(f"{name}: dev {choice['dev_macro_f1']:.3f} -> test {out['test_macro_f1']['value']:.3f} "
          f"(picker {choice['picker']}, {choice['n_sentences']} sentences, k={choice['k']}, {choice['aggregation']})", flush=True)
    return out, pred, gold, probs, rows


def cmd_evaluate(args, cfg) -> None:
    """All the session-7 numbers: old verifier with the new picker, new verifiers, ensemble."""
    unseen = set(unseen_test_claims(cfg))
    results, preds = {}, {}

    # the main system of the report, read from its saved predictions (k=3, noisy-OR, T=2.419)
    old = report_baseline(cfg, unseen)
    results["report_main_system"] = old["summary"]
    preds["report"] = old["correct"]

    # (a) old verifier, picker chosen on dev between the original one and the new one
    v1 = OUT / "session7_logits_v1.jsonl"
    if v1.exists():
        dev, test = group_rows(v1)
        results["old_verifier_picker_on_dev"], p, g, _, _ = report_rows("old verifier", dev, test, ["base", "new"], cfg, unseen)
        results["old_verifier_new_picker_forced"], p2, g2, _, _ = report_rows("old verifier + new picker", dev, test, ["new"], cfg, unseen)
        preds["old_verifier_new_picker"] = p2 == g2

    # (b) the new verifiers, one per seed
    seeds = sorted(OUT.glob("session7_logits_s7seed*.jsonl"))
    per_seed = {}
    for path in seeds:
        seed = path.stem.split("seed")[-1]
        dev, test = group_rows(path)
        per_seed[seed], p, g, _, _ = report_rows(f"new verifier seed {seed}", dev, test, ["new"], cfg, unseen)
        preds[f"seed{seed}"] = p == g
    if per_seed:
        f1s = [v["test_macro_f1"]["value"] for v in per_seed.values()]
        un = [v["unseen_abstracts_macro_f1"]["value"] for v in per_seed.values()]
        results["new_verifier_per_seed"] = per_seed
        results["new_verifier_mean"] = {
            "n_seeds": len(f1s),
            "test_macro_f1_mean": float(np.mean(f1s)),
            "test_macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "unseen_mean": float(np.mean(un)),
            "unseen_std": float(np.std(un, ddof=1)) if len(un) > 1 else 0.0,
        }

    # (c) the ensemble: average of the logits of every new seed
    if len(seeds) > 1:
        dev, test = ensemble_rows(seeds)
        ens, p, g, probs, rows = report_rows("ensemble of the new seeds", dev, test, ["new"], cfg, unseen)
        results["ensemble"] = ens
        preds["ensemble"] = p == g
        # reliability diagram of the final system (claim-level confidence)
        conf = probs.max(axis=1)
        bins = np.linspace(0, 1, 11)
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
            if m.sum():
                rel.append({"low": float(lo), "high": float(hi), "n": int(m.sum()),
                            "confidence": float(conf[m].mean()), "accuracy": float((p[m] == g[m]).mean())})
        ece = sum(b["n"] * abs(b["confidence"] - b["accuracy"]) for b in rel) / len(conf)
        results["ensemble"]["reliability"] = {"bins": rel, "ece": float(ece)}
        write_jsonl(OUT / "predictions_session7_ensemble.jsonl", [
            {"claim_id": r["claim_id"], "gold": r["gold"], "pred": LABELS[int(q)], "probs": pr.tolist(),
             "evidence": r["evidence"][: ens["chosen_on_dev"]["k"]]}
            for r, q, pr in zip(rows, p, probs)
        ])

    # (d) paired tests against the main system of the report (same 300 test claims, same order)
    tests = {}
    for name, correct in preds.items():
        if name != "report" and len(correct) == len(preds["report"]):
            tests[f"{name}_vs_report"] = mcnemar_test(correct, preds["report"])
    results["mcnemar_vs_report"] = tests
    save_part("evaluate", results)


def unseen_test_claims(cfg: dict) -> list[str]:
    """Test claims that cite no abstract cited by a training claim (same rule as the report,
    scripts/final_review.py): 123 of the 300 test claims."""
    _, train = load_scifact(cfg["data"]["dir"], "train")
    _, test = load_scifact(cfg["data"]["dir"], "test")
    train_docs = {d for c in train for d in c.cited_doc_ids}
    return [c.claim_id for c in test if not (set(c.cited_doc_ids) & train_docs)]


def report_baseline(cfg: dict, unseen: set[str]) -> dict:
    """Numbers of the main system of the report from results/predictions.jsonl."""
    meta = json.loads((OUT / "pipeline.json").read_text())
    k, strategy, t = meta["chosen_on_dev"]["top_k"], meta["chosen_on_dev"]["aggregation"], meta["temperature"]
    rows = read_jsonl(OUT / "predictions.jsonl")
    pred, gold, _ = predict(rows, k, strategy, t)
    is_unseen = np.array([r["claim_id"] in unseen for r in rows])
    summary = {
        "setting": {"k": k, "aggregation": strategy, "temperature": t},
        "test_macro_f1": bootstrap_ci(macro_f1, gold, pred),
        "unseen_abstracts_macro_f1": bootstrap_ci(macro_f1, gold[is_unseen], pred[is_unseen]),
        "official_scifact": official_scifact(rows, pred, k, load_rationale_sets(cfg, "test")),
    }
    return {"summary": summary, "correct": pred == gold}


# --------------------------------------------------------------------------- main


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["selector", "retrieve", "collect", "add_ranks", "rationale", "train", "evaluate"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026, 7, 99])
    parser.add_argument("--verifier", default="models/verifier")
    parser.add_argument("--name", default="v1")
    parser.add_argument("--pickers", nargs="+", default=["base", "new"])
    parser.add_argument("--train-sentences", type=int, default=3)
    parser.add_argument("--gold-negatives", type=int, default=1)
    parser.add_argument("--dense-models", nargs="+", default=["BAAI/bge-small-en-v1.5"])
    parser.add_argument("--compare-only", action="store_true", help="retrieve: report recall, keep the cache")
    parser.add_argument("--base-model", default=None, help="train: start from another checkpoint")
    parser.add_argument("--out-prefix", default="models/verifier-s7-seed")
    parser.add_argument("--limit", type=int, default=None, help="train: only the first N claims (smoke test)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    OUT.mkdir(exist_ok=True)
    if args.command == "selector":
        args.epochs = args.epochs or 3
        cmd_selector(args, cfg)
    elif args.command == "retrieve":
        cmd_retrieve(args, cfg)
    elif args.command == "collect":
        cmd_collect(args, cfg)
    elif args.command == "rationale":
        cmd_rationale(args, cfg)
    elif args.command == "add_ranks":
        cmd_add_ranks(args, cfg)
    elif args.command == "train":
        cmd_train(args, cfg)
    else:
        cmd_evaluate(args, cfg)


if __name__ == "__main__":
    main()
