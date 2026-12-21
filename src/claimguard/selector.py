"""Fine-tuning of the sentence selector (the cross-encoder that picks sentences in an abstract).

Why: the report showed that most errors happen after retrieval. The verifier often reads the
right abstract, but the sentences picked next to the gold ones mislead it (ablation A6).
The picker so far was the MS MARCO cross-encoder, trained on web search, never on SciFact.
Here I train it on the SciFact rationales of the train split.

Training pairs (claim, sentence, 1 if the sentence is a rationale of the claim, else 0):
- the gold abstracts of a claim: rationale sentences = positives, the other sentences = negatives
- the abstracts a NEI claim cites: every sentence is a negative
- one retrieved abstract that is not gold: every sentence is a (hard) negative

The model is the same MiniLM cross-encoder, so at test time nothing changes in the code:
`CrossEncoderReranker("models/selector")` loads it like the original one.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from claimguard.data import Claim, Document
from claimguard.utils import ensure_float32, save_json, set_seed

SelPair = tuple[str, str, float]   # (claim, sentence, 1.0 / 0.0)


# --------------------------------------------------------------------------- training data


def build_selector_pairs(
    claims: list[Claim],
    corpus: dict[str, Document],
    retriever=None,
    n_hard_docs: int = 1,
    seed: int = 13,
) -> list[SelPair]:
    """Turn claims into (claim, sentence, label) pairs for the selector."""
    rng = random.Random(seed)
    pairs: list[SelPair] = []

    for claim in claims:
        seen_docs = set()

        # 1. gold abstracts: rationale sentences are the positives
        for doc_id, sent_ids in claim.evidence.items():
            if doc_id not in corpus:
                continue
            seen_docs.add(doc_id)
            gold = set(sent_ids)
            for i, sentence in enumerate(corpus[doc_id].sentences):
                pairs.append((claim.text, sentence, 1.0 if i in gold else 0.0))

        # 2. NEI claims: the abstracts they cite have no rationale at all
        if not claim.evidence:
            for doc_id in claim.cited_doc_ids:
                if doc_id in corpus and doc_id not in seen_docs:
                    seen_docs.add(doc_id)
                    for sentence in corpus[doc_id].sentences:
                        pairs.append((claim.text, sentence, 0.0))

        # 3. a retrieved abstract on the same topic that is not evidence (hard negatives)
        if retriever is not None and n_hard_docs > 0:
            candidates = [d for d, _ in retriever.search(claim.text, 10) if d not in seen_docs and d in corpus]
            for doc_id in candidates[:n_hard_docs]:
                for sentence in corpus[doc_id].sentences:
                    pairs.append((claim.text, sentence, 0.0))

    rng.shuffle(pairs)
    return pairs


# --------------------------------------------------------------------------- evaluation


def selection_scores(
    selector,
    claims: list[Claim],
    corpus: dict[str, Document],
    docs_per_claim: dict[str, list[str]] | None = None,
    n: int = 3,
) -> dict:
    """How good is the picker? Sentence-level precision / recall / F1 and Hit@n.

    docs_per_claim=None  -> the picker reads the GOLD abstracts only (the selector on its own)
    docs_per_claim=dict  -> the picker reads the abstracts the pipeline retrieved
                            (claim_id -> doc ids), like at test time

    Only claims with gold evidence count (a NEI claim has no sentence to find).
    Hit@n = share of claims where at least one gold sentence is among the picked ones.
    """
    from claimguard.retrieval.rerank import rerank

    tp = fp = fn = 0
    hits = []

    for claim in claims:
        if not claim.evidence:
            continue
        gold = {(d, i) for d, ids in claim.evidence.items() for i in ids}
        docs = list(claim.evidence) if docs_per_claim is None else docs_per_claim.get(claim.claim_id, [])

        picked = set()
        for doc_id in docs:
            if doc_id not in corpus:
                continue
            top = rerank(selector, claim.text, corpus[doc_id].sentences, n)
            picked |= {(doc_id, i) for i, _ in top}

        tp += len(picked & gold)
        fp += len(picked - gold)
        fn += len(gold - picked)
        hits.append(bool(picked & gold))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit": float(np.mean(hits)) if hits else 0.0,
        "n_claims": len(hits),
        "n_sentences": n,
    }


# --------------------------------------------------------------------------- training loop


def train_selector(
    train_pairs: list[SelPair],
    dev_claims: list[Claim],
    corpus: dict[str, Document],
    out_dir: str | Path,
    base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    lr: float = 2e-5,
    epochs: int = 3,
    batch_size: int = 32,
    max_length: int = 256,
    max_pos_weight: float = 4.0,
    warmup_ratio: float = 0.1,
    seed: int = 13,
    device: str | None = None,
) -> dict:
    """Fine-tune the cross-encoder with a binary loss, keep the best epoch on dev.

    The best epoch is the one with the best sentence F1@3 on the dev claims (gold abstracts),
    so the test set is never used. Positives are rare (~1 sentence in 9), so the loss gives
    them more weight, capped at max_pos_weight (a full re-weighting made the scores too high
    for every sentence in my first try).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from claimguard.retrieval.rerank import CrossEncoderReranker

    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = ensure_float32(AutoModelForSequenceClassification.from_pretrained(base_model)).to(device)

    labels = np.array([y for _, _, y in train_pairs])
    n_pos = max(1.0, labels.sum())
    pos_weight = min(max_pos_weight, (len(labels) - n_pos) / n_pos)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train_pairs) + batch_size - 1) // batch_size)
    warmup = int(warmup_ratio * steps)

    def lr_factor(step: int) -> float:
        """Linear warm-up, then linear decay to 0."""
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (steps - step) / max(1, steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    rng = random.Random(seed)
    out_dir = Path(out_dir)

    # the starting point, so the log shows what fine-tuning changes
    start_picker = CrossEncoderReranker(base_model, device=device)
    start_scores = selection_scores(start_picker, dev_claims, corpus, n=3)
    history: list[dict] = [{"epoch": 0, "dev": start_scores}]
    del start_picker
    print(f"epoch 0 (no fine-tuning): dev F1@3 = {start_scores['f1']:.4f}", flush=True)
    best = start_scores["f1"]
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        total = 0.0

        for start in range(0, len(order), batch_size):
            batch = [train_pairs[i] for i in order[start : start + batch_size]]
            enc = tokenizer(
                [c for c, _, _ in batch],
                [s for _, s, _ in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            target = torch.tensor([y for _, _, y in batch], device=device)

            logits = model(**enc).logits[:, -1]
            loss = loss_fn(logits, target)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)

        # end of epoch: score the picker on dev with the same code as at test time
        model.eval()
        picker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        picker.torch, picker.device, picker.tokenizer, picker.model = torch, device, tokenizer, model
        picker.max_length, picker.batch_size, picker.name = 512, 64, "fine-tuning"
        dev = selection_scores(picker, dev_claims, corpus, n=3)
        history.append({"epoch": epoch, "train_loss": total / len(train_pairs), "dev": dev})
        print(f"epoch {epoch}: loss {total / len(train_pairs):.4f} | dev F1@3 = {dev['f1']:.4f}, hit = {dev['hit']:.3f}", flush=True)

        if dev["f1"] > best:
            best, best_epoch = dev["f1"], epoch
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    summary = {
        "base_model": base_model,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "pos_weight": float(pos_weight),
        "n_train_pairs": len(train_pairs),
        "n_positive_pairs": int(labels.sum()),
        "best_epoch": best_epoch,
        "best_dev_f1_at_3": best,
        "history": history,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "train_log.json", summary)
    return summary
