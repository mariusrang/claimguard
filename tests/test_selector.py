"""Tests of session 7: the selector training data, its scores, the hard negatives of the
verifier and the official SciFact metrics. No model is downloaded."""

from __future__ import annotations

from claimguard import NEI
from claimguard.metrics import scifact_metrics
from claimguard.retrieval.bm25 import BM25Index
from claimguard.retrieval.rerank import LexicalReranker
from claimguard.selector import build_selector_pairs, selection_scores
from claimguard.verify.train import build_training_pairs


def test_selector_pairs_label_the_rationales(corpus, claims):
    pairs = build_selector_pairs(claims, corpus, retriever=None, seed=0)
    assert pairs, "no pair built"
    assert {y for _, _, y in pairs} <= {0.0, 1.0}

    # every rationale sentence of every claim is a positive, and nothing else is
    positives = {(c, s) for c, s, y in pairs if y == 1.0}
    expected = {
        (claim.text, corpus[d].sentences[i])
        for claim in claims
        for d, ids in claim.evidence.items()
        if d in corpus
        for i in ids
    }
    assert positives == expected


def test_selector_pairs_add_hard_negatives(corpus, claims):
    bm25 = BM25Index().build(list(corpus), [d.text for d in corpus.values()])
    without = build_selector_pairs(claims, corpus, retriever=None, seed=0)
    with_hard = build_selector_pairs(claims, corpus, retriever=bm25, n_hard_docs=1, seed=0)
    assert len(with_hard) > len(without)
    # the hard negatives are negatives only
    assert sum(y for _, _, y in with_hard) == sum(y for _, _, y in without)


def test_selection_scores_on_gold_abstracts(corpus, claims):
    s = selection_scores(LexicalReranker(), claims, corpus, n=3)
    assert 0.0 <= s["precision"] <= 1.0 and 0.0 <= s["recall"] <= 1.0
    assert s["n_claims"] == sum(1 for c in claims if c.evidence)
    # reading every sentence of a gold abstract finds every rationale
    s_all = selection_scores(LexicalReranker(), claims, corpus, n=1000)
    assert s_all["recall"] == 1.0 and s_all["hit"] == 1.0


def test_gold_abstract_negatives_are_nei_and_avoid_rationales(corpus, claims):
    base = build_training_pairs(claims, corpus, n_neg=0, seed=0, n_sentences=1)
    more = build_training_pairs(claims, corpus, n_neg=0, seed=0, gold_abstract_negatives=1, n_sentences=1)
    extra = len(more) - len(base)
    assert extra > 0
    new_pairs = [p for p in more if p not in base]
    assert all(y == NEI for _, _, y in new_pairs)
    # the sentence is never a rationale of ITS claim (it can be one of another claim)
    rationales = {
        c.text: {corpus[d].sentences[i] for d, ids in c.evidence.items() if d in corpus for i in ids} for c in claims
    }
    assert all(e not in rationales[c] for c, e, _ in new_pairs)


def test_scifact_metrics_hand_made_case():
    gold = [
        {"d1": ("SUPPORTED", [[1], [3, 4]])},   # two rationale sets
        {"d2": ("REFUTED", [[0]])},
        {},                                       # a NEI claim
    ]
    predictions = [
        {"d1": ("SUPPORTED", [3, 4, 7])},        # right label, covers the set [3, 4]
        {"d2": ("SUPPORTED", [0])},              # wrong label
        {"d9": ("REFUTED", [2])},                # predicts something for a NEI claim
    ]
    m = scifact_metrics(predictions, gold)

    # 3 predicted abstracts, 2 gold abstracts, 1 right label (with its rationale)
    assert m["abstract_label_only"]["precision"] == 1 / 3
    assert m["abstract_label_only"]["recall"] == 1 / 2
    assert m["abstract_label_rationale"]["recall"] == 1 / 2
    # sentences: 3 + 1 + 1 = 5 predicted; gold = {1, 3, 4} + {0} = 4; right ones: 3 and 4
    assert m["sentence_selection_label"]["precision"] == 2 / 5
    assert m["sentence_selection_label"]["recall"] == 2 / 4


def test_scifact_metrics_need_the_whole_rationale_set():
    gold = [{"d1": ("SUPPORTED", [[3, 4]])}]
    half = scifact_metrics([{"d1": ("SUPPORTED", [3])}], gold)
    assert half["abstract_label_only"]["f1"] == 1.0
    assert half["abstract_label_rationale"]["f1"] == 0.0
    assert half["sentence_selection_label"]["precision"] == 0.0
