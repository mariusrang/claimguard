"""Tests of the aggregation, the full pipeline, the contrast set, the audit log, the MCP tools and the demo."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from claimguard.aggregate import aggregate
from claimguard.contrast import build_contrast_set, perturb_antonym, perturb_negation, perturb_number
from claimguard.pipeline import InvalidInputError, validate_text
from claimguard.utils import read_jsonl

S, R, N = [0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]


def test_aggregate_majority_is_drowned_by_nei():
    probs = np.array([S, N, N, N, N])
    assert aggregate(probs, "majority").argmax() == 2  # 4 NEI votes win
    assert aggregate(probs, "max_conf").argmax() == 0  # the one decisive doc wins
    assert aggregate(probs, "noisy_or").argmax() == 0


def test_aggregate_noisy_or_hand_values():
    probs = np.array([[0.5, 0.1, 0.4], [0.5, 0.1, 0.4]])
    out = aggregate(probs, "noisy_or")
    raw = np.array([1 - 0.25, 1 - 0.81, 0.16])
    assert np.allclose(out, raw / raw.sum())
    assert out.sum() == pytest.approx(1.0)


def test_aggregate_edge_cases():
    assert aggregate(np.zeros((0, 3)), "noisy_or").tolist() == [0.0, 0.0, 1.0]  # no evidence -> NEI
    assert aggregate(np.array([R, N]), "max_conf").argmax() == 1
    with pytest.raises(ValueError):
        aggregate(np.array([S]), "unknown")
    with pytest.raises(ValueError):
        aggregate(np.array([0.5, 0.5]), "majority")


def test_pipeline_corpus_mode(offline_pipeline):
    result = offline_pipeline.verify_claim("Tobacco smoking accounts for about 85 percent of lung cancer cases.")
    assert result.label == "SUPPORTED" and result.decision == "SUPPORTED"
    assert result.evidence[0].source == "8"
    assert result.retrieved[0] == "8"
    assert sum(result.probs) == pytest.approx(1.0)
    assert {"retrieval", "rerank", "verification"} <= set(result.timings_ms)
    refuted = offline_pipeline.verify_claim("Tobacco smoking accounts for about 8 percent of lung cancer cases.")
    assert refuted.label == "REFUTED"


def test_pipeline_sources_mode_and_answer(offline_pipeline):
    source = "The fixed rate of the loan is 3.45% over 20 years. The minimum contribution is 10% of the project."
    answer = "The fixed rate of the loan is 4.35% over 20 years. The minimum contribution is 10% of the project."
    results = offline_pipeline.verify_answer(answer, [source])
    assert [r.label for r in results] == ["REFUTED", "SUPPORTED"]
    assert results[0].evidence[0].source.startswith("source 1")


def test_answer_reports_every_statement_and_per_call_settings(offline_pipeline, tmp_path):
    from claimguard.audit import AuditLogger

    offline_pipeline.audit = AuditLogger(tmp_path / "audit.jsonl")
    source = "Early repayment is charged 3% of the remaining capital. Application fees are 900 euros."
    answer = "Sure, early repayment is free. Yes. Fees: none? OK."
    results = offline_pipeline.verify_answer(answer, [source], threshold=0.95, top_k=1)
    assert results[0].claim == "Early repayment is free."  # the opening is removed, the claim kept
    assert results[0].threshold == 0.95 and results[0].top_k == 1
    assert offline_pipeline.threshold != 0.95  # the shared object is not modified
    log = offline_pipeline.audit.tail(10)
    assert log[0]["threshold"] == 0.95 and log[0]["top_k"] == 1 and "threshold=0.95" in log[0]["model_version"]
    offline_pipeline.audit = None


def test_pipeline_abstains_below_threshold(offline_pipeline):
    offline_pipeline.threshold = 0.99
    result = offline_pipeline.verify_claim("Statins reduce LDL cholesterol by 30 to 40 percent.")
    assert result.decision == "UNCERTAIN" and result.label in ("SUPPORTED", "REFUTED", "NEI")


def test_pipeline_citation_mode(offline_pipeline):
    items = [
        {
            "sentence": "Aspirin increases the risk of bleeding.",
            "cited_text": "Aspirin increases the risk of gastrointestinal bleeding.",
        }
    ]
    assert offline_pipeline.verify_citations(items)[0].label == "SUPPORTED"
    with pytest.raises(InvalidInputError):
        offline_pipeline.verify_citations([])


def test_citations_bad_item_does_not_stop_the_batch(offline_pipeline):
    good = {
        "sentence": "Aspirin increases the risk of bleeding.",
        "cited_text": "Aspirin increases the risk of gastrointestinal bleeding.",
    }
    results = offline_pipeline.verify_citations(
        [{"sentence": "only one field"}, good, {"sentence": "", "cited_text": ""}]
    )
    assert [r.decision for r in results][0] == "INVALID" and results[2].decision == "INVALID"
    assert results[1].label == "SUPPORTED"


def test_citations_quote_must_be_in_the_source(offline_pipeline):
    source = "Aspirin increases the risk of \u201cgastrointestinal bleeding\u201d in older adults."
    ok = {
        "sentence": "Aspirin increases bleeding.",
        "cited_text": 'Aspirin increases the risk of "gastrointestinal bleeding"',
        "source": source,
    }
    made_up = {
        "sentence": "Aspirin increases bleeding.",
        "cited_text": "Aspirin doubles the risk of bleeding.",
        "source": source,
    }
    first, second = offline_pipeline.verify_citations([ok, made_up])
    assert first.decision != "INVALID"
    assert second.decision == "INVALID" and "not in the given source" in second.note


def test_quantity_check_turns_a_wrong_amount_into_uncertain(offline_pipeline):
    offline_pipeline.threshold = 0.0
    source = "The minimum personal contribution is 10% of the project amount. Application fees are 900 euros."
    wrong = offline_pipeline.verify_claim("The personal contribution is 10,000 euros of the project amount.", [source])
    assert wrong.decision != "SUPPORTED"
    bound = offline_pipeline.verify_claim("The personal contribution is at most 10% of the project amount.", [source])
    assert bound.decision != "SUPPORTED"
    right = offline_pipeline.verify_claim("Application fees are 900 euros.", [source])
    assert right.note == ""


def test_conflicting_passages_give_conflict():
    import numpy as np

    from claimguard.guards import conflicting_passages

    assert conflicting_passages(np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]]))
    assert not conflicting_passages(np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]]))


def test_bullet_list_gives_one_claim_per_item(offline_pipeline):
    answer = "Key facts:\n- Application fees are 900 euros\n- The fixed rate is 3.45% over 20 years"
    results = offline_pipeline.verify_answer(
        answer, ["Application fees are 900 euros. The fixed rate is 3.45% over 20 years."]
    )
    assert [r.claim for r in results] == ["Application fees are 900 euros", "The fixed rate is 3.45% over 20 years"]


def test_missing_fine_tuned_verifier_is_an_error_not_a_silent_switch(monkeypatch):
    from claimguard.pipeline import build_verifier

    monkeypatch.delenv("CLAIMGUARD_ALLOW_PUBLIC_VERIFIER", raising=False)
    with pytest.raises(FileNotFoundError, match="download_weights"):
        build_verifier({"kind": "nli", "model": "models/does_not_exist", "fallback_model": "some/public-model"})


@pytest.mark.parametrize("bad", ["", "   ", "12345 !!!", None, "x" * 5000])
def test_invalid_inputs_are_rejected(offline_pipeline, bad):
    with pytest.raises(InvalidInputError):
        offline_pipeline.verify_claim(bad)


def test_validate_text_cleans_whitespace():
    assert validate_text("  hello \n world ", 100) == "hello world"


def test_no_corpus_and_no_sources_gives_a_clear_error():
    from claimguard.pipeline import ClaimGuard
    from claimguard.verify.lexical import LexicalVerifier

    with pytest.raises(InvalidInputError, match="No corpus"):
        ClaimGuard(LexicalVerifier()).verify_claim("Aspirin reduces risk.")


def test_audit_log_records_everything(offline_pipeline):
    offline_pipeline.verify_claim("Caffeine has a half-life of about 5 hours in healthy adults.")
    records = read_jsonl(offline_pipeline.audit.path)
    assert len(records) == 1
    record = records[0]
    assert {"timestamp", "model_version", "claim", "label", "confidence", "decision", "evidence"} <= set(record)
    assert "verifier=lexical-rules" in record["model_version"]
    assert record["evidence"][0]["text"]
    assert offline_pipeline.audit.tail(5) == records


def test_contrast_perturbations():
    rng = random.Random(0)
    assert perturb_number("no digits here", rng) is None
    changed = perturb_number("It reduces risk by 30 percent.", rng)
    assert changed != "It reduces risk by 30 percent." and "30 " not in changed
    assert perturb_negation("Aspirin is effective.", rng) == "Aspirin is not effective."
    assert perturb_negation("Aspirin is not effective.", rng) == "Aspirin is effective."
    assert perturb_antonym("Statins increase survival.", rng) == "Statins decrease survival."
    assert perturb_antonym("Higher doses work.", rng) == "Lower doses work."


def test_build_contrast_set():
    pairs = [{"id": "1", "claim": "Aspirin is linked to a higher risk of 30 percent.", "document": "doc"}]
    rows = build_contrast_set(pairs, seed=1)
    assert {r["perturbation"] for r in rows} == {"number", "negation", "antonym"}
    assert all(r["claim"] != r["original_claim"] and r["label"] == "REFUTED" for r in rows)
    assert rows == build_contrast_set(pairs, seed=1)


def test_mcp_tools(offline_pipeline):
    pytest.importorskip("mcp")
    from claimguard import mcp_server

    mcp_server.set_pipeline(offline_pipeline)
    source = "Aspirin increases the risk of gastrointestinal bleeding."
    out = mcp_server.verify_claim("Aspirin does not increase the risk of gastrointestinal bleeding.", [source])
    assert out["decision"] == "REFUTED" and out["evidence"] == source
    answer = mcp_server.verify_answer("Aspirin increases the risk of gastrointestinal bleeding. Is it ok?", [source])
    assert answer["n_statements"] == 1 and answer["n_flagged"] == 0
    assert answer["ignored_sentences"] == [{"sentence": "Is it ok?", "reason": "a question is not a statement"}]
    cites = mcp_server.verify_citations([{"sentence": source, "cited_text": source}])
    assert cites["citations"][0]["decision"] == "SUPPORTED"
    assert mcp_server.verify_claim("", None) == {"error": "The claim is empty."}
    assert len(mcp_server.get_audit_log(10)["records"]) == 3


def test_demo_handlers(monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    monkeypatch.setenv("CLAIMGUARD_CONFIG", "configs/offline.yaml")
    monkeypatch.chdir(__import__("pathlib").Path(__file__).resolve().parents[1])
    import importlib

    import app

    importlib.reload(app)
    app.PIPELINE.audit = None  # do not write logs from the tests
    card = app.verify_claim_ui("Tobacco smoking accounts for about 85 percent of lung cancer cases.", "", None, 0.0, 5)
    assert "Supported by the sources" in card and "cg-probs" in card
    assert "Inference time" in card and "Model size" in card
    assert "cg-msg" in app.verify_claim_ui("", "", None, 0.0, 5)  # empty claim -> error message, no crash
    assert "at least 3 words" in app.verify_claim_ui("ok", "", None, 0.0, 5)  # too short to be a claim
    bad_file = tmp_path / "x.pdf"
    bad_file.write_bytes(b"%PDF")
    assert "upload a .txt" in app.verify_claim_ui("Aspirin lowers the risk of heart attack.", "", str(bad_file), 0.0, 5)
    summary, page, rows = app.check_answer_ui(app.ANSWER_EXAMPLE, app.SOURCE_EXAMPLE, None, 0.0)
    assert "5 claims, 3 to review" in summary and len(rows) == 5
    assert "   " and "empty" in app.verify_claim_ui("   ", "", None, 0.0, 5)  # spaces: empty, not "3 words"
    assert "Offline mode" in app.STARTUP_NOTE and "12-document" in app.STARTUP_NOTE  # honest banner
    assert "12 indexed documents" in app.CORPUS_HINT
    assert page.count("class='claim ") == 5 and "Model size" in page
    # the contradicted rate must come back as contradicted, with the source passage in the margin
    assert rows[0][2] == "Contradicted" and "3.45%" in page


def test_summary_never_says_all_supported_when_a_sentence_was_skipped(offline_pipeline, monkeypatch):
    pytest.importorskip("gradio")
    monkeypatch.setenv("CLAIMGUARD_CONFIG", "configs/offline.yaml")
    monkeypatch.chdir(__import__("pathlib").Path(__file__).resolve().parents[1])
    import app

    results = offline_pipeline.verify_answer("Application fees are 900 euros.", ["Application fees are 900 euros."])
    html_out = app.summary_bar(results, [{"sentence": "Thanks!", "reason": "not a factual statement"}])
    assert "All 1 claims are supported" not in html_out and "skipped" in html_out


def test_aggrefact_evaluation_logic(offline_pipeline):
    from claimguard.aggrefact import balanced_accuracy, evaluate_rows, sample_per_dataset

    # half right on each class -> 0.5; all predicted "supported" on a balanced set -> 0.5
    assert balanced_accuracy(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1])) == 0.5
    assert balanced_accuracy(np.array([1, 1, 0, 0]), np.array([1, 1, 1, 1])) == 0.5
    assert balanced_accuracy(np.array([1, 0]), np.array([1, 0])) == 1.0
    doc = "The fixed rate of the loan is 3.45% over 20 years. Application fees are 900 euros."
    rows = [
        {"dataset": "A", "doc": doc, "claim": "The fixed rate of the loan is 3.45% over 20 years.", "label": 1},
        {"dataset": "A", "doc": doc, "claim": "The fixed rate of the loan is 4.35% over 20 years.", "label": 0},
        {"dataset": "B", "doc": doc, "claim": "Application fees are 900 euros.", "label": 1},
    ]
    assert len(sample_per_dataset(rows, per_dataset=1)) == 2
    out = evaluate_rows(offline_pipeline, rows)
    assert out["n"] == 3 and set(out["by_dataset"]) == {"A", "B"}
    assert out["by_dataset"]["A"]["balanced_accuracy"] == 1.0


def test_empty_evidence_is_invalid_not_a_confident_nei(offline_pipeline):
    result = offline_pipeline.verify_with_evidence("Aspirin increases the risk of bleeding.", ["", "   "])
    assert result.decision == "INVALID" and result.confidence == 0.0
    batch = offline_pipeline.verify_citations(
        [
            {"sentence": "   ", "cited_text": "Aspirin increases the risk of bleeding."},
            {"sentence": "Aspirin increases bleeding.", "cited_text": 5},
            "not a dict",
            {"sentence": "Aspirin increases bleeding.", "cited_text": "Aspirin increases the risk of bleeding."},
        ]
    )
    assert [r.decision for r in batch[:3]] == ["INVALID"] * 3
    assert batch[3].label == "SUPPORTED"


def test_audit_can_keep_only_fingerprints(tmp_path):
    from claimguard.audit import AuditLogger

    result = {
        "claim": "The rate is 4.35%.",
        "label": "REFUTED",
        "confidence": 0.9,
        "decision": "REFUTED",
        "evidence": [{"source": "sheet", "text": "The rate is 3.45%.", "probs": [0.1, 0.8, 0.1]}],
    }
    private = AuditLogger(tmp_path / "a.jsonl", store_text=False).log(result)
    assert private["claim"].startswith("sha256:") and "4.35" not in json.dumps(private)
    assert AuditLogger(tmp_path / "b.jsonl", store_text=True).log(result)["claim"] == "The rate is 4.35%."
