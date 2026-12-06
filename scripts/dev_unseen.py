"""Would the dev choices change if dev were split by cited abstract? (point 4 of the corrections)

Dev is split by claim, so 70 of its 122 claims cite an abstract that a training claim also
cites, which makes dev easier than test. Re-splitting dev by abstract would mean retraining. This
script asks a cheaper, direct question: if I had tuned only on the 52 dev claims whose cited
abstracts are unseen in training, would k, the aggregation, T and the threshold be different,
and would the test scores move?

    python scripts/dev_unseen.py collect   # full system on the 122 dev claims (~10 min on CPU)
                                           # -> results/predictions_dev.jsonl
    python scripts/dev_unseen.py analyse   # CPU, seconds -> results/dev_unseen.json

The verifier itself still chose its best epoch on the claim-split dev: this measures the tuning
of the pipeline, not of the training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import evaluate as ev  # noqa: E402

from claimguard.calibrate import alert_metrics  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402

DATA = ROOT / "data/processed/scifact"
DEV_RECORDS = ROOT / "results/predictions_dev.jsonl"


def cited(claim: dict) -> set[str]:
    return {str(d) for d in (claim.get("cited_doc_ids") or [])} | {str(d) for d in (claim.get("evidence") or {})}


def unseen_dev_ids() -> set[str]:
    train = read_jsonl(DATA / "claims_train.jsonl")
    seen = set().union(*(cited(c) for c in train))
    return {str(c["id"]) for c in read_jsonl(DATA / "claims_dev.jsonl") if not cited(c) & seen}


def cmd_collect(_args) -> None:
    from claimguard.data import load_scifact
    from claimguard.pipeline import build_pipeline
    from claimguard.utils import load_config

    cfg = load_config(ROOT / "configs/config.yaml")
    cfg["calibration"] = {"temperature": 1.0, "threshold": 0.0}  # raw model, as in cmd_calibration
    pipeline = build_pipeline(cfg)
    if "PUBLIC_FALLBACK" in pipeline.model_version or "lexical" in pipeline.model_version:
        raise SystemExit(f"Not the system of the report ({pipeline.model_version}): run `make weights` first.")
    pipeline.top_k = max(ev.K_GRID)
    _, dev = load_scifact(cfg["data"]["dir"], "dev")
    records = ev.collect(pipeline, dev)
    DEV_RECORDS.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    print(f"-> {DEV_RECORDS.relative_to(ROOT)} ({len(records)} claims)")


def threshold_on(records: list[dict], k: int, strategy: str, temperature: float, target: float = 0.9) -> float:
    s = ev.score(records, k, strategy, temperature)
    for t in np.arange(0.40, 0.96, 0.05):
        m = alert_metrics(s["pred"], s["gold"], s["conf"], float(t))
        if m["n_alerts"] > 0 and m["alert_precision"] >= target:
            return round(float(t), 2)
    return 0.0


def setting(records: list[dict], test: list[dict]) -> dict:
    choice = ev.tune_on_dev(records)
    k, strategy, temperature = choice["top_k"], choice["aggregation"], choice["temperature"]
    threshold = threshold_on(records, k, strategy, temperature)
    s = ev.score(test, k, strategy, temperature)
    alerts = alert_metrics(s["pred"], s["gold"], s["conf"], threshold)
    return {
        "n_dev": len(records),
        "top_k": k,
        "aggregation": strategy,
        "temperature": round(temperature, 3),
        "threshold": threshold,
        "dev_macro_f1": round(choice["dev_macro_f1"], 3),
        "test_macro_f1": round(ev.macro_f1(s["gold"], s["pred"]), 3),
        "test_coverage": round(float((s["conf"] >= threshold).mean()), 3),
        "test_alert_precision": round(alerts["alert_precision"], 3),
    }


def cmd_analyse(_args) -> None:
    dev = read_jsonl(DEV_RECORDS)
    test = read_jsonl(ROOT / "results/predictions.jsonl")
    unseen = unseen_dev_ids()
    dev_unseen = [r for r in dev if str(r["claim_id"]) in unseen]
    dev_seen = [r for r in dev if str(r["claim_id"]) not in unseen]
    calib = json.loads((ROOT / "results/calibration.json").read_text(encoding="utf-8"))["chosen_on_dev"]
    k, strategy, temperature = calib["top_k"], calib["aggregation"], calib["temperature"]

    def f1(records: list[dict]) -> float:
        s = ev.score(records, k, strategy, temperature)
        return round(ev.macro_f1(s["gold"], s["pred"]), 3)

    out = {
        "protocol": "Dev claims split by whether a cited abstract is also cited by a training claim. The pipeline "
        "settings (k, aggregation, T, threshold) are chosen on all dev and on the unseen part only; both "
        "settings are then scored on the same test predictions. The verifier's epoch was chosen on the full dev.",
        "dev_macro_f1_with_report_setting": {
            "seen_abstracts": {"n": len(dev_seen), "macro_f1": f1(dev_seen)},
            "unseen_abstracts": {"n": len(dev_unseen), "macro_f1": f1(dev_unseen)},
        },
        "tuned_on_all_dev": setting(dev, test),
        "tuned_on_unseen_dev_only": setting(dev_unseen, test),
    }
    save_json(ROOT / "results/dev_unseen.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["collect", "analyse"])
    args = parser.parse_args()
    {"collect": cmd_collect, "analyse": cmd_analyse}[args.command](args)


if __name__ == "__main__":
    main()
