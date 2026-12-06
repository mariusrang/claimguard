"""A7: how many sentences per passage should the verifier read? (follow-up of Section 4.4)

The oracle showed that the extra sentences picked next to the gold one mislead the verifier.
This ablation checks whether a usable change, fewer sentences per passage, helps without any
oracle. Everything else is the main system (k, aggregation, T and threshold of the report).

    python scripts/sentences_ablation.py collect --n 1 2 5   # full system, ~25 min per value on CPU
    python scripts/sentences_ablation.py analyse             # -> results/sentences_ablation.json

n = 3 is the main run (results/predictions.jsonl). The values 1, 2 and 5 are not chosen on test:
they are reported side by side, and a change of the default would have to be chosen on dev.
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

from claimguard.stats import mcnemar_test  # noqa: E402
from claimguard.utils import read_jsonl, save_json  # noqa: E402


def records_path(n: int) -> Path:
    return ROOT / ("results/predictions.jsonl" if n == 3 else f"results/predictions_sentences{n}.jsonl")


def cmd_collect(args: argparse.Namespace) -> None:
    from claimguard.data import load_scifact
    from claimguard.pipeline import build_pipeline
    from claimguard.utils import load_config

    cfg = load_config(ROOT / "configs/config.yaml")
    cfg["calibration"] = {**cfg.get("calibration", {}), "temperature": 1.0, "threshold": 0.0}
    pipeline = build_pipeline(cfg)
    if "PUBLIC_FALLBACK" in pipeline.model_version or "lexical" in pipeline.model_version:
        raise SystemExit(f"Not the system of the report ({pipeline.model_version}): run `make weights` first.")
    pipeline.top_k = max(ev.K_GRID)
    _, test = load_scifact(cfg["data"]["dir"], "test")
    test = test[: args.limit]
    for n in args.n:
        pipeline.n_sentences = n
        print(f"n_sentences = {n} ...")
        records = ev.collect(pipeline, test)
        path = records_path(n)
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        print(f"-> {path.relative_to(ROOT)}")


def cmd_analyse(_args: argparse.Namespace) -> None:
    calib = json.loads((ROOT / "results/calibration.json").read_text(encoding="utf-8"))
    k, agg, t = calib["chosen_on_dev"]["top_k"], calib["chosen_on_dev"]["aggregation"], calib["temperature"]
    base = ev.score(read_jsonl(records_path(3)), k, agg, t)
    base_ok = base["pred"] == base["gold"]
    out = {"setting": {"k": k, "aggregation": agg, "temperature": t}, "by_n_sentences": {}}
    for n in (1, 2, 3, 5):
        path = records_path(n)
        if not path.exists():
            continue
        records = read_jsonl(path)
        s = ev.score(records, k, agg, t)
        ok = s["pred"] == s["gold"]
        with_evidence = np.array([bool(r["gold_evidence"]) for r in records])
        entry = {
            "macro_f1": round(float(ev.macro_f1(s["gold"], s["pred"])), 3),
            "accuracy": round(float(ok.mean()), 3),
            "accuracy_claims_with_evidence": round(float(ok[with_evidence].mean()), 3),
            "accuracy_nei_claims": round(float(ok[~with_evidence].mean()), 3),
        }
        if n != 3:
            b = int((base_ok & ~ok).sum())  # right with 3 sentences, wrong with n
            c = int((~base_ok & ok).sum())
            entry["vs_n3"] = {"fixed": c, "broken": b, "mcnemar_p": float(mcnemar_test(base_ok, ok)["p_value"])}
        out["by_n_sentences"][str(n)] = entry
    save_json(ROOT / "results/sentences_ablation.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--n", type=int, nargs="+", default=[1, 2, 5])
    c.add_argument("--limit", type=int, default=None, help="first N test claims only (quick check)")
    c.set_defaults(func=cmd_collect)
    sub.add_parser("analyse").set_defaults(func=cmd_analyse)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
