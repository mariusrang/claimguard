"""Replay every case shown in the video with the real system, and keep a dated record.

Run it on the day of filming, before recording, with the same setup as the demo:

    python scripts/demo_check.py              # -> results/demo_check_<date>.json

It prints one line per case with the verdict and its confidence, and fails if the fine-tuned
verifier is not loaded (public fallback), so the video never shows a different model than the
report. The JSON file is the audit trace of what the demo answered that day.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


CLAIMS = {
    "clip10_insomnia": "Insomnia can be effectively treated with cognitive behavioral therapy.",
    "clip10_cdca_increases": "Chenodeosycholic acid treatment increases whole-body energy expenditure.",
    "clip10_cdca_reduces": "Chenodeosycholic acid treatment reduces whole-body energy expenditure.",
    "clip11_aspirin_pge2": "Aspirin inhibits the production of PGE2.",
}
EXTRA_SENTENCE = "You need a personal contribution of 10,000 euros. Thanks!"


def short(result) -> dict:
    return {
        "claim": result.claim,
        "decision": result.decision,
        "label": result.label,
        "confidence": round(float(result.confidence), 3),
        "note": getattr(result, "note", "") or "",
    }


def main() -> None:
    import app  # the very pipeline the demo uses (same config, same weights)

    pipeline = app.PIPELINE
    ANSWER_EXAMPLE, SOURCE_EXAMPLE = app.ANSWER_EXAMPLE, app.SOURCE_EXAMPLE
    version = pipeline.model_version
    if "PUBLIC_FALLBACK" in version or "lexical" in version or len(pipeline.corpus) < 5000:
        raise SystemExit(f"Not the system of the report ({version}): run `make weights` and `make data` first.")
    out = {"date": dt.datetime.now().isoformat(timespec="seconds"), "model_version": version, "cases": {}}
    for name, claim in CLAIMS.items():
        out["cases"][name] = short(pipeline.verify_claim(claim))
    answer = ANSWER_EXAMPLE + "\n" + EXTRA_SENTENCE
    out["cases"]["clip12_mortgage_answer"] = {
        "sentences": [short(r) for r in pipeline.verify_answer(answer, [SOURCE_EXAMPLE])],
        "skipped": pipeline.ignored_sentences(answer),
    }
    # the hard cases of the example menu (not filmed): recorded so the README states what they give
    for name, claim, src in app.HARD_CASES:
        sources = [block.strip() for block in src.split("\n\n") if block.strip()]
        out["cases"]["hard_" + name.split(": ", 1)[1].replace(" ", "_")] = short(pipeline.verify_claim(claim, sources))
    path = ROOT / f"results/demo_check_{dt.date.today().isoformat()}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, case in out["cases"].items():
        for r in case.get("sentences", [case]):
            print(f"{name:24s} {r['decision']:12s} {r['confidence']:.2f}  {r['claim'][:70]}")
    print(f"\nmodel: {version}\nsaved: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
