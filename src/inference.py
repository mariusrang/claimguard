"""Inference entry point (file asked by the course guidelines: src/inference.py).

    python src/inference.py "Statins reduce LDL cholesterol."                        # against SciFact
    python src/inference.py "The fee is 900 euros." --source "Fees are 900 euros."   # against your text
    python src/inference.py --answer answer.txt --source-file doc.txt                # a whole LLM answer
    CLAIMGUARD_CONFIG=configs/offline.yaml python src/inference.py "..."             # no model download

Prints one JSON verdict per claim (decision, confidence, best passage, note). The pipeline is
claimguard.pipeline.ClaimGuard; the demo (app.py) and the MCP server use the same object.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from claimguard.pipeline import ClaimGuard, ClaimResult, build_pipeline
from claimguard.utils import load_config


def load(config: str | None = None) -> ClaimGuard:
    """Build the pipeline of `config` (default: $CLAIMGUARD_CONFIG or configs/config.yaml)."""
    return build_pipeline(load_config(config or os.environ.get("CLAIMGUARD_CONFIG", "configs/config.yaml")))


def summary(result: ClaimResult) -> dict:
    """Short JSON view of a verdict (the full record is in the audit log)."""
    best = max(result.evidence, key=lambda e: max(e.probs[0], e.probs[1]), default=None)
    return {
        "claim": result.claim,
        "decision": result.decision,
        "label": result.label,
        "confidence": round(result.confidence, 3),
        "evidence": best.text if best else None,
        "source": best.source if best else None,
        "note": result.note,
    }


def main() -> None:
    """Command line: verify one claim or a whole answer and print one JSON line per claim."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("claim", nargs="?")
    parser.add_argument("--answer", help="text file with a whole answer to check sentence by sentence")
    parser.add_argument("--source", action="append", help="source document as text (repeatable)")
    parser.add_argument("--source-file", action="append", help="source document as a file (repeatable)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    sources = list(args.source or []) + [Path(p).read_text(encoding="utf-8") for p in args.source_file or []]
    pipeline = load(args.config)
    if args.answer:
        results = pipeline.verify_answer(Path(args.answer).read_text(encoding="utf-8"), sources or None)
    elif args.claim:
        results = [pipeline.verify_claim(args.claim, sources or None)]
    else:
        parser.error("give a claim or --answer")
    for r in results:
        print(json.dumps(summary(r), ensure_ascii=False))


if __name__ == "__main__":
    main()
