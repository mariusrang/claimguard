"""Preprocessing entry point (file asked by the course guidelines: src/preprocessing.py).

    python src/preprocessing.py            # download SciFact + Climate-FEVER, split, preprocess, contrast set

The code lives in the package: claimguard.data (loading, train/dev split), claimguard.text
(sentence splitter, tokenizer, numbers) and data/scripts/ (download.py, preprocess.py,
build_contrast_set.py). This file chains them, like `make data`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from claimguard.data import load_claims, load_corpus, parse_scifact_claim  # noqa: F401  (public API)
from claimguard.text import extract_numbers, split_sentences, tokenize  # noqa: F401  (public API)

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["data/scripts/download.py"],
    ["data/scripts/preprocess.py", "--raw", "data/raw/scifact", "--out", "data/processed/scifact"],
    ["data/scripts/preprocess.py", "--raw", "data/sample", "--out", "data/processed/sample"],
    ["data/scripts/build_contrast_set.py", "--data", "data/processed/scifact"],
]


def main() -> None:
    """Run every data step in order (stops at the first error)."""
    for step in STEPS:
        print("$ python", " ".join(step), flush=True)
        subprocess.run([sys.executable, *step], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
