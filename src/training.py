"""Training entry point (file asked by the course guidelines: src/training.py).

    python src/training.py                       # fine-tune the verifier (configs/train_verifier.yaml)
    python src/training.py --all-seeds           # the 3 seeds of the report
    python src/training.py --sweep               # learning rate x epochs grid on dev

The training loop itself (AdamW, linear warm-up and decay, best epoch on dev macro-F1, no
HF Trainer) is in claimguard.verify.train; the command line is scripts/train_verifier.py.
This file forwards its arguments to it.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from claimguard.verify.train import build_training_pairs, evaluate_pairs, train_verifier  # noqa: F401  (public API)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_verifier.py"

if __name__ == "__main__":
    sys.argv[0] = str(SCRIPT)
    runpy.run_path(str(SCRIPT), run_name="__main__")
