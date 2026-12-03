"""Evaluation entry point (file asked by the course guidelines: src/evaluation.py).

    python src/evaluation.py retrieval   --config configs/config.yaml   # A1: recall@k, precision@k, MRR
    python src/evaluation.py calibration --config configs/config.yaml   # choices made on dev (k, aggregation, T, threshold)
    python src/evaluation.py pipeline    --config configs/config.yaml   # main table + ablations + McNemar
    python src/evaluation.py given --dataset climate                    # given-evidence test sets
    python scripts/reanalysis.py                                        # CPU re-analyses of the saved predictions

Metrics (macro-F1, FEVER score, evidence F1, ECE, risk-coverage, bootstrap intervals,
McNemar and permutation tests) are in claimguard.metrics, claimguard.calibrate and
claimguard.stats; the command line is scripts/evaluate.py, to which this file forwards.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from claimguard.calibrate import expected_calibration_error, risk_coverage_curve  # noqa: F401  (public API)
from claimguard.metrics import accuracy, fever_score, macro_f1  # noqa: F401  (public API)
from claimguard.stats import bootstrap_ci, mcnemar_test  # noqa: F401  (public API)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"

if __name__ == "__main__":
    sys.argv[0] = str(SCRIPT)
    runpy.run_path(str(SCRIPT), run_name="__main__")
