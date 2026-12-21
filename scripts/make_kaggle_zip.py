"""Zip what a Kaggle session needs, to upload as the `claimguard-code` dataset.

    python scripts/make_kaggle_zip.py            # -> claimguard_code.zip (in the temp folder)

It takes the files tracked by git (the code, the configs, the results of the report) plus a
few files that are not in git but that session 7 needs on Kaggle:
- models/selector/            the sentence picker fine-tuned on CPU (90 MB)
- results/session7*.json(l)   the retrieval cache and the logits already computed on CPU
It leaves out models/verifier (740 MB): Kaggle downloads it from the hub when it needs it.
The zip is written in the temp folder, not in OneDrive (OneDrive locks files while it syncs).
"""

from __future__ import annotations

import subprocess
import tempfile
import zipfile
from pathlib import Path

EXTRA = ["models/selector", "results/session7.json", "results/session7_retrieved.json"]
EXTRA_GLOBS = ["results/session7_logits_*.jsonl"]


def main() -> None:
    """Write the zip and print where it is."""
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    files = [Path(f) for f in tracked if f and Path(f).is_file()]

    for item in EXTRA:
        p = Path(item)
        files += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else ([p] if p.exists() else [])
    for pattern in EXTRA_GLOBS:
        files += sorted(Path(".").glob(pattern))

    out = Path(tempfile.gettempdir()) / "claimguard_code.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(files)):
            z.write(f, f"claimguard/{f.as_posix()}")

    size = out.stat().st_size / 1e6
    print(f"{len(set(files))} files, {size:.0f} MB -> {out}")
    print("Kaggle: Datasets -> New Dataset (or New Version of claimguard-code) -> upload this zip")


if __name__ == "__main__":
    main()
