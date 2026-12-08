"""Build (and optionally push) the Hugging Face Space of the demo.

    python scripts/make_space.py                         # -> <temp>/claimguard_hf_space, nothing sent
    python scripts/make_space.py --push                  # same, then upload to mariusrang/claimguard
    python scripts/make_space.py --push --space <user>/<name>

The Space is a Docker Space built from this repository's own Dockerfile, with FULL=1 as the
default, so it runs the system of the report: SciFact, my fine-tuned verifier downloaded from the
hub with its sha256 check, BGE-small and MiniLM. The dense index of the 5,183 abstracts is
computed during the build, so the Space starts without re-encoding the corpus. It runs on the free
CPU hardware (2 vCPU): about 6 s per claim, as measured on a laptop CPU in the report.

Only files tracked by git are copied: no token, no local weights, no logs, no audit log.
To push, log in once with `huggingface-cli login` (a token with write access). The token stays in
your Hugging Face cache; it is never written to this repository.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# outside the project (and outside OneDrive, which locks folders while it syncs them)
OUT = Path(tempfile.gettempdir()) / "claimguard_hf_space"
SPACE = "mariusrang/claimguard"

HEADER = """---
title: ClaimGuard
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Check a claim against evidence, with the passage shown
---

# ClaimGuard: claim verification with evidence

Live demo of [ClaimGuard](https://github.com/mariusrang/claimguard), my final project for the NLP
and LLM course (CentraleSupélec, 2026). It checks one claim against the 5,183 SciFact abstracts or
against your own documents, and answers SUPPORTED, CONTRADICTED, NOT ENOUGH INFO or UNSURE, always
with the passage it read.

- Free CPU hardware: about 6 seconds per claim. The first request after a pause also wakes the Space.
- The verifier is the checkpoint of the report
  ([mariusrang/claimguard-verifier](https://huggingface.co/mariusrang/claimguard-verifier)),
  checked by its SHA-256 at build time.
- It measures faithfulness to the documents, not truth.
- The audit log of this public instance stores fingerprints, not the text you type.

Code, report and results: https://github.com/mariusrang/claimguard
"""


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def build() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT, ignore_errors=True)
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"Could not empty {OUT}: delete it by hand and run again")
    keep = ("src/", "configs/", "data/sample/", "data/french_bank/", "data/scripts/", "models/", "scripts/")
    files = [f for f in tracked_files() if f.startswith(keep) or f in (
        "app.py", "pyproject.toml", "requirements-lock.txt", "LICENSE", "Dockerfile")]
    for rel in files:
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    # the Space builds the full system by default; the audit log keeps fingerprints only
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    if "ARG FULL=0" not in docker:
        raise SystemExit("Dockerfile changed: 'ARG FULL=0' not found, check make_space.py")
    docker = docker.replace("ARG FULL=0", "ARG FULL=1")
    env = "HF_HOME=/app/.cache/huggingface \\\n    CLAIMGUARD_CONFIG=configs/config.yaml\n"
    if env not in docker:
        raise SystemExit("Dockerfile changed: ENV block not found, check make_space.py")
    docker = docker.replace(env, env.replace("config.yaml\n", "config.yaml \\\n    CLAIMGUARD_AUDIT_TEXT=0\n"), 1)
    (OUT / "Dockerfile").write_text(docker, encoding="utf-8")
    # the image copies README.md (pip install -e . reads it): the Space card doubles as that file
    (OUT / "README.md").write_text(HEADER, encoding="utf-8")
    print(f"{len(files)} tracked files copied to {OUT}")
    return OUT


def push(folder: Path, space: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=space, repo_type="space",
                      commit_message="ClaimGuard demo (full system, built from the GitHub repository)")
    print(f"pushed: https://huggingface.co/spaces/{space}  (the first build takes about 15 to 25 minutes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--space", default=SPACE)
    args = parser.parse_args()
    folder = build()
    if args.push:
        push(folder, args.space)


if __name__ == "__main__":
    main()
