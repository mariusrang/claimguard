"""Publish my fine-tuned verifier on the Hugging Face hub (run once, by me, with my own token).

    huggingface-cli login            # or: export HF_TOKEN=...   (never written in the repo)
    python scripts/upload_weights.py --repo <hf-user>/claimguard-verifier --folder models/verifier

It uploads the folder (model.safetensors, config, tokenizer) and writes models/verifier.sha256,
which is committed so that scripts/download_weights.py can check the downloaded file.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    """Hex sha256 of a file, read by blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Upload the folder to the hub and write models/verifier.sha256."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="<hf-user>/claimguard-verifier")
    parser.add_argument("--folder", default="models/verifier")
    args = parser.parse_args()
    from huggingface_hub import HfApi

    folder = Path(args.folder)
    weights = folder / "model.safetensors"
    assert weights.exists(), f"{weights} not found: unzip the session-2 verifier.zip into models/ first"
    api = HfApi()  # uses the token of `huggingface-cli login` or the HF_TOKEN variable
    api.create_repo(args.repo, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        folder_path=str(folder),
        commit_message="ClaimGuard verifier: DeBERTa-v3-base NLI fine-tuned on SciFact (seed 13)",
    )
    Path("models/verifier.sha256").write_text(f"{sha256(weights)}  model.safetensors\n{args.repo}\n")
    print(f"uploaded to https://huggingface.co/{args.repo} ; commit models/verifier.sha256")


if __name__ == "__main__":
    main()
