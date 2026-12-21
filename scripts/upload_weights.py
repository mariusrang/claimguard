"""Publish my fine-tuned verifier on the Hugging Face hub (run once, by me, with my own token).

    huggingface-cli login            # or: export HF_TOKEN=...   (never written in the repo)
    python scripts/upload_weights.py --repo <hf-user>/claimguard-verifier --folder models/verifier
    python scripts/upload_weights.py --repo <hf-user>/claimguard-verifier --card-only   # only the model card

--card (default: docs/model_card_verifier.md) is uploaded as the README.md of the hub repo, so the
model page says what the checkpoint is, how it was trained, its scores and its limits.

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
    parser.add_argument("--card", default="docs/model_card_verifier.md", help="model card, uploaded as README.md")
    parser.add_argument("--card-only", action="store_true", help="update the model card and nothing else")
    parser.add_argument("--no-sha", action="store_true", help="do not write models/verifier.sha256 (other models)")
    args = parser.parse_args()
    from huggingface_hub import HfApi

    api = HfApi()  # uses the token of `huggingface-cli login` or the HF_TOKEN variable
    if args.card:
        api.create_repo(args.repo, exist_ok=True)
        api.upload_file(path_or_fileobj=args.card, path_in_repo="README.md", repo_id=args.repo,
                        commit_message="model card")
        print(f"model card uploaded to https://huggingface.co/{args.repo}")
    if args.card_only:
        return

    folder = Path(args.folder)
    weights = folder / "model.safetensors"
    assert weights.exists(), f"{weights} not found: unzip the session-2 verifier.zip into models/ first"
    api.create_repo(args.repo, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        folder_path=str(folder),
        commit_message="ClaimGuard verifier: DeBERTa-v3-base NLI fine-tuned on SciFact (seed 13)",
    )
    if args.no_sha:
        print(f"uploaded to https://huggingface.co/{args.repo}")
        return
    Path("models/verifier.sha256").write_text(f"{sha256(weights)}  model.safetensors\n{args.repo}\n")
    print(f"uploaded to https://huggingface.co/{args.repo} ; commit models/verifier.sha256")


if __name__ == "__main__":
    main()
