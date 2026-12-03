"""Download my fine-tuned verifier into models/verifier and check it.

    python scripts/download_weights.py            # repo read from models/verifier.sha256
    python scripts/download_weights.py --repo <hf-user>/claimguard-verifier

The sha256 of model.safetensors must match models/verifier.sha256 (written when I uploaded it),
so the demo, the MCP server and the Docker image run exactly the checkpoint of the report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_weights import sha256  # noqa: E402

CHECK = Path("models/verifier.sha256")


def main() -> None:
    """Download the verifier from the hub and check its sha256."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--out", default="models/verifier")
    args = parser.parse_args()
    expected, repo = None, args.repo
    if CHECK.exists():
        lines = CHECK.read_text().split("\n")
        expected = lines[0].split()[0]
        repo = repo or lines[1].strip()
    if not repo:
        raise SystemExit(
            "No repo given and models/verifier.sha256 is missing: use --repo <hf-user>/claimguard-verifier"
        )
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, local_dir=args.out)
    got = sha256(Path(args.out) / "model.safetensors")
    if expected and got != expected:
        raise SystemExit(f"sha256 mismatch: expected {expected}, got {got}")
    print(f"verifier downloaded to {args.out} (sha256 {got[:12]}{', checked' if expected else ''})")


if __name__ == "__main__":
    main()
