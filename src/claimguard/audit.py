"""Audit log: every verdict is appended to a JSONL file.

In a regulated company (a bank for example) "the tool said it was fine" is not
enough: they want to know which claim, which evidence, which score, which
decision, when, and with which model version. One JSON object per line makes
it easy to export or to load in pandas later.

On a shared instance the texts people type may be private: set CLAIMGUARD_AUDIT_TEXT=0 to keep
only a SHA-256 fingerprint of each claim and passage (enough to match a verdict to a text you
still have, not enough to read it), and CLAIMGUARD_AUDIT_TAB=0 to hide the audit tab of the app.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from claimguard.utils import read_jsonl


class AuditLogger:
    """Append-only JSONL logger (thread-safe because Gradio and MCP can be concurrent)."""

    def __init__(self, path: str | Path, model_version: str = "", store_text: bool | None = None) -> None:
        """Create the folder of the JSONL log if needed."""
        self.path = Path(path)
        self.model_version = model_version
        if store_text is None:
            store_text = os.environ.get("CLAIMGUARD_AUDIT_TEXT", "1") != "0"
        self.store_text = store_text
        self._lock = threading.Lock()

    def _text(self, text: str) -> str:
        """The text itself, or only its fingerprint when texts must not be stored."""
        if self.store_text:
            return text
        return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def log(self, result: dict, mode: str = "verify_claim") -> dict:
        """Write one verdict. `result` is ClaimResult.to_dict()."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "model_version": result.get("model_version") or self.model_version,
            "claim": self._text(result["claim"]),
            "label": result["label"],
            "confidence": round(float(result["confidence"]), 4),
            "decision": result["decision"],
            "threshold": result.get("threshold", 0.0),
            "top_k": result.get("top_k", 0),
            "note": result.get("note", ""),
            "evidence": [
                {
                    "source": e["source"],
                    "text": self._text(e["text"]),
                    "probs": [round(float(p), 4) for p in e["probs"]],
                }
                for e in result.get("evidence", [])
            ],
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def tail(self, n: int = 20) -> list[dict]:
        """Last n records (empty list if nothing was logged yet)."""
        if not self.path.exists():
            return []
        return read_jsonl(self.path)[-n:]
