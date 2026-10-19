"""Download quarantine: fetched bytes are held until a person approves them.

Each download is stored under its sha256 digest. The stored bytes are never
replaced; every state change is appended to a per-item log. ``release`` copies
the bytes out only when the item is approved and its digest still matches.
Nothing here deletes a quarantined item.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

STATES = frozenset({"held", "approved", "rejected"})


class QuarantineError(ValueError):
    """Bad digest, unknown item, or release of an unapproved item."""


def require_digest(digest: str) -> str:
    text = str(digest).strip().lower()
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise QuarantineError("digest must be 64 hexadecimal characters")
    return text


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class QuarantineStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, digest: str) -> Path:
        return self.root / require_digest(digest)

    def _log(self, item_dir: Path, record: dict) -> None:
        with (item_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": time.time(), **record}, sort_keys=True) + "\n")

    def put(self, body: bytes, *, source: str, expected_digest: str | None = None) -> str:
        """Store downloaded bytes in the held state. Returns the digest."""
        digest = hashlib.sha256(body).hexdigest()
        if expected_digest is not None and require_digest(expected_digest) != digest:
            raise QuarantineError("downloaded bytes do not match the expected digest")
        item = self._dir(digest)
        item.mkdir(parents=True, exist_ok=True)
        payload = item / "body.bin"
        if payload.exists():
            # A repeat download adds provenance; the stored bytes stay as they are.
            self._log(item, {"event": "duplicate", "source": str(source)})
            return digest
        tmp = item / f"body.bin.{os.getpid()}.tmp"
        tmp.write_bytes(body)
        os.replace(tmp, payload)
        self._log(item, {"event": "stored", "source": str(source), "bytes": len(body)})
        self._set_state(item, "held", reviewer="", reason="new download")
        return digest

    def _set_state(self, item: Path, state: str, *, reviewer: str, reason: str) -> None:
        (item / "state.txt").write_text(state, encoding="utf-8")
        self._log(item, {"event": "state", "state": state,
                         "reviewer": str(reviewer), "reason": str(reason)[:500]})

    def state(self, digest: str) -> str:
        item = self._dir(digest)
        try:
            value = (item / "state.txt").read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise QuarantineError("item not found") from exc
        return value if value in STATES else "held"

    def decide(self, digest: str, approve: bool, *, reviewer: str, reason: str = "") -> str:
        if not str(reviewer).strip():
            raise QuarantineError("a reviewer name is required")
        item = self._dir(digest)
        if not (item / "body.bin").is_file():
            raise QuarantineError("item not found")
        new_state = "approved" if approve else "rejected"
        self._set_state(item, new_state, reviewer=reviewer, reason=reason)
        return new_state

    def release(self, digest: str, dest_dir: Path) -> Path:
        """Copy an approved item out of quarantine after re-checking its hash."""
        digest = require_digest(digest)
        item = self._dir(digest)
        if self.state(digest) != "approved":
            raise QuarantineError("item is not approved")
        payload = item / "body.bin"
        if _sha256_file(payload) != digest:
            raise QuarantineError("stored bytes changed since download")
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / digest
        shutil.copyfile(payload, target)
        self._log(item, {"event": "released"})
        return target

    def events(self, digest: str) -> list[dict]:
        path = self._dir(digest) / "events.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
