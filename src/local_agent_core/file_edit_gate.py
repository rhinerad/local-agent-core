"""Approval gate for agent file edits, bound to the exact proposed content.

The approval key is sha256(path + NUL + content). Approving one edit does not
approve a different edit to the same file, or the same text written to a
different file. Each approval is used up by one write.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

HISTORY_LIMIT = 30
METADATA_VALUE_LIMIT = 500


class FileEditGateError(ValueError):
    """Unknown request id or bad input."""


def edit_key(path: str | Path, content: str) -> str:
    raw = f"{path}\0{content}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class FileEditGate:
    def __init__(self, state_path: Path) -> None:
        self.state_path = Path(state_path)
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        if not isinstance(state, dict):
            state = {}
        for name in ("pending", "approved", "history"):
            if not isinstance(state.get(name), list):
                state[name] = []
        return state

    def _save(self, state: dict) -> None:
        state["updated_at"] = time.time()
        _atomic_write(self.state_path, json.dumps(state, indent=2))

    def snapshot(self) -> dict:
        with self._lock:
            return self._load()

    def request(self, path: str | Path, content: str, metadata: dict | None = None,
                *, consume: bool = True) -> dict:
        """Check for an approval of this exact edit, or queue one for review.

        ``consume=False`` only checks; it does not spend the approval.
        """
        if not isinstance(content, str):
            raise FileEditGateError("content must be a string")
        key = edit_key(path, content)
        with self._lock:
            state = self._load()
            if key in state["approved"]:
                if consume:
                    state["approved"].remove(key)
                    self._save(state)
                return {"granted": True, "consumed": consume, "key": key}
            for item in state["pending"]:
                if item.get("key") == key:
                    return {"granted": False, "request": item, "key": key}
            item = {
                "id": "edit_" + uuid.uuid4().hex[:12],
                "path": str(path),
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "chars": len(content),
                "key": key,
                "created_at": time.time(),
            }
            if isinstance(metadata, dict):
                item["metadata"] = {
                    str(k): str(v)[:METADATA_VALUE_LIMIT] for k, v in metadata.items()
                }
            state["pending"].append(item)
            self._save(state)
            return {"granted": False, "request": item, "key": key}

    def decide(self, request_id: str, approve: bool) -> dict:
        with self._lock:
            state = self._load()
            item = next((x for x in state["pending"] if x.get("id") == str(request_id)), None)
            if item is None:
                raise FileEditGateError("file-edit request not found")
            state["pending"] = [x for x in state["pending"] if x is not item]
            item["decision"] = "approved" if approve else "denied"
            item["decided_at"] = time.time()
            if approve:
                state["approved"].append(item["key"])
            state["history"] = ([item] + state["history"])[:HISTORY_LIMIT]
            self._save(state)
            return item

    def write_if_approved(self, path: Path, content: str) -> dict:
        """Write the file only if this exact edit was approved. Spends the approval."""
        result = self.request(path, content)
        if result["granted"]:
            _atomic_write(Path(path), content)
        return result
