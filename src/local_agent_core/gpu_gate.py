"""Human approval gate for GPU work.

The default mode is ``ask``: an idle GPU is never treated as permission to
load a model. Each request names a workload key. An approval for that key is
used up by the next matching request, so the next load has to ask again.

Modes:
    ask    every load needs a one-time approval (default)
    allow  operator has allowed all loads
    block  every load is refused

State is a small JSON file so a separate UI process can show and decide
pending requests.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

VALID_MODES = frozenset({"ask", "allow", "block"})
HISTORY_LIMIT = 30
DETAIL_LIMIT = 500


class GpuGateError(ValueError):
    """Bad mode, bad decision, or unknown request id."""


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class GpuGate:
    def __init__(self, state_path: Path) -> None:
        self.state_path = Path(state_path)
        self._lock = threading.Lock()

    def _blank(self) -> dict:
        return {"mode": "ask", "pending": [], "approved_keys": [], "history": []}

    def _load(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._blank()
        if not isinstance(state, dict):
            return self._blank()
        # A corrupt or unknown mode falls back to the safe default.
        if state.get("mode") not in VALID_MODES:
            state["mode"] = "ask"
        for name in ("pending", "approved_keys", "history"):
            if not isinstance(state.get(name), list):
                state[name] = []
        return state

    def _save(self, state: dict) -> None:
        state["updated_at"] = time.time()
        _atomic_write(self.state_path, json.dumps(state, indent=2))

    def snapshot(self) -> dict:
        with self._lock:
            return self._load()

    def set_mode(self, mode: str) -> dict:
        mode = str(mode or "").lower()
        if mode not in VALID_MODES:
            raise GpuGateError("mode must be ask, allow, or block")
        with self._lock:
            state = self._load()
            state["mode"] = mode
            self._save(state)
            return state

    def request(self, workload: str, *, source: str, key: str, detail: str = "") -> dict:
        """Return granted, or create (or reuse) a pending request for a human."""
        key = str(key or "")
        if not key:
            raise GpuGateError("a workload key is required")
        with self._lock:
            state = self._load()
            mode = state["mode"]
            if mode == "allow":
                return {"granted": True, "mode": mode, "request": None}
            if mode == "block":
                return {"granted": False, "mode": mode, "blocked": True, "request": None}
            if key in state["approved_keys"]:
                state["approved_keys"].remove(key)  # one load per approval
                self._save(state)
                return {"granted": True, "mode": mode, "request": None}
            for item in state["pending"]:
                if item.get("key") == key:
                    return {"granted": False, "mode": mode, "request": item}
            item = {
                "id": "gpu_" + uuid.uuid4().hex[:12],
                "workload": str(workload),
                "source": str(source),
                "detail": str(detail)[:DETAIL_LIMIT],
                "key": key,
                "created_at": time.time(),
            }
            state["pending"].append(item)
            self._save(state)
            return {"granted": False, "mode": mode, "request": item}

    def decide(self, request_id: str, action: str) -> dict:
        """Approve or deny one pending request. Repeating a decision is a no-op."""
        action = str(action or "").lower()
        if action not in {"approve", "deny"}:
            raise GpuGateError("action must be approve or deny")
        with self._lock:
            state = self._load()
            chosen = next((x for x in state["pending"] if x.get("id") == str(request_id)), None)
            if chosen is None:
                # A double click on an already decided card returns the old result.
                previous = next((x for x in state["history"] if x.get("id") == str(request_id)), None)
                if previous is not None:
                    return previous
                raise GpuGateError("GPU request not found")
            state["pending"] = [x for x in state["pending"] if x is not chosen]
            chosen.update({"decision": action, "decided_at": time.time()})
            if action == "approve":
                state["approved_keys"].append(chosen["key"])
            state["history"] = ([chosen] + state["history"])[:HISTORY_LIMIT]
            self._save(state)
            return chosen
