"""Append-only JSONL audit log with secret redaction.

Tool arguments are not stored as-is. The log keeps the argument names, a
sha256 of the full arguments, their size, and a few short fields (path, name,
action) after redaction. Free text such as a detail message is redacted too.

Redaction replaces local absolute paths, email addresses, credential
assignments (key=value), bearer tokens and common API key shapes.

The file is only ever opened in append mode. This does not stop someone with
write access to the file from editing it; for that, ship the log to another
machine or use OS-level append-only flags.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path

DETAIL_LIMIT = 500
FIELD_LIMIT = 260
SUMMARY_FIELDS = ("path", "name", "action")

_PATTERNS = (
    (re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?key|secret|token|passw(?:or)?d|pwd)"
                r"\s*[=:]\s*[^\s,;]+"), "<REDACTED_CREDENTIAL>"),
    (re.compile(r"(?i)\bbearer\s+[a-z0-9._~+/-]{8,}=*"), "Bearer <REDACTED_TOKEN>"),
    (re.compile(r"\b(?:sk|ghp|gho|github_pat|xox[abp])[-_][A-Za-z0-9_-]{10,}"), "<REDACTED_KEY>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<REDACTED_KEY>"),
    (re.compile(r"(?i)(?<![a-z0-9])[a-z]:\\[^\s\"']+"), "<LOCAL_PATH>"),
    (re.compile(r"(?<![\w.])/(?:Users|home|root)/[^\s\"']+"), "<LOCAL_PATH>"),
    (re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b"), "<EMAIL>"),
)


def redact(value: object, limit: int = DETAIL_LIMIT) -> str:
    text = str(value if value is not None else "")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    text = " ".join(text.split())
    return text[:limit] + ("..." if len(text) > limit else "")


def summarize_args(args: dict | None) -> dict:
    """Keep the audit useful without copying file bodies or credentials."""
    args = dict(args or {})
    raw = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    summary: dict = {
        "keys": sorted(str(k) for k in args),
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "json_bytes": len(raw.encode("utf-8")),
    }
    for key in SUMMARY_FIELDS:
        value = args.get(key)
        if isinstance(value, (str, int, float, bool)):
            summary[key] = redact(value, FIELD_LIMIT)
    return summary


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: dict) -> dict:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8", newline="") as handle:
                handle.write(line)
                handle.flush()
        return record

    def tool_call(self, *, source: str, tool: str, args: dict | None,
                  outcome: str, detail: str = "") -> dict:
        return self.append({
            "at": time.time(),
            "source": redact(source, 80),
            "tool": redact(tool, 80),
            "outcome": redact(outcome, 80),
            "detail": redact(detail),
            "args": summarize_args(args),
        })

    def read(self) -> list[dict]:
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
