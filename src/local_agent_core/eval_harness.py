"""Aggregate-only evaluation harness.

Reports hashes, counts, timings, and error codes. Never prints fixture text
or fixture names in the JSON used as evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .prompt_validator import validate

FORMAT_VERSION = "prompt-eval-v1"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def corpus_fingerprint(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def evaluate(directory: Path) -> dict[str, Any]:
    files = sorted(path for path in directory.glob("*.txt") if path.is_file())
    if not files:
        raise ValueError("no .txt fixtures in directory")
    started = time.perf_counter()
    reports = [validate(path.read_text(encoding="utf-8")) for path in files]
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    errors = Counter(code for report in reports for code in report.error_codes)
    valid = sum(1 for report in reports if report.ok)
    return {
        "format_version": FORMAT_VERSION,
        "timestamp_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "validator_sha256": _sha256(Path(__file__).with_name("prompt_validator.py").read_bytes()),
        "corpus_sha256": corpus_fingerprint(files),
        "corpus_file_count": len(files),
        "valid_count": valid,
        "invalid_count": len(files) - valid,
        "elapsed_ms": elapsed_ms,
        "error_codes": dict(sorted(errors.items())),
        "privacy": "Evidence JSON contains no fixture text or names.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    result = evaluate(args.dir)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["invalid_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
