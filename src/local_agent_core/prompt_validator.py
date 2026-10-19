"""Synthetic structured-prompt rules for the public harness.

These rules are examples. They are not a private production corpus.
"""
from __future__ import annotations

from dataclasses import dataclass, field


REQUIRED_HEADINGS = ("title:", "summary:", "beats:")


@dataclass
class Report:
    ok: bool
    error_codes: list[str] = field(default_factory=list)


def validate(text: str) -> Report:
    errors: list[str] = []
    lowered = text.lower()
    for heading in REQUIRED_HEADINGS:
        if heading not in lowered:
            errors.append("E03")
            break
    if "WRAPPER" in text.splitlines()[0] if text.splitlines() else False:
        errors.append("E01")
    if "<Ref 0>" in text:
        errors.append("E10")
    if "[0-1 s]" in text:
        errors.append("E15")
    return Report(ok=not errors, error_codes=errors)
