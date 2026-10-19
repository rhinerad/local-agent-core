"""Structured tool calls with a legacy text fallback.

Implemented and locally tested as a pattern: native JSON tool_calls first,
then a single-line TOOL: name {json} parser for older models.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from .tool_guard import GuardError, validate_call

LEGACY_LINE = re.compile(r"^TOOL:\s+([A-Za-z_][A-Za-z0-9_]*)\s+(\{.*\})\s*$")


@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict[str, Any]
    source: str


def parse_native(message: dict[str, Any]) -> list[ToolRequest]:
    calls = message.get("tool_calls") or []
    requests: list[ToolRequest] = []
    for item in calls:
        function = item.get("function") or item
        name = str(function.get("name") or "")
        raw_args = function.get("arguments") or {}
        if isinstance(raw_args, str):
            raw_args = json.loads(raw_args or "{}")
        if not isinstance(raw_args, dict):
            raise GuardError("tool arguments must be an object")
        requests.append(ToolRequest(name=name, arguments=raw_args, source="native"))
    return requests


def parse_legacy(text: str) -> list[ToolRequest]:
    requests: list[ToolRequest] = []
    for line in text.splitlines():
        match = LEGACY_LINE.match(line.strip())
        if not match:
            continue
        name, payload = match.groups()
        arguments = json.loads(payload)
        if not isinstance(arguments, dict):
            raise GuardError("legacy tool arguments must be an object")
        requests.append(ToolRequest(name=name, arguments=arguments, source="legacy"))
    return requests


def collect_requests(message: dict[str, Any]) -> list[ToolRequest]:
    native = parse_native(message)
    if native:
        return native
    return parse_legacy(str(message.get("content") or ""))


def run_turn(
    message: dict[str, Any],
    handlers: dict[str, Callable[..., Any]],
) -> list[dict[str, Any]]:
    """Execute every requested tool after whitelist validation.

    Multiple native calls in one hop are allowed. Each call is authorized
    independently.
    """
    results: list[dict[str, Any]] = []
    for request in collect_requests(message):
        args = validate_call(request.name, request.arguments)
        handler = handlers.get(request.name)
        if handler is None:
            raise GuardError(f"no handler registered for {request.name}")
        results.append(
            {
                "name": request.name,
                "source": request.source,
                "result": handler(**args),
            }
        )
    return results
