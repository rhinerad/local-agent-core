# ADR 0002 — Structured tool calls

**Status:** Accepted

## Decision

Prefer native JSON `tool_calls` (including several calls in one hop). Keep a
single-line `TOOL: name {json}` parser only as a compatibility fallback.

## Why

Prompt-only conventions waste context and silently drop malformed JSON.

## Consequences

- Schemas assist the model; the whitelist authorizes execution.
- Legacy parses are labeled so compatibility can be measured.
