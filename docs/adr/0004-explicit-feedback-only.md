# ADR 0004 — Explicit-feedback-only learning

**Status:** Accepted

## Decision

Do not mine chats for memory or training. Persist only explicit operator
feedback after review of provenance and license.

## Why

Chats can contain private files and incorrect model output.

## Consequences

- Pending examples do not change retrieval until approved.
- Learning is attributable and reversible.
