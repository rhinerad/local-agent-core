# ADR 0003 — Lazy vision encoder and backend-first GPU ownership

**Status:** Accepted

## Decision

A vision encoder loads only for media work. If a local diffusion backend is
listening on loopback, media jobs queue and chat can fall over to CPU.

## Why

A resident vision encoder competes for VRAM with a render.

## Consequences

- Text chat must not claim to have seen an upload without a media-tool result.
- Timing and VRAM figures are not claimed until a controlled benchmark exists.
