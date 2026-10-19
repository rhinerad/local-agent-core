# ADR 0005 — CPU fallback instead of layer offload

**Status:** Accepted

## Decision

When the GPU is free, run the configured GPU reasoning model. When a diffusion
backend owns the GPU, route chat to a dedicated CPU model. Do not layer-offload
a GPU model onto CPU.

## Why

Layer-offload latency is unpredictable and still competes with renders.

## Consequences

- GPU-tier state is evicted when a backend claims ownership.
- Performance numbers require a matched benchmark; none is published here.
