# local-agent-core

Public-safe **patterns** for a localhost assistant:

- structured tool calling with a legacy text fallback
- a fixed tool whitelist and workspace path sandbox
- loopback-only GPU-backend preflight
- paired-identity default-deny (no vendor messenger source)
- an evaluation harness that emits hashes and counts, never fixture text

This is **not** a dump of a private production tree. It contains synthetic
fixtures only.

## Claim language

| Label | Meaning here |
|---|---|
| implemented and locally tested | Covered by `python -m unittest` in this repository |
| experimental | Radio mesh reliability is not implemented here |
| in progress | Custom phone packaging is not in this repository |

## Quick start

```
set PYTHONPATH=src
python -m unittest discover -s tests -t .
python -m local_agent_core.audit --dir .
```

On PowerShell, use `$env:PYTHONPATH = "src"` for the current shell instead.
Alternatively, install the package into an isolated environment before running
the commands.

## What this repo will not do

- bind HTTP off loopback
- start a diffusion backend or load weight files
- vendor Sideband, Reticulum, or LXMF
- ship private media, prompts, or workflow JSON
