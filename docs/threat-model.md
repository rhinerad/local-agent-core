# Threat model

## Assets

- operator files inside a declared workspace
- GPU time
- any future paired identity list

## Threats

- Prompt injection that asks for a non-whitelisted tool
- Path traversal out of the workspace
- Binding HTTP off loopback
- Treating a listening diffusion backend as idle
- Treating radio/Bluetooth attachment as message delivery
- Publishing private media or host paths

## Mitigations implemented here

- Fixed tool whitelist
- Relative-path sandbox
- Loopback-only port probe
- Default-deny identity gate
- Evaluation JSON without fixture text
- Secret/path scan before a public push

## Out of scope

- A full messenger implementation
- Radio firmware
- Weight-file distribution
