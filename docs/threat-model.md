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
- Loading a GPU model without the operator knowing
- Reusing an approval for a different file edit
- Agent-run code reaching the network or files outside its folder
- Running a downloaded file before anyone has looked at it
- Secrets copied into logs

## Mitigations implemented here

- Fixed tool whitelist
- Relative-path sandbox
- Loopback-only port probe
- Default-deny identity gate
- Evaluation JSON without fixture text
- Secret/path scan before a public push
- One-shot GPU approval (`gpu_gate`)
- Content-hash-bound edit approval (`file_edit_gate`)
- In-process no-network sandbox (`sandbox_guard`)
- Hash-addressed download quarantine (`quarantine`)
- Append-only, redacted audit log (`audit_log`)

## Out of scope

- A full messenger implementation
- Radio firmware
- Weight-file distribution
