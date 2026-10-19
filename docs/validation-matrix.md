# Validation matrix

Run from the repository root with `PYTHONPATH=src`.

| Area | Command | Expected |
|---|---|---|
| Unit tests | `python -m unittest discover -s tests -t .` | All tests pass |
| Secret scan | `python -m local_agent_core.audit --dir .` | `0 issue(s)` |
| Eval harness | `python -m local_agent_core.eval_harness --dir tests/fixtures/synthetic` | JSON with hashes and counts; at least one invalid synthetic control |
| Preflight | covered by unit tests | Loopback-only probe; non-loopback host rejected |
| GPU and edit gates | `python -m unittest tests.test_gates` | Approvals are one-shot and bound to their key or content hash |
| Sandbox | `python -m unittest tests.test_sandbox` | Real child runs: outside reads/writes, subprocess, and sockets refused |
| Quarantine and audit log | `python -m unittest tests.test_quarantine_and_audit_log` | Held items not released; synthetic secrets absent from the log |
| MCP client fallback | `python -m unittest tests.test_mcp_client` | Stand-in server; `spawn=False` never starts a child; HTTP tried first |

A passing unit test is not a device-acceptance or speed claim.
