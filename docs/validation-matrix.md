# Validation matrix

Run from the repository root with `PYTHONPATH=src`.

| Area | Command | Expected |
|---|---|---|
| Unit tests | `python -m unittest discover -s tests -t .` | All tests pass |
| Secret scan | `python -m local_agent_core.audit --dir .` | `0 issue(s)` |
| Eval harness | `python -m local_agent_core.eval_harness --dir tests/fixtures/synthetic` | JSON with hashes and counts; at least one invalid synthetic control |
| Preflight | covered by unit tests | Loopback-only probe; non-loopback host rejected |

A passing unit test is not a device-acceptance or speed claim.
