# Security

## Binding

The HTTP surface, if you add one, must bind to loopback only (`127.0.0.1`).
Do not expose it on a LAN or public interface.

## Tool authorization

JSON schemas are assistance, not permission. Every tool name must pass the
whitelist in `tool_guard` before execution. Remote identities default-deny
state-changing tools.

## Secrets

Never commit API keys, tokens, paired identities, radio profiles, or absolute
host paths. Run:

```
python -m local_agent_core.audit --dir .
```

Zero findings is required before a public push. A clean scan is not a
substitute for human review.
