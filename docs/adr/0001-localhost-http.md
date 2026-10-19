# ADR 0001 — Loopback HTTP and paired transport

**Status:** Accepted

## Decision

Keep any HTTP service on `127.0.0.1`. Remote access, if present, uses a paired
cryptographic identity and a default-deny tool policy.

## Why

The browser and API surface should not be on a LAN or public interface.
Identity pairing is a separate transport with an audit log.

## Consequences

- Unpaired identities cannot run tools.
- Bluetooth or cable attachment of a radio is not proof of message delivery.
