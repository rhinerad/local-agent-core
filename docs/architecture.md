# Architecture

Sanitized overview. No host paths, identities, radio profiles, or weight files.

```mermaid
flowchart LR
    Operator[Operator] --> Desktop[Desktop UI]
    Phone[Paired messenger] -. experimental transport .-> Bridge[Identity gate]

    subgraph Workstation[Local workstation]
        Desktop --> HTTP[HTTP on loopback]
        Bridge --> Agent[Transport-agnostic loop]
        HTTP --> Agent
        Agent --> Tools[Schema-validated whitelist]
        Tools --> Files[Workspace files]
        Tools --> Media[Lazy media queue]
        Tools --> Backend[Guarded diffusion controls]
        Agent --> Route[GPU or CPU router]
    end
```

```mermaid
flowchart TD
    Request[New request] --> Check{Loopback backend listening?}
    Check -- yes --> CPU[Route chat to CPU tier]
    Check -- yes --> Queue[Keep media queued]
    Check -- no --> Run[Use GPU tier or lazy vision encoder]
    Run --> Done[Release background encoder]
```

```mermaid
flowchart TD
    Inbound[Inbound message] --> Paired{Paired identity?}
    Paired -- no --> Refuse[Refuse and log]
    Paired -- yes --> Tool{Tool requested?}
    Tool -- yes --> Permit{Whitelist and remote policy?}
    Permit -- no --> Deny[Deny and audit]
    Permit -- yes --> Execute[Run tool]
```
