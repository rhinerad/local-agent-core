# Deny rules for AI coding agents

I use AI coding agents (Claude Code and similar) on the same machine as my
local agent. Their tool permissions are set with deny rules: command or file
patterns the agent is never allowed to run, even when it asks and even in its
most permissive mode.

This page describes the categories I block. It is not a copy of my real
settings file.

## Categories

| Category | What is blocked | Why |
|---|---|---|
| Credential files | Reading `.env` files, `.env.*` variants, and files named like `credentials*` | An agent that never reads a secret cannot paste it into a prompt, log, or commit |
| Deletes | Recursive and plain delete commands in both bash and PowerShell, including the Windows `del`, `erase`, and `rmdir /s` forms | Agent mistakes should be recoverable. Leftovers go to a `_to_delete` folder for a person to review |
| Moves | PowerShell move commands | A move can make a file disappear from where other tools expect it, so it is treated like a delete |
| Downloads | Command-line download tools (curl, wget, and the PowerShell web and BITS download commands) | Downloads go through the quarantine step (`quarantine.py`) so a person approves them first |
| Disk tools | Disk formatting and partitioning commands | No legitimate coding task needs them |
| Risky git | `git reset --hard`, `git clean`, and `git push` | The first two discard work that cannot be recovered. Pushing publishes code, so a person does it |

## How this fits with the rest

- Deny rules are pattern matches on the command text. They are a guard
  against accidents, not a sandbox. An agent could reach the same action
  another way, for example by writing a script that deletes a file. That is
  why my local agent also has its own checks (tool allowlist, path checks,
  the file-edit approval gate, and the sandbox runner) instead of relying on
  deny rules alone.
- Allow rules are kept short and specific. Anything not allowed or denied
  still asks for approval.
- Settings files with real rules stay out of this repo because they contain
  machine-specific paths.
