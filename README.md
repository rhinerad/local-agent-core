# local-agent-core

**A private AI assistant that runs on my own PC, and the safety rules that keep it in line.**

## In plain English

**The situation.** An AI assistant that can open files, run code and use the graphics card is useful, and
risky: one bad instruction hidden in a web page or a document could make it delete files or leak data. I
wanted one that runs entirely on my own computer (no cloud) and can't do anything I haven't allowed.

**The approach.** The model never gets direct access to anything. Every action goes through small, boring
pieces of code that check it first: a fixed list of allowed tools, a fence around one work folder, a sign-off
from me before it edits a file or loads a model onto the GPU, a sandbox for code it writes, and a log of
everything it did.

**The result.** The agent runs on one Windows PC with a single RTX 5080, sharing the
card with image and video generation. The safety pieces are in `src/` as standalone modules with 89 tests that
pass on any OS. The full agent in `agent/` has about 2,000 more.

**Where the tuning numbers are.** This repo is about control, not accuracy. For before-and-after scores from
prompt tuning (DSPy GEPA) and fine-tuning (LoRA), see the three demos:
[email triage](https://github.com/rhinerad/ai-email-triage-demo),
[invoice extraction](https://github.com/rhinerad/ai-document-extractor-demo) and
[SOC tickets](https://github.com/rhinerad/soc-ticket-assistant), plus [HomeSOC](https://github.com/rhinerad/Home-SOC-).

```mermaid
flowchart LR
    U[Me: desktop app<br/>or phone] --> G{Safety gates}
    G -->|paired device?<br/>allowed tool?| L[Agent loop<br/>capped number of steps]
    L --> R[Router picks a model<br/>GPU or CPU]
    R --> M[(Local models<br/>Ollama)]
    L --> T[Allowlisted tools]
    T --> F[Files: one<br/>workspace only]
    T --> S[Sandbox for<br/>code it writes]
    T --> C[ComfyUI image<br/>and video]
    T -.needs my OK.-> E[File edits and<br/>GPU model loads]
    L --> A[(Audit log<br/>no raw content)]
```

## Where these modules sit

![How the local agent works](docs/visuals/local-agent-architecture.png)

Every request passes safety gates, then a bounded loop where the router picks a
GPU or CPU model each hop and the model can only call allowlisted tools. The
modules in this repo are those gates and guards: `tool_guard` and `tool_loop`
are the tool step, `gpu_gate` and `preflight` are the GPU permission check,
`transport_gate` is the phone bridge, and `sandbox_runner` is `run_code`.

![Local agent harness](docs/visuals/local-agent-harness.png)

## The full agent (`agent/`)

![The agent handling one real request: it routes to a GPU model, calls run_code in its sandbox, and answers with the invoice total the code printed.](docs/visuals/local-agent-task.gif)

*One real request, recorded on my PC: the agent picks a model, runs the code in its sandbox (`run_code`), and reports the printed total, $463.04, which is correct. Every step is labelled as a proposal or an observed result, so a claimed action never looks like proof. The wait times are shortened; the real run took about a minute. For the recording, chat history and the settings panels are blurred, model names are shown as "local model", folder paths as "[path]", and the internal tool list is hidden. There is also a [shorter tour of the settings](docs/visuals/local-agent-gui-tour.gif) (the GPU permission and outside-action gates).*

| Area | Where |
|---|---|
| Agent loop | `agent/local_agent/agent.py`, `router.py`, `tools.py`: hop-capped tool loop, stuck-loop guard, per-hop GPU/CPU model routing |
| GPU safety | GPU permission gate, render-busy detection (queue, VRAM, ComfyUI port), model eviction, thermal guard (`agent/work/thermal_guard.py`) |
| Sandbox | `run_code` in a per-run folder with audit hooks, plus a Windows job object at low integrity (`sandbox_os.py`) |
| Phone bridge | Sideband/Reticulum (`lxmf_agent.py`) and an edge gateway with mutual TLS; paired identities, default-deny |
| Worker farm | `agent/local_agent/worker_farm/`: a Mac worker over Redis + Celery and WireGuard; its results are treated as untrusted text |
| Model gateway | `agent/model_gateway/`: optional plan-only cloud assist behind the same router seam, off unless switched on |
| Prompt tuning | DSPy optimizers and evaluation harnesses (`dspy_optimizer.py`, `dspy_orchestrator.py`, `gvd_qa/`) |

Run its tests from `agent/` with `python -m pytest local_agent model_gateway`.
On Linux about 2,000 pass. The roughly 70 that fail need Windows, my GPU, or
files that only exist on my PC (for example the full project changelog that
one retrieval test indexes).

Left out on purpose: chat history, uploads, the agent's memory of me, logs,
the phone bridge's keys, and my model-editing experiments.

The home security lab these modules run inside, with its AI alert assistant
and sandboxed change pipeline, is in [Home-SOC-](https://github.com/rhinerad/Home-SOC-).

## Claim language

| Label | Meaning here |
|---|---|
| implemented and locally tested | Covered by `python -m unittest` in this repository |
| experimental | Radio mesh reliability is not implemented here |
| in progress | Custom phone packaging is not in this repository |

"Tested" means the unit tests in `tests/` pass on my machine. It does not
mean the code has had an outside security review.

## What is implemented and tested

| Module | What it does |
|---|---|
| `tool_guard` | Fixed allowlist of tool names and arguments, plus a path check that keeps file access inside one workspace. A JSON schema alone never authorizes a call |
| `tool_loop` | Runs structured tool calls, with a legacy text fallback, through the allowlist |
| `transport_gate` | Paired-identity default-deny: unpaired callers are refused, and paired remote callers are still denied tools that touch local files, apps, or the GPU |
| `preflight` | Loopback-only check that a GPU backend is not already busy before starting work |
| `gpu_gate` | One-time human approval before the agent loads a model on the GPU. Default mode is "ask". An approval covers one workload key and is used up by one load |
| `file_edit_gate` | Approval for a file edit is bound to sha256(path + exact new content). Approving one change cannot be reused for a different change or a different file, and each approval works once |
| `sandbox_guard` / `sandbox_runner` | Runs a Python snippet in a child interpreter with no network, no new processes, no native library loading, and file access limited to its own run folder. Uses Python audit hooks. See the limits below |
| `quarantine` | Downloads are stored by sha256 and held. They can only be copied out after a named person approves them, and the hash is checked again on release. Every state change is appended to a log |
| `audit_log` | Append-only JSONL log of tool calls. Arguments are stored as names, a hash, and size, not raw content. Paths, emails, and credential-looking strings are redacted |
| `mcp_client` / `comfy_fallback` | My small MCP client for the open-source `comfyui-mcp` server (started with `npx`). Here it is only a fallback for two checks: whether the ComfyUI queue is idle, and freeing VRAM. Plain HTTP to the loopback ComfyUI API comes first, and these calls never start the MCP server themselves |
| `eval_harness` | Scores prompt files and reports only hashes and counts, never the text |
| `audit` | Secret and absolute-path scanner I run before every push |
| `avatar_motion_tool`, `video_finish_tool` | Schema-checked wrappers around external command-line tools, configured by environment variables |

Docs:

- [`docs/agent-deny-rules.md`](docs/agent-deny-rules.md): the kinds of commands
  I block for AI coding agents (credential files, deletes, downloads, risky git)
- [`docs/threat-model.md`](docs/threat-model.md), [`docs/architecture.md`](docs/architecture.md),
  and the ADRs in `docs/adr/`

## Limits and what is not here

- **The sandbox is in-process.** Python audit hooks block the normal ways to
  open files, start processes, and open sockets, and the tests check each of
  those. A script that gets native code running could get around it. In my
  private setup the child also runs in a Windows job object at low integrity;
  that OS layer is not in this repo.
- **The audit log is append-only by how it is written,** not by the OS.
  Anyone with write access to the file can still edit it.
- **The gates store state in local JSON files.** They protect against the
  agent acting without approval. They do not protect against another program
  running as the same user and editing those files.
- **I wrote an MCP client, not an MCP server.** The server is the third-party
  `comfyui-mcp` package.
- No encryption at rest, no backup or restore testing, and no transport
  security beyond loopback-only binding is implemented or claimed here.
- Phone access and radio mesh transport are not in this repo (see the claim
  table above).

## Quick start

```
set PYTHONPATH=src
python -m unittest discover -s tests -t .
python -m local_agent_core.audit --dir .
```

On PowerShell, use `$env:PYTHONPATH = "src"` for the current shell instead.
Alternatively, install the package into an isolated environment before running
the commands. Python 3.11 or newer, standard library only.

The MCP client tests use a small stand-in server in `tests/fixtures/`, so they
do not need Node.js or ComfyUI.

## What this repo will not do

- bind HTTP off loopback
- start a diffusion backend or load weight files
- vendor Sideband, Reticulum, or LXMF
- ship private media, prompts, or workflow JSON
