"""ComfyUI queue check and VRAM release, with MCP as a fallback only.

Before the agent loads a local model on the GPU it checks that ComfyUI is
idle and asks it to unload its models. Plain HTTP to the loopback ComfyUI
API is the main path. The MCP client is used only when a session is already
running; these functions call it with ``spawn=False`` and never start npx.

- queue_idle: HTTP ``GET /queue`` first. MCP ``queue list`` only if HTTP
  could not be read. If neither can be read, the answer is "not idle".
- clear_vram: MCP ``clear_vram`` if a session is already running, otherwise
  HTTP ``POST /free``. Either way the result is checked against the GPU's
  reported memory use before it counts as cleared.

Every network call goes through injectable functions so tests run offline.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable

from .mcp_client import McpError, comfy_url

HttpGet = Callable[[str, float], Any]
HttpPost = Callable[[str, dict, float], int]
McpCall = Callable[..., Any]
VramUsed = Callable[[], "int | None"]

VRAM_CLEAR_MAX_MIB = 800


def http_get_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, body: dict, timeout: float) -> int:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(getattr(resp, "status", None) or resp.getcode())


def _counts(payload: Any) -> tuple[int, int] | None:
    """Running and pending counts from either the HTTP or MCP queue shape."""
    if not isinstance(payload, dict):
        return None
    for run_key, pend_key in (("queue_running", "queue_pending"), ("running", "pending")):
        if run_key in payload and pend_key in payload:
            run, pend = payload[run_key], payload[pend_key]
            run = len(run) if isinstance(run, list) else run
            pend = len(pend) if isinstance(pend, list) else pend
            if isinstance(run, int) and isinstance(pend, int):
                return run, pend
    return None


def queue_idle(*, http_get: HttpGet = http_get_json, mcp_call: McpCall | None = None,
               base_url: str | None = None) -> tuple[bool, dict]:
    url = (base_url or comfy_url()) + "/queue"
    meta: dict = {"source": "http"}
    try:
        counts = _counts(http_get(url, 1.0))
    except Exception as exc:
        counts = None
        meta["http_error"] = type(exc).__name__
    if counts is not None:
        meta.update(running=counts[0], pending=counts[1])
        return counts == (0, 0), meta
    meta["http"] = "unreadable"
    if mcp_call is None:
        return False, meta
    try:
        payload = mcp_call("queue", {"action": "list"}, timeout=1, lock_timeout=0.2, spawn=False)
    except McpError as exc:
        meta["mcp_error"] = str(exc)
        return False, meta
    counts = _counts(payload)
    meta["source"] = "mcp"
    if counts is None:
        meta["mcp"] = "unreadable"
        return False, meta
    meta.update(running=counts[0], pending=counts[1])
    return counts == (0, 0), meta


def clear_vram(*, vram_used: VramUsed, http_post: HttpPost = http_post_json,
               mcp_call: McpCall | None = None, base_url: str | None = None,
               max_mib: int = VRAM_CLEAR_MAX_MIB) -> tuple[bool, str]:
    body = {"unload_models": True, "free_memory": True}
    via = ""
    if mcp_call is not None:
        try:
            result = mcp_call("clear_vram", body, timeout=20, lock_timeout=0.2, spawn=False)
        except McpError as exc:
            if "not started" not in str(exc):
                return False, f"clear_vram error: {exc}"
        else:
            if not (isinstance(result, str) and result.startswith("VRAM cleared")):
                return False, "clear_vram did not confirm"
            via = "mcp"
    if not via:
        try:
            status = http_post((base_url or comfy_url()) + "/free", body, 5.0)
        except Exception as exc:
            return False, f"/free error: {type(exc).__name__}"
        if not 200 <= status < 300:
            return False, f"/free HTTP {status}"
        via = "http"
    used = vram_used()
    if used is None:
        return False, f"cleared via {via}; GPU memory unreadable"
    if used > max_mib:
        return False, f"cleared via {via}; still {used} MiB in use"
    return True, f"cleared via {via}; {used} MiB in use"
