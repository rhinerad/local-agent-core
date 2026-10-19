"""Small synchronous MCP stdio client for the open-source comfyui-mcp server.

This is a client only. The server is the third-party ``comfyui-mcp`` npm
package, started as a child process with ``npx -y comfyui-mcp``. This module
does not implement an MCP server.

In this repo the client is used only by ``comfy_fallback`` as a fallback for
two checks (queue state and freeing VRAM), and those calls use
``spawn=False``: they talk to a session that is already running and never
start npx themselves.

One child is kept alive per client. A lock keeps one JSON-RPC request in
flight at a time so threaded callers cannot interleave on the pipes.

Configuration comes from the environment:
    COMFYUI_URL           ComfyUI address, loopback only (default 127.0.0.1:8188)
    COMFYUI_PATH          optional ComfyUI data root passed to the server
    COMFYUI_MCP_STALL_S   per-request timeout in seconds
"""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

log = logging.getLogger("local_agent_core.mcp_client")

DEFAULT_URL = "http://127.0.0.1:8188"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "local-agent-core", "version": "0.1"}
DEFAULT_STALL_S = int(os.environ.get("COMFYUI_MCP_STALL_S", "1800"))
HANDSHAKE_TIMEOUT_S = 120
READY_MARKERS = ("comfyui mcp server running on stdio", "mock-mcp ready")
_HEADER_SEP = b"\r\n\r\n"
_MAX_STDERR_LINES = 200


class McpError(RuntimeError):
    """The child failed, or returned a JSON-RPC or tool error."""


class McpTimeout(McpError):
    """A request took longer than its timeout."""


def comfy_url() -> str:
    url = os.environ.get("COMFYUI_URL", DEFAULT_URL).strip() or DEFAULT_URL
    host = urlparse(url).hostname or ""
    if host not in LOOPBACK_HOSTS:
        raise McpError("COMFYUI_URL must point at a loopback address")
    return url.rstrip("/")


def default_argv() -> list[str]:
    npx = shutil.which("npx")
    if not npx:
        raise McpError("npx not found on PATH; Node.js is required for comfyui-mcp")
    if sys.platform == "win32" and npx.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/c", npx, "-y", "comfyui-mcp"]
    return [npx, "-y", "comfyui-mcp"]


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    url = comfy_url()
    parsed = urlparse(url)
    env["COMFYUI_URL"] = url
    env["COMFYUI_HOST"] = parsed.hostname or "127.0.0.1"
    env["COMFYUI_PORT"] = str(parsed.port or 8188)
    # The child must not update or restart itself mid-session.
    env["COMFYUI_MCP_AUTO_UPDATE_DISABLE"] = "1"
    if extra:
        env.update(extra)
    return env


def encode_message(message: dict) -> bytes:
    """MCP stdio framing is one JSON object per line."""
    body = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    if "\n" in body:
        raise McpError("MCP payload must not contain a newline")
    return (body + "\n").encode("utf-8")


def parse_frames(buffer: bytearray) -> list[dict]:
    """Take complete messages out of ``buffer``.

    Accepts newline-delimited JSON and the older Content-Length framing, and
    skips non-JSON preamble such as npx download progress.
    """
    messages: list[dict] = []
    while buffer:
        if buffer[0:1] not in (b"{", b"C", b"c"):
            cl = buffer.lower().find(b"content-length:")
            brace = buffer.find(b"{")
            cut = min(x for x in (cl, brace, len(buffer)) if x >= 0)
            if cut == len(buffer):
                if len(buffer) > 4096:
                    del buffer[:-64]
                break
            del buffer[:cut]
            continue
        if buffer[:15].lower() == b"content-length:":
            sep = buffer.find(_HEADER_SEP)
            if sep < 0:
                break
            header = bytes(buffer[:sep]).decode("ascii", errors="replace")
            try:
                length = int(header.split(":", 1)[1].strip())
            except ValueError as exc:
                raise McpError("invalid Content-Length header") from exc
            start = sep + len(_HEADER_SEP)
            if len(buffer) < start + length:
                break
            body = bytes(buffer[start:start + length])
            del buffer[:start + length]
            messages.append(_loads(body))
            continue
        nl = buffer.find(b"\n")
        if nl < 0:
            break
        line = bytes(buffer[:nl]).strip()
        del buffer[:nl + 1]
        if line.startswith(b"{"):
            messages.append(_loads(line))
    return messages


def _loads(raw: bytes) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise McpError("MCP child sent invalid JSON") from exc
    if not isinstance(value, dict):
        raise McpError("MCP message must be a JSON object")
    return value


def unwrap_tool_result(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    parts = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text") or ""))
    text = "\n".join(p for p in parts if p)
    if result.get("isError"):
        raise McpError(text or "MCP tool returned an error")
    if not text:
        return result
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


class McpClient:
    def __init__(self, argv: list[str] | None = None, env: dict[str, str] | None = None,
                 stall_s: int | None = None, handshake_s: int | None = None) -> None:
        self._argv = list(argv) if argv is not None else None
        self._env = env
        self.stall_s = DEFAULT_STALL_S if stall_s is None else int(stall_s)
        self.handshake_s = HANDSHAKE_TIMEOUT_S if handshake_s is None else int(handshake_s)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._inbox: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        self._reader_error: BaseException | None = None
        self._next_id = 1
        self._initialized = False
        self._closed = False

    def ready(self) -> bool:
        """True when a live child has finished the handshake. Never starts one."""
        proc = self._proc
        return (not self._closed and self._initialized
                and proc is not None and proc.poll() is None)

    def stderr_tail(self, n: int = 40) -> str:
        return "\n".join(self._stderr[-n:])

    def call(self, name: str, arguments: dict | None = None, timeout: int | None = None,
             *, lock_timeout: float | None = None, spawn: bool = True) -> Any:
        """Call one tool. ``spawn=False`` refuses unless a session is already live."""
        wait = self.stall_s if timeout is None else int(timeout)
        if lock_timeout is None:
            self._lock.acquire()
        elif not self._lock.acquire(timeout=float(lock_timeout)):
            raise McpError("MCP client is busy")
        try:
            if spawn:
                self._ensure_started()
            elif not self.ready():
                raise McpError("MCP client is not started")
            result = self._rpc("tools/call", {"name": name, "arguments": dict(arguments or {})}, wait)
        finally:
            self._lock.release()
        return unwrap_tool_result(result)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            proc, self._proc = self._proc, None
            self._initialized = False
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except Exception:
                pass

    def _ensure_started(self) -> None:
        if self._closed:
            raise McpError("MCP client has been closed")
        if self.ready():
            return
        if self._proc is not None and self._proc.poll() is not None:
            rc = self._proc.returncode
            self._proc = None
            raise McpError(f"MCP child exited (rc={rc})")
        self._spawn()
        self._wait_until_ready()
        self._handshake()

    def _spawn(self) -> None:
        argv = self._argv if self._argv is not None else default_argv()
        env = self._env if self._env is not None else child_env()
        self._inbox = queue.Queue()
        self._stderr = []
        self._reader_error = None
        kwargs: dict[str, Any] = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE,
                                  "stderr": subprocess.PIPE, "env": env, "bufsize": 0}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen(argv, **kwargs)
        except OSError as exc:
            raise McpError(f"failed to start MCP child: {exc}") from exc
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        proc = self._proc
        buffer = bytearray()
        try:
            while proc is not None and proc.stdout is not None:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                buffer.extend(chunk)
                for message in parse_frames(buffer):
                    self._inbox.put(message)
        except BaseException as exc:
            self._reader_error = exc

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr.append(line)
                del self._stderr[:-_MAX_STDERR_LINES]

    def _wait_until_ready(self) -> None:
        # npx may download for a while before the server reads stdin.
        deadline = time.monotonic() + max(1, self.handshake_s)
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise McpError(f"MCP child exited (rc={self._proc.returncode}) before it was ready")
            text = "\n".join(self._stderr).lower()
            if any(marker in text for marker in READY_MARKERS):
                return
            time.sleep(0.05)
        # Some servers print nothing; try the handshake anyway.

    def _handshake(self) -> None:
        self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                 "clientInfo": CLIENT_INFO}, self.handshake_s)
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True

    def _write(self, message: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise McpError("MCP child is not running")
        try:
            proc.stdin.write(encode_message(message))
            proc.stdin.flush()
        except OSError as exc:
            raise McpError(f"failed to write to MCP child: {exc}") from exc

    def _rpc(self, method: str, params: dict, timeout: int) -> Any:
        req_id = self._next_id
        self._next_id += 1
        self._write({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        deadline = time.monotonic() + max(1, timeout)
        while True:
            if self._reader_error is not None:
                raise McpError(f"MCP reader failed: {self._reader_error}")
            proc = self._proc
            if proc is None or proc.poll() is not None:
                raise McpError(f"MCP child exited during {method}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpTimeout(f"MCP {method} timed out after {timeout}s")
            try:
                incoming = self._inbox.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if incoming.get("id") != req_id:
                continue  # progress or log notifications
            if "error" in incoming:
                err = incoming["error"]
                message = err.get("message") if isinstance(err, dict) else err
                raise McpError(f"MCP {method} error: {message}")
            return incoming.get("result")
