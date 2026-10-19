"""Run a short Python snippet under sandbox_guard with no network.

Each run gets a fresh ``run_<id>`` directory under the sandbox root. The child
is started with ``-I`` (ignores PYTHONPATH and user site-packages), a minimal
environment, a timeout, and capped output. There is no option to turn the
network on, and no unguarded fallback if the guard is missing.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .sandbox_guard import RUN_DIR_ENV

GUARD = Path(__file__).resolve().with_name("sandbox_guard.py")
DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 120
MAX_OUTPUT_CHARS = 16000
MAX_CODE_BYTES = 200_000

# Only what the interpreter needs to start on each OS.
_PASS_THROUGH_ENV = ("SYSTEMROOT", "WINDIR", "PATHEXT", "LANG", "LC_ALL")


class SandboxError(ValueError):
    """The request was refused before anything ran."""


def _cap(text: str | None) -> str:
    text = text or ""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n[truncated at {MAX_OUTPUT_CHARS} chars]"


def _child_env(run_dir: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in _PASS_THROUGH_ENV if k in os.environ}
    env.update({
        RUN_DIR_ENV: str(run_dir),
        "TEMP": str(run_dir),
        "TMP": str(run_dir),
        "TMPDIR": str(run_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    return env


def run_python(code: str, sandbox_root: Path, *, timeout: int = DEFAULT_TIMEOUT,
               allow_network: bool = False) -> dict:
    if allow_network:
        raise SandboxError("network access is not available in the sandbox")
    if not isinstance(code, str):
        raise SandboxError("code must be a string")
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise SandboxError(f"code exceeds {MAX_CODE_BYTES} bytes")
    if not GUARD.is_file():
        raise SandboxError("sandbox guard is missing")
    try:
        timeout = int(timeout)
    except (TypeError, ValueError) as exc:
        raise SandboxError("timeout must be an integer") from exc
    timeout = max(1, min(timeout, MAX_TIMEOUT))

    root = Path(sandbox_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / f"run_{uuid.uuid4().hex[:12]}"
    run_dir.mkdir()
    script = run_dir / "main.py"
    script.write_text(code, encoding="utf-8")

    argv = [sys.executable, "-I", "-B", str(GUARD), str(script)]
    started = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            argv, cwd=run_dir, env=_child_env(run_dir), capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        stdout, stderr, exit_code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr if isinstance(exc.stderr, str) else "")
        stderr += f"\nsandbox: timed out after {timeout}s"
        exit_code = -1
    return {
        "stdout": _cap(stdout),
        "stderr": _cap(stderr),
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration": round(time.monotonic() - started, 3),
        "run_dir": run_dir.name,
        "network": False,
    }
