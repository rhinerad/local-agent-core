#!/usr/bin/env python3
"""In-process guard for one sandboxed Python run.

Started as ``python -I -B sandbox_guard.py <script>`` by sandbox_runner. Before
the script runs it:

- refuses file reads outside the run directory (reads of the interpreter's
  own install are allowed so imports work)
- refuses all file writes outside the run directory
- refuses creating processes
- refuses network sockets and DNS lookups
- refuses loading native libraries through ctypes

The checks use a ``sys.addaudithook`` hook, which cannot be removed once
added, plus patches of the common open functions as a second layer.

This is not an OS boundary. A determined script with native code could get
around an in-process guard. The private version runs this inside a Windows
job object at low integrity; that OS layer is not included here.

This file must import only the standard library: it runs with ``-I`` and
cannot see the package.
"""
from __future__ import annotations

import builtins
import io
import os
import runpy
import sys
from pathlib import Path

RUN_DIR_ENV = "LOCAL_AGENT_SANDBOX_RUN"

PROCESS_EVENTS = frozenset({
    "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
    "os.startfile", "os.fork", "os.forkpty", "os.kill", "os.killpg",
})
NETWORK_EVENTS = frozenset({
    "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
    "socket.gethostbyname_ex", "socket.gethostbyaddr", "socket.sendto",
    "socket.sendmsg", "socket.__new__",
})
NATIVE_EVENTS = frozenset({"ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle"})

_WRITE_MODE_CHARS = frozenset("wax+")


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def interpreter_roots() -> tuple[Path, ...]:
    roots = []
    for name in ("prefix", "exec_prefix", "base_prefix", "base_exec_prefix"):
        raw = getattr(sys, name, None)
        if raw:
            try:
                roots.append(Path(raw).resolve())
            except OSError:
                continue
    return tuple(dict.fromkeys(roots))


def mode_is_write(mode) -> bool:
    if mode is None:
        return False
    if isinstance(mode, int):
        flags = 0
        for name in ("O_WRONLY", "O_RDWR", "O_APPEND", "O_CREAT", "O_TRUNC"):
            flags |= getattr(os, name, 0)
        return bool(mode & flags)
    return any(ch in _WRITE_MODE_CHARS for ch in str(mode))


def path_allowed(file, run_dir: Path, *, for_write: bool,
                 interp_roots: tuple[Path, ...]) -> bool:
    if isinstance(file, int):
        return True  # an already open descriptor
    if file is None:
        return False
    try:
        resolved = Path(os.fsdecode(file)).resolve()
    except (TypeError, ValueError, OSError):
        return False
    if _is_under(resolved, run_dir):
        return True
    if for_write:
        return False
    return any(_is_under(resolved, root) for root in interp_roots)


def install(run_dir: Path) -> None:
    interp = interpreter_roots()
    orig_open, orig_io_open, orig_os_open = builtins.open, io.open, os.open

    def refuse(target) -> None:
        raise PermissionError(f"sandbox: outside the run dir: {target!r}")

    def check(target, write: bool) -> None:
        if not path_allowed(target, run_dir, for_write=write, interp_roots=interp):
            refuse(target)

    def guarded_open(file, mode="r", *args, **kwargs):
        check(file, mode_is_write(mode))
        return orig_open(file, mode, *args, **kwargs)

    def guarded_io_open(file, mode="r", *args, **kwargs):
        check(file, mode_is_write(mode))
        return orig_io_open(file, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        check(path, mode_is_write(flags))
        return orig_os_open(path, flags, *args, **kwargs)

    builtins.open = guarded_open
    io.open = guarded_io_open
    os.open = guarded_os_open

    # pathlib keeps its own reference to io.open, so the patches above miss
    # Path.read_text(). The C-level "open" audit event catches every path.
    def hook(event: str, args: tuple) -> None:
        if event in PROCESS_EVENTS:
            raise PermissionError("sandbox: process creation is disabled")
        if event in NETWORK_EVENTS:
            raise PermissionError("sandbox: network is disabled")
        if event in NATIVE_EVENTS:
            raise PermissionError("sandbox: native library loading is disabled")
        if event in ("open", "os.open") and args:
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else None
            check(args[0], mode_is_write(mode) or mode_is_write(flags))
        elif event in ("os.chdir", "os.remove", "os.rename", "os.rmdir",
                       "os.mkdir", "shutil.rmtree") and args:
            check(args[0], True)

    sys.addaudithook(hook)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("sandbox guard: missing script path")
    raw = os.environ.get(RUN_DIR_ENV, "")
    if not raw:
        raise SystemExit(f"sandbox guard: {RUN_DIR_ENV} is not set")
    run_dir = Path(raw).resolve()
    script = Path(sys.argv[1]).resolve()
    if not _is_under(script, run_dir):
        raise SystemExit("sandbox guard: script is outside the run dir")
    os.chdir(run_dir)
    sys.path.insert(0, str(run_dir))
    install(run_dir)
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
