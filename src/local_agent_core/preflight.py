"""Guard-before-render pattern.

A local diffusion backend owns the GPU when its HTTP port is listening.
This module does not start backends, load weights, or read private job files.
"""
from __future__ import annotations

import socket
from dataclasses import dataclass


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    reason: str


def port_is_listening(host: str, port: int, timeout: float = 0.2) -> bool:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("preflight may only probe loopback")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        try:
            return sock.connect_ex((host, port)) == 0
        except OSError:
            return False


def gpu_backend_claimed(port: int = 8188) -> PreflightResult:
    if port_is_listening("127.0.0.1", port):
        return PreflightResult(False, "loopback backend is listening; treat GPU as owned")
    return PreflightResult(True, "no loopback backend on the configured port")


def allow_media_job(port: int = 8188) -> PreflightResult:
    claimed = gpu_backend_claimed(port)
    if not claimed.ok:
        return PreflightResult(False, "queue media; do not load a vision encoder")
    return PreflightResult(True, "media job may start")
