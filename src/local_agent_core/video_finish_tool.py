"""Video finish tools: join a chain of AI video clips into one smooth video with a locked background.

Thin, schema-validated wrappers around the ``video_finish.py`` command-line entry point (kept next to the
RedCraft ComfyUI setup, outside this repository). Every call runs that script and returns its JSON. The
finishing work itself runs as a detached job; poll it with ``video_finish_job_status``.

What the job does (CPU only, never the GPU): trims frozen frames at each clip's end, optionally locks the
background (one still plate of the setting behind the people, so trees and sky stop warping), and smooths each
join with a short optical-flow morph so motion carries across. It waits while a ComfyUI render is running.

Configuration (environment, so no host paths live in this repository):

``VIDEO_FINISH_CLI``     full path to ``video_finish.py`` (required)
``VIDEO_FINISH_PYTHON``  Python used to run it - one with numpy, opencv and onnxruntime, e.g. the ComfyUI
                         virtual environment (default: this interpreter)
``VIDEO_MEDIA_ROOTS``    optional ``os.pathsep``-separated folders; when set, clips and output folders must be
                         inside one of them

Safety rules carried here, not left to the model: argument names are whitelisted in ``tool_guard``; paths must
be absolute, exist and be video files; remote identities may only read status and jobs.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
JOB_PATTERN = re.compile(r"^[0-9a-z\-]{6,64}$")
MAX_CLIPS = 60

Runner = Callable[..., subprocess.CompletedProcess]


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _schema(
        "video_finish_status",
        "Check whether the video finish tool can run on this PC: Python packages, ffmpeg, the person-segmentation "
        "model needed for the background lock, and whether a ComfyUI render is running. Say exactly what is missing.",
        {},
        [],
    ),
    _schema(
        "video_finish_clips",
        "Join AI video clips (in playback order) into one finished video: cuts the frozen frames at the end of each "
        "clip, smooths every join so motion carries across instead of snapping, and (hold_camera_still, default "
        "true) removes the small camera bob the video model adds, keeping every real pixel (a constant zoom of a few "
        "percent). CPU only. Returns a job id; the job writes the full-size video and a 720p preview. Set "
        "hold_camera_still=false when the camera is meant to move (pans, walks, zooms). lock_background (default "
        "false) additionally freezes the background to one still plate - only for a locked-off shot whose background "
        "boils or warps; it also freezes flags, smoke and clouds, and people can look like they slide against it.",
        {
            "clips": {"type": "array", "items": {"type": "string"},
                      "description": "Full paths of the clips on this PC, in playback order (1-60)"},
            "name": {"type": "string", "description": "Short name for the result (letters, digits, _ -)"},
            "output_dir": {"type": "string", "description": "Full path of the folder for the result "
                                                            "(default: a 'finished' folder next to the first clip)"},
            "lock_background": {"type": "boolean", "description": "Freeze the background to one still plate "
                                "(default false)"},
            "hold_camera_still": {"type": "boolean", "description": "Hold the camera still - no bob or drift, "
                                  "slight constant zoom (default true)"},
        },
        ["clips"],
    ),
    _schema(
        "video_finish_job_status",
        "Progress/result of a video finish job: state (queued, waiting_for_render, running, done, error, cancelled), "
        "current step, output files (video, preview), error.",
        {"job_id": {"type": "string"}},
        ["job_id"],
    ),
    _schema(
        "video_finish_selftest",
        "Prove the tool works on this PC: makes two tiny synthetic clips and finishes them end to end (about 30-60 s, "
        "CPU only). Run it after setup changes or when a job fails for an unclear reason.",
        {},
        [],
    ),
    _schema("video_finish_list_jobs", "List recent video finish jobs and their output files.", {}, []),
    _schema(
        "video_finish_cancel",
        "Cancel a queued or running video finish job.",
        {"job_id": {"type": "string"}},
        ["job_id"],
    ),
]

TOOL_NAMES = frozenset(s["function"]["name"] for s in TOOL_SCHEMAS)


class VideoFinishTools:
    """Handlers for the video finish tools. ``runner`` is injectable for tests."""

    def __init__(self, cli: str | os.PathLike | None = None, python: str | None = None,
                 media_roots: list[str] | None = None, runner: Runner = subprocess.run) -> None:
        self.cli = str(cli or os.environ.get("VIDEO_FINISH_CLI", ""))
        self.python = python or os.environ.get("VIDEO_FINISH_PYTHON") or sys.executable
        roots = media_roots if media_roots is not None else [
            r for r in os.environ.get("VIDEO_MEDIA_ROOTS", "").split(os.pathsep) if r]
        self.media_roots = [Path(r).resolve() for r in roots]
        self.runner = runner

    # -------------------------------------------------- plumbing
    def _call(self, *args: str, timeout: int = 120) -> dict:
        if not self.cli:
            return {"ok": False, "error": "VIDEO_FINISH_CLI is not set (path to video_finish.py)"}
        try:
            proc = self.runner([self.python, self.cli, *args], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": f"video_finish.py did not run: {type(exc).__name__}"}
        try:
            return json.loads((proc.stdout or "").strip().splitlines()[-1])
        except (json.JSONDecodeError, TypeError, IndexError):
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return {"ok": False, "error": "video_finish.py returned no JSON", "detail": tail}

    def _inside_roots(self, resolved: Path) -> bool:
        return not self.media_roots or any(r == resolved or r in resolved.parents for r in self.media_roots)

    def _clip(self, raw: Any) -> str | dict:
        if not isinstance(raw, str) or not raw.strip():
            return {"ok": False, "error": "clip path is empty"}
        path = Path(raw.strip().strip('"')).expanduser()
        if not path.is_absolute():
            return {"ok": False, "error": f"clip needs a full path: {raw[:120]}"}
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            return {"ok": False, "error": f"clip must be one of {', '.join(VIDEO_SUFFIXES)}: {path.name[:80]}"}
        resolved = path.resolve()
        if not self._inside_roots(resolved):
            return {"ok": False, "error": f"clip is outside the allowed media folders: {path.name[:80]}"}
        if not resolved.is_file():
            return {"ok": False, "error": f"clip not found: {path.name[:80]}"}
        return str(resolved)

    @staticmethod
    def _job(job_id: Any) -> str | dict:
        if not isinstance(job_id, str) or not JOB_PATTERN.match(job_id):
            return {"ok": False, "error": "bad job id"}
        return job_id

    # -------------------------------------------------- tools
    def video_finish_status(self) -> dict:
        return self._call("status")

    def video_finish_selftest(self) -> dict:
        return self._call("selftest", timeout=600)

    def video_finish_list_jobs(self) -> dict:
        return self._call("list")

    def video_finish_job_status(self, job_id: str) -> dict:
        j = self._job(job_id)
        return j if isinstance(j, dict) else self._call("job", "--id", j)

    def video_finish_cancel(self, job_id: str) -> dict:
        j = self._job(job_id)
        return j if isinstance(j, dict) else self._call("cancel", "--id", j)

    def video_finish_clips(self, clips: list[str], name: str | None = None, output_dir: str | None = None,
                           lock_background: bool = False, hold_camera_still: bool = True) -> dict:
        if isinstance(clips, str):
            clips = [clips]
        if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_CLIPS:
            return {"ok": False, "error": f"clips: a list of 1-{MAX_CLIPS} full paths in playback order"}
        paths = []
        for raw in clips:
            p = self._clip(raw)
            if isinstance(p, dict):
                return p
            paths.append(p)
        args = ["start", "--clips", *paths]
        if name not in (None, ""):
            if not isinstance(name, str) or not NAME_PATTERN.match(name):
                return {"ok": False, "error": "name: letters, digits, _ or - only (max 64)"}
            args += ["--name", name]
        if output_dir not in (None, ""):
            if not isinstance(output_dir, str):
                return {"ok": False, "error": "output_dir must be a path"}
            od = Path(output_dir.strip().strip('"')).expanduser()
            if not od.is_absolute():
                return {"ok": False, "error": "output_dir needs a full path"}
            if not self._inside_roots(od.resolve()):
                return {"ok": False, "error": "output_dir is outside the allowed media folders"}
            if od.exists() and not od.is_dir():
                return {"ok": False, "error": "output_dir is a file"}
            args += ["--out-dir", str(od.resolve())]
        if lock_background is True:
            args.append("--bglock")
        elif lock_background is not False:
            return {"ok": False, "error": "lock_background must be true or false"}
        if hold_camera_still is False:
            args.append("--no-stabilize")
        elif hold_camera_still is not True:
            return {"ok": False, "error": "hold_camera_still must be true or false"}
        return self._call(*args)

    def handlers(self) -> dict[str, Callable[..., Any]]:
        """Name -> callable, ready for ``tool_loop.run_turn``."""
        return {name: getattr(self, name) for name in TOOL_NAMES}
