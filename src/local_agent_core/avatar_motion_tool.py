"""Avatar motion tools: copy a move from a video onto the SMPL-X avatar, animate poses, Blender round-trip.

Thin, schema-validated wrappers around the avatar pipeline's command-line entry point
(``avatar_motion.py`` in the SMPL-X library). Every call runs that script and returns
its JSON. Long work (video fitting, previews, renders) comes back as a job id; poll it
with ``avatar_motion_job_status``.

Configuration (environment, so no host paths live in this repository):

``AVATAR_MOTION_CLI``     full path to ``avatar_motion.py`` (required)
``AVATAR_MOTION_PYTHON``  Python used to run it (default: this interpreter)
``AVATAR_MEDIA_ROOTS``    optional ``os.pathsep``-separated folders; when set, input
                          videos and .blend files must be inside one of them

Safety rules carried here, not left to the model:

* nothing touches the GPU unless the call says ``gpu_free_confirmed: true`` AND no
  loopback diffusion backend is listening (``preflight.gpu_backend_claimed``)
* argument names are whitelisted in ``tool_guard``; remote identities may only read status
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .preflight import gpu_backend_claimed

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
POSE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-/\.]+$")
JOB_PATTERN = re.compile(r"^[0-9a-z\-]{6,64}$")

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


_MOTION = {"type": "string", "description": "Motion name from avatar_list_motions (e.g. 'swing_dance') or a .npz path"}
_GPU_OK = {"type": "boolean", "description": "true only when the user said the GPU is free right now"}

TOOL_SCHEMAS: list[dict] = [
    _schema(
        "avatar_motion_status",
        "Check the avatar motion pipeline: is WSL ready, is the avatar trained, is Blender found, GPU memory in use.",
        {},
        [],
    ),
    _schema(
        "avatar_copy_move_from_video",
        "Copy the movement of the person in a video onto the SMPL-X avatar. CPU only unless render_on_avatar. "
        "Returns a job id; the job writes a motion (.npz) and a side-by-side preview video. Best input: one person, "
        "whole body visible, static camera, up to 20 s.",
        {
            "video": {"type": "string", "description": "Full path of the video file on this PC"},
            "name": {"type": "string", "description": "Short name for the move (letters, digits, _ -)"},
            "start_seconds": {"type": "number", "description": "Where the move starts in the video (default 0)"},
            "seconds": {"type": "number", "description": "How many seconds to copy (default 20, max 60)"},
            "render_on_avatar": {"type": "boolean", "description": "Also render the trained avatar doing it (GPU)"},
            "gpu_free_confirmed": _GPU_OK,
        },
        ["video"],
    ),
    _schema(
        "avatar_animate_poses",
        "Make an animation by blending library poses in order. Each item is 'pose_id' or "
        "'pose_id:transition_seconds:hold_seconds'. Returns a job id.",
        {
            "poses": {"type": "array", "items": {"type": "string"}, "description": "Pose ids in order"},
            "name": {"type": "string"},
            "loop_seconds": {"type": "number", "description": "Blend back to the first pose over this many seconds"},
        },
        ["poses"],
    ),
    _schema(
        "avatar_import_animation_file",
        "Convert an animation file (Mixamo .fbx, or a .blend with a Mixamo-named rig) into an SMPL-X motion for the "
        "avatar. Returns a job id; the job writes the motion and a preview video.",
        {"file": {"type": "string", "description": "Full path of the .fbx or .blend on this PC"},
         "name": {"type": "string"}},
        ["file"],
    ),
    _schema(
        "avatar_open_in_blender",
        "Open a motion in Blender on the SMPL-X body so the user can edit it by hand.",
        {"motion": _MOTION},
        ["motion"],
    ),
    _schema(
        "avatar_export_from_blender",
        "Export the SMPL-X animation from a saved .blend file back into the motion library. Returns a job id.",
        {"blend_file": {"type": "string", "description": "Full path of the saved .blend"}, "name": {"type": "string"}},
        ["blend_file", "name"],
    ),
    _schema(
        "avatar_render_motion",
        "Render the trained avatar performing a motion (uses the GPU). Only when the user confirmed the GPU is free.",
        {"motion": _MOTION, "gpu_free_confirmed": _GPU_OK},
        ["motion", "gpu_free_confirmed"],
    ),
    _schema(
        "avatar_motion_job_status",
        "Progress/result of an avatar motion job: state, current step, output files, error.",
        {"job_id": {"type": "string"}},
        ["job_id"],
    ),
    _schema("avatar_list_motions", "List saved motions, preview videos and avatar renders.", {}, []),
]

TOOL_NAMES = frozenset(s["function"]["name"] for s in TOOL_SCHEMAS)


class AvatarMotionTools:
    """Handlers for the avatar tools. ``runner`` and ``gpu_check`` are injectable for tests."""

    def __init__(self, cli: str | os.PathLike | None = None, python: str | None = None,
                 media_roots: list[str] | None = None, runner: Runner = subprocess.run,
                 gpu_check: Callable[[], Any] = gpu_backend_claimed) -> None:
        self.cli = str(cli or os.environ.get("AVATAR_MOTION_CLI", ""))
        self.python = python or os.environ.get("AVATAR_MOTION_PYTHON") or sys.executable
        roots = media_roots if media_roots is not None else [
            r for r in os.environ.get("AVATAR_MEDIA_ROOTS", "").split(os.pathsep) if r]
        self.media_roots = [Path(r).resolve() for r in roots]
        self.runner, self.gpu_check = runner, gpu_check

    # -------------------------------------------------- plumbing
    def _call(self, *args: str, timeout: int = 180) -> dict:
        if not self.cli:
            return {"ok": False, "error": "AVATAR_MOTION_CLI is not set (path to avatar_motion.py)"}
        try:
            proc = self.runner([self.python, self.cli, *args], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": f"avatar_motion.py did not run: {type(exc).__name__}"}
        try:
            return json.loads(proc.stdout)
        except (json.JSONDecodeError, TypeError):
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return {"ok": False, "error": "avatar_motion.py returned no JSON", "detail": tail}

    def _media(self, raw: str, suffixes: tuple[str, ...], what: str) -> str | dict:
        if not isinstance(raw, str) or not raw.strip():
            return {"ok": False, "error": f"{what} path is empty"}
        path = Path(raw.strip().strip('"')).expanduser()
        if not path.is_absolute():
            return {"ok": False, "error": f"{what} needs a full path"}
        if path.suffix.lower() not in suffixes:
            return {"ok": False, "error": f"{what} must be one of {', '.join(suffixes)}"}
        resolved = path.resolve()
        if self.media_roots and not any(r == resolved or r in resolved.parents for r in self.media_roots):
            return {"ok": False, "error": f"{what} is outside the allowed media folders"}
        if not resolved.is_file():
            return {"ok": False, "error": f"{what} not found"}
        return str(resolved)

    @staticmethod
    def _name(name: Any) -> list[str] | dict:
        if name in (None, ""):
            return []
        if not isinstance(name, str) or not NAME_PATTERN.match(name):
            return {"ok": False, "error": "name: letters, digits, _ or - only (max 64)"}
        return ["--name", name]

    @staticmethod
    def _motion(motion: Any) -> str | dict:
        if not isinstance(motion, str) or not motion.strip():
            return {"ok": False, "error": "motion is empty"}
        m = motion.strip().strip('"')
        if Path(m).is_absolute():
            return m if m.lower().endswith(".npz") else {"ok": False, "error": "motion must be a .npz"}
        if not NAME_PATTERN.match(m.removesuffix(".npz")):
            return {"ok": False, "error": "motion: use a name from avatar_list_motions"}
        return m

    def _gpu_gate(self, confirmed: Any) -> dict | None:
        if confirmed is not True:
            return {"ok": False, "error": "GPU not used: ask the user to confirm the GPU is free first"}
        claim = self.gpu_check()
        if not claim.ok:
            return {"ok": False, "error": f"GPU busy: {claim.reason}"}
        return None

    # -------------------------------------------------- tools
    def avatar_motion_status(self) -> dict:
        return self._call("status")

    def avatar_list_motions(self) -> dict:
        return self._call("list")

    def avatar_motion_job_status(self, job_id: str) -> dict:
        if not isinstance(job_id, str) or not JOB_PATTERN.match(job_id):
            return {"ok": False, "error": "bad job id"}
        return self._call("job", "--id", job_id)

    def avatar_copy_move_from_video(self, video: str, name: str | None = None, start_seconds: float = 0.0,
                                    seconds: float = 20.0, render_on_avatar: bool = False,
                                    gpu_free_confirmed: bool = False) -> dict:
        path = self._media(video, VIDEO_SUFFIXES, "video")
        if isinstance(path, dict):
            return path
        name_args = self._name(name)
        if isinstance(name_args, dict):
            return name_args
        try:
            start, secs = float(start_seconds or 0), float(seconds or 20)
        except (TypeError, ValueError):
            return {"ok": False, "error": "start_seconds and seconds must be numbers"}
        if start < 0 or not 0 < secs <= 60:
            return {"ok": False, "error": "start_seconds >= 0 and 0 < seconds <= 60"}
        args = ["copy-move", "--video", path, *name_args, "--start", str(start), "--seconds", str(secs)]
        if render_on_avatar:
            gate = self._gpu_gate(gpu_free_confirmed)
            if gate:
                return gate
            args += ["--render", "--gpu-free"]
        return self._call(*args)

    def avatar_animate_poses(self, poses: list[str], name: str | None = None, loop_seconds: float = 0.0) -> dict:
        if isinstance(poses, str):
            poses = [p for p in poses.split(",") if p.strip()]
        if not isinstance(poses, list) or not 1 <= len(poses) <= 64:
            return {"ok": False, "error": "poses: a list of 1-64 pose ids"}
        items = []
        for item in poses:
            parts = str(item).strip().split(":")
            if not POSE_ID_PATTERN.match(parts[0]) or ".." in parts[0] or len(parts) > 3:
                return {"ok": False, "error": f"bad pose id: {parts[0][:80]}"}
            try:
                [float(x) for x in parts[1:] if x]
            except ValueError:
                return {"ok": False, "error": f"bad timing in: {str(item)[:80]}"}
            items.append(":".join(parts))
        name_args = self._name(name)
        if isinstance(name_args, dict):
            return name_args
        args = ["from-poses", "--poses", ",".join(items), *name_args]
        if loop_seconds:
            args += ["--loop", str(float(loop_seconds))]
        return self._call(*args)

    def avatar_import_animation_file(self, file: str, name: str | None = None) -> dict:
        path = self._media(file, (".fbx", ".blend"), "file")
        if isinstance(path, dict):
            return path
        name_args = self._name(name)
        if isinstance(name_args, dict):
            return name_args
        return self._call("from-fbx", "--file", path, *name_args)

    def avatar_open_in_blender(self, motion: str) -> dict:
        m = self._motion(motion)
        return m if isinstance(m, dict) else self._call("blender-open", "--motion", m)

    def avatar_export_from_blender(self, blend_file: str, name: str) -> dict:
        path = self._media(blend_file, (".blend",), "blend_file")
        if isinstance(path, dict):
            return path
        name_args = self._name(name)
        if isinstance(name_args, dict) or not name_args:
            return name_args or {"ok": False, "error": "name is required"}
        return self._call("blender-export", "--blend", path, *name_args)

    def avatar_render_motion(self, motion: str, gpu_free_confirmed: bool) -> dict:
        m = self._motion(motion)
        if isinstance(m, dict):
            return m
        gate = self._gpu_gate(gpu_free_confirmed)
        return gate or self._call("render", "--motion", m, "--gpu-free")

    def handlers(self) -> dict[str, Callable[..., Any]]:
        """Name -> callable, ready for ``tool_loop.run_turn``."""
        return {name: getattr(self, name) for name in TOOL_NAMES}
