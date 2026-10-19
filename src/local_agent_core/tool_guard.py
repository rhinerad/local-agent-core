"""Whitelist and path sandbox. Schemas do not authorize execution."""
from __future__ import annotations

from pathlib import Path

ALLOWED_TOOLS = {
    "echo": frozenset({"text"}),
    "list_workspace": frozenset(),
    "read_workspace_file": frozenset({"path"}),
    # avatar motion pipeline (handlers: avatar_motion_tool.AvatarMotionTools)
    "avatar_motion_status": frozenset(),
    "avatar_list_motions": frozenset(),
    "avatar_motion_job_status": frozenset({"job_id"}),
    "avatar_copy_move_from_video": frozenset({"video"}),
    "avatar_animate_poses": frozenset({"poses"}),
    "avatar_import_animation_file": frozenset({"file"}),
    "avatar_open_in_blender": frozenset({"motion"}),
    "avatar_export_from_blender": frozenset({"blend_file", "name"}),
    "avatar_render_motion": frozenset({"motion", "gpu_free_confirmed"}),
    # video finish (handlers: video_finish_tool.VideoFinishTools)
    "video_finish_status": frozenset(),
    "video_finish_selftest": frozenset(),
    "video_finish_list_jobs": frozenset(),
    "video_finish_job_status": frozenset({"job_id"}),
    "video_finish_cancel": frozenset({"job_id"}),
    "video_finish_clips": frozenset({"clips"}),
}

# Arguments a tool may take but does not require. Anything else is rejected.
OPTIONAL_ARGS = {
    "avatar_copy_move_from_video": frozenset(
        {"name", "start_seconds", "seconds", "render_on_avatar", "gpu_free_confirmed"}
    ),
    "avatar_animate_poses": frozenset({"name", "loop_seconds"}),
    "avatar_import_animation_file": frozenset({"name"}),
    "video_finish_clips": frozenset({"name", "output_dir", "lock_background", "hold_camera_still"}),
}

PROTECTED_NAMES = {".env", "id_rsa", "id_ed25519", "credentials.json"}


class GuardError(ValueError):
    """Rejected tool name, argument, or path."""


def validate_call(name: str, arguments: dict | None) -> dict:
    if name not in ALLOWED_TOOLS:
        raise GuardError(f"tool not on whitelist: {name}")
    args = dict(arguments or {})
    extra = set(args) - ALLOWED_TOOLS[name] - OPTIONAL_ARGS.get(name, frozenset())
    if extra:
        raise GuardError(f"unexpected arguments for {name}: {sorted(extra)}")
    missing = ALLOWED_TOOLS[name] - set(args)
    if missing:
        raise GuardError(f"missing arguments for {name}: {sorted(missing)}")
    return args


def resolve_workspace_path(workspace: Path, raw: str) -> Path:
    if not raw or raw.strip() != raw:
        raise GuardError("empty or padded path")
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.drive:
        raise GuardError("absolute paths are not allowed")
    if any(part in ("..", "") for part in candidate.parts):
        raise GuardError("path traversal is not allowed")
    if candidate.name in PROTECTED_NAMES:
        raise GuardError("protected filename")
    resolved = (workspace / candidate).resolve()
    workspace_resolved = workspace.resolve()
    if workspace_resolved not in resolved.parents and resolved != workspace_resolved:
        raise GuardError("path escaped workspace")
    return resolved
