"""Paired-identity default-deny gate.

Reimplemented from first principles. This is not a copy of any messenger
app, radio stack, or vendor package.
"""
from __future__ import annotations

from dataclasses import dataclass, field


REMOTE_DENIED_TOOLS = frozenset(
    {
        "read_workspace_file",
        # avatar tools that read local files, open apps, or use the GPU stay local-only
        "avatar_copy_move_from_video",
        "avatar_animate_poses",
        "avatar_import_animation_file",
        "avatar_open_in_blender",
        "avatar_export_from_blender",
        "avatar_render_motion",
        # video finish reads and writes local media files; cancelling is local-only too
        "video_finish_clips",
        "video_finish_cancel",
        "video_finish_selftest",
    }
)


@dataclass
class IdentityGate:
    paired: set[str] = field(default_factory=set)
    audit: list[str] = field(default_factory=list)

    def pair(self, identity: str) -> None:
        if not identity or identity != identity.strip():
            raise ValueError("identity must be a non-empty token")
        self.paired.add(identity)

    def allow(self, identity: str, tool: str, remote: bool) -> bool:
        if identity not in self.paired:
            self.audit.append(f"refuse unpaired identity tool={tool}")
            return False
        if remote and tool in REMOTE_DENIED_TOOLS:
            self.audit.append(f"deny remote tool={tool}")
            return False
        return True
