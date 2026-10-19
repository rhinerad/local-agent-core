# Avatar motion tools

Lets the agent copy a move from a video onto the SMPL-X avatar, build animations from
library poses, round-trip through Blender, and render the trained avatar. The handlers in
`src/local_agent_core/avatar_motion_tool.py` only validate and forward; the work is done by
the avatar pipeline's `avatar_motion.py` (in the SMPL-X library next to the ExAvatar setup).

## Wiring

```python
from local_agent_core.avatar_motion_tool import TOOL_SCHEMAS, AvatarMotionTools
from local_agent_core.tool_loop import run_turn

avatar = AvatarMotionTools()                 # reads AVATAR_MOTION_CLI etc. from the environment
tools_for_model = TOOL_SCHEMAS               # pass to the chat API as `tools`
results = run_turn(model_message, {**other_handlers, **avatar.handlers()})
```

Environment (kept out of the repository on purpose):

| Variable | Meaning |
|---|---|
| `AVATAR_MOTION_CLI` | full path to `avatar_motion.py` (required) |
| `AVATAR_MOTION_PYTHON` | Python that runs it (default: the agent's own) |
| `AVATAR_MEDIA_ROOTS` | optional; videos and .blend files must be inside these folders |

## Tools

| Tool | What it does | GPU |
|---|---|---|
| `avatar_motion_status` | WSL, Blender, avatar trained?, GPU memory | no |
| `avatar_copy_move_from_video` | video -> SMPL-X motion + side-by-side preview (job) | only with `render_on_avatar` |
| `avatar_animate_poses` | blend library poses into an animation (job) | no |
| `avatar_import_animation_file` | Mixamo .fbx (or .blend with a Mixamo rig) -> motion + preview (job) | no |
| `avatar_open_in_blender` | open a motion on the SMPL-X body for hand edits | no |
| `avatar_export_from_blender` | saved .blend -> motion in the library (job) | no |
| `avatar_render_motion` | trained avatar performs a motion (job) | yes |
| `avatar_motion_job_status` | poll a job: state, step, outputs, error | no |
| `avatar_list_motions` | motions, previews, renders | no |

Typical turn: user says "make my avatar do the move in `<video>`" ->
`avatar_copy_move_from_video` -> poll `avatar_motion_job_status` until `done` -> tell the
user where `outputs.preview` is. Render only after the user says the GPU is free.

## Guarantees enforced in code

- Argument names are whitelisted in `tool_guard.ALLOWED_TOOLS` / `OPTIONAL_ARGS`.
- GPU use needs `gpu_free_confirmed: true` **and** no loopback diffusion backend listening
  (`preflight.gpu_backend_claimed`); the pipeline's renderer also refuses when the GPU
  already has more than 3 GB in use.
- Remote (paired-phone) identities can only call status / list / job tools
  (`transport_gate.REMOTE_DENIED_TOOLS`).
- Paths must be absolute, exist, and have the right extension; names are `[A-Za-z0-9_-]`.
