# Video finish tools

Lets the agent turn a chain of AI video clips (for example the RedCraft MiniMax H3 keyframe chain) into one
finished video: frozen frames at the end of each clip are cut, every join is smoothed so motion carries across
instead of snapping, and - optionally - the background is locked so trees, sky and walls stop warping. The
handlers in `src/local_agent_core/video_finish_tool.py` only validate and forward; the work is done by
`video_finish.py` (kept next to the RedCraft ComfyUI setup, with its engine in `video_finish_lib`).

## Wiring

```python
from local_agent_core.video_finish_tool import TOOL_SCHEMAS, VideoFinishTools
from local_agent_core.tool_loop import run_turn

finish = VideoFinishTools()                  # reads VIDEO_FINISH_CLI etc. from the environment
tools_for_model = TOOL_SCHEMAS               # pass to the chat API as `tools`
results = run_turn(model_message, {**other_handlers, **finish.handlers()})
```

Environment (kept out of the repository on purpose):

| Variable | Meaning |
|---|---|
| `VIDEO_FINISH_CLI` | full path to `video_finish.py` (required) |
| `VIDEO_FINISH_PYTHON` | Python that runs it; needs numpy, opencv and onnxruntime - the ComfyUI virtual environment has all three (default: the agent's own) |
| `VIDEO_MEDIA_ROOTS` | optional; clips and output folders must be inside these folders |

Set on the `video_finish.py` side (optional): `VIDEO_FINISH_SEG_MODEL` (u2net_human_seg.onnx; default is the
`models` folder inside `video_finish_lib`), `VIDEO_FINISH_FFMPEG` (default: PATH, then imageio-ffmpeg's bundled
binary), `VIDEO_FINISH_JOBS`, `VIDEO_FINISH_COMFY_URL` (loopback only).

## Tools

| Tool | What it does | GPU |
|---|---|---|
| `video_finish_status` | packages, ffmpeg, segmentation model present?, ComfyUI busy?, `can_stitch` / `can_lock_background` | no |
| `video_finish_clips` | clips in playback order -> one video + 720p preview (job) | no |
| `video_finish_job_status` | poll a job: state, step, progress, outputs, error | no |
| `video_finish_selftest` | two synthetic clips finished end to end on this PC (~30-60 s) | no |
| `video_finish_list_jobs` | recent jobs and their files | no |
| `video_finish_cancel` | stop a queued / running job | no |

Typical turn: user says "stitch the four clips in `<folder>` and fix the wobbly background" ->
`video_finish_status` (say plainly if the background lock is not available) -> `video_finish_clips` ->
poll `video_finish_job_status` every ~30 s until `done` -> tell the user where `outputs.preview` and
`outputs.video` are. Roughly 1-3 minutes of CPU per 5 s of 1920x1088 video.

Default (r3, 2026-10-19): the camera is held still (`hold_camera_still`) WITHOUT a background plate - every frame is
registered straight to the first frame (people masked out) and moved back with one constant zoom of a few percent
(`stabilize_crop_pct`). Every real pixel is kept, so flags, smoke and light keep moving. The plate lock
(`lock_background=true`) is now opt-in: it froze the background while the people stayed live, which users saw as
the background shaking and people glitching against it. With the lock on, `hold_camera_still=false` lets the
locked background follow the drift instead (no crop).

When to turn the background lock off (it is off by default): the camera pans, walks or zooms a lot (the job stops with a clear error if
camera tracking fails), or the background is supposed to move (water, traffic, crowds). Honest limits to state:
the lock replaces the background with one still image, so wind in leaves or passing clouds also stop; a thin band
right around each person keeps the original pixels; it cannot fix problems inside the people themselves (faces,
hands, props) - those need a re-render.

## Guarantees enforced in code

- Argument names are whitelisted in `tool_guard.ALLOWED_TOOLS` / `OPTIONAL_ARGS`.
- Never uses the GPU. While a ComfyUI render is running the job waits (state `waiting_for_render`), because RAM
  is tight during 1920x1088 renders.
- Remote (paired-phone) identities can only call status / list / job-status
  (`transport_gate.REMOTE_DENIED_TOOLS` holds `video_finish_clips`, `video_finish_cancel`, `video_finish_selftest`).
- Clip paths must be absolute, exist and be video files; names are `[A-Za-z0-9_-]`; output is never written over
  the input clips (results go to a new `<name>_<W>x<H>.mp4` / `<name>_preview.mp4`, with `_2`, `_3` ... added instead of overwriting an earlier result).
