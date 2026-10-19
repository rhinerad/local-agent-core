from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from local_agent_core.avatar_motion_tool import TOOL_NAMES, TOOL_SCHEMAS, AvatarMotionTools
from local_agent_core.preflight import PreflightResult
from local_agent_core.tool_guard import ALLOWED_TOOLS, OPTIONAL_ARGS, GuardError, validate_call
from local_agent_core.tool_loop import run_turn
from local_agent_core.transport_gate import IdentityGate


class FakeRunner:
    """Records the command line and answers like avatar_motion.py would."""

    def __init__(self, reply: dict | None = None, stdout: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.reply = reply if reply is not None else {"ok": True, "id": "20261004-120000-abc123", "state": "queued"}
        self.stdout = stdout

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        out = self.stdout if self.stdout is not None else json.dumps(self.reply)
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


GPU_FREE = lambda: PreflightResult(True, "free")  # noqa: E731
GPU_BUSY = lambda: PreflightResult(False, "loopback backend is listening")  # noqa: E731


class AvatarToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"not really a video")
        self.runner = FakeRunner()
        self.tools = AvatarMotionTools(cli="avatar_motion.py", python="python", media_roots=[],
                                       runner=self.runner, gpu_check=GPU_FREE)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_schemas_match_whitelist(self) -> None:
        for schema in TOOL_SCHEMAS:
            fn = schema["function"]
            name, params = fn["name"], fn["parameters"]
            self.assertIn(name, ALLOWED_TOOLS)
            self.assertEqual(set(params["required"]), set(ALLOWED_TOOLS[name]), name)
            allowed = ALLOWED_TOOLS[name] | OPTIONAL_ARGS.get(name, frozenset())
            self.assertEqual(set(params["properties"]), set(allowed), name)
        self.assertEqual(set(self.tools.handlers()), set(TOOL_NAMES))

    def test_copy_move_builds_cpu_only_command(self) -> None:
        res = self.tools.avatar_copy_move_from_video(str(self.video), name="swing", start_seconds=2, seconds=8)
        self.assertTrue(res["ok"])
        cmd = self.runner.calls[0]
        self.assertEqual(cmd[:3], ["python", "avatar_motion.py", "copy-move"])
        self.assertIn(str(self.video.resolve()), cmd)
        self.assertEqual(cmd[cmd.index("--name") + 1], "swing")
        self.assertNotIn("--render", cmd)
        self.assertNotIn("--gpu-free", cmd)

    def test_render_needs_confirmation_and_idle_gpu(self) -> None:
        res = self.tools.avatar_copy_move_from_video(str(self.video), render_on_avatar=True)
        self.assertFalse(res["ok"])
        self.assertEqual(self.runner.calls, [])
        busy = AvatarMotionTools(cli="x.py", runner=self.runner, gpu_check=GPU_BUSY, media_roots=[])
        self.assertFalse(busy.avatar_render_motion("swing", gpu_free_confirmed=True)["ok"])
        self.assertFalse(self.tools.avatar_render_motion("swing", gpu_free_confirmed="yes")["ok"])
        self.assertEqual(self.runner.calls, [])
        self.assertTrue(self.tools.avatar_render_motion("swing", gpu_free_confirmed=True)["ok"])
        self.assertIn("--gpu-free", self.runner.calls[0])

    def test_bad_inputs_rejected_before_running(self) -> None:
        cases = [
            lambda: self.tools.avatar_copy_move_from_video("clip.mp4"),                       # relative
            lambda: self.tools.avatar_copy_move_from_video(str(self.root / "missing.mp4")),
            lambda: self.tools.avatar_copy_move_from_video(str(self.root / "notes.txt")),
            lambda: self.tools.avatar_copy_move_from_video(str(self.video), name="../evil"),
            lambda: self.tools.avatar_copy_move_from_video(str(self.video), seconds=600),
            lambda: self.tools.avatar_animate_poses(["../../etc/passwd"]),
            lambda: self.tools.avatar_animate_poses(["standing/512768/_standing023:x"]),
            lambda: self.tools.avatar_open_in_blender("..\\..\\thing"),
            lambda: self.tools.avatar_motion_job_status("x; rm -rf"),
            lambda: self.tools.avatar_export_from_blender(str(self.video), "edit"),           # not a .blend
        ]
        for case in cases:
            self.assertFalse(case()["ok"])
        self.assertEqual(self.runner.calls, [])

    def test_media_roots_enforced(self) -> None:
        other = tempfile.TemporaryDirectory()
        try:
            tools = AvatarMotionTools(cli="x.py", runner=self.runner, gpu_check=GPU_FREE, media_roots=[other.name])
            self.assertFalse(tools.avatar_copy_move_from_video(str(self.video))["ok"])
            ok = AvatarMotionTools(cli="x.py", runner=self.runner, gpu_check=GPU_FREE, media_roots=[str(self.root)])
            self.assertTrue(ok.avatar_copy_move_from_video(str(self.video))["ok"])
        finally:
            other.cleanup()

    def test_animate_poses_command(self) -> None:
        self.tools.avatar_animate_poses(["standing/512768/_standing023", "_Kneeling/512768/_Kneeling014:1.2:0.6"],
                                        name="kneel", loop_seconds=1)
        cmd = self.runner.calls[0]
        self.assertEqual(cmd[2], "from-poses")
        self.assertEqual(cmd[cmd.index("--poses") + 1],
                         "standing/512768/_standing023,_Kneeling/512768/_Kneeling014:1.2:0.6")
        self.assertEqual(cmd[cmd.index("--loop") + 1], "1.0")

    def test_import_animation_file(self) -> None:
        fbx = self.root / "Swing Dancing.fbx"
        fbx.write_bytes(b"fbx")
        self.assertTrue(self.tools.avatar_import_animation_file(str(fbx), name="swing")["ok"])
        cmd = self.runner.calls[0]
        self.assertEqual(cmd[2:5], ["from-fbx", "--file", str(fbx.resolve())])
        self.assertFalse(self.tools.avatar_import_animation_file(str(self.video))["ok"])     # not .fbx/.blend
        self.assertEqual(len(self.runner.calls), 1)

    def test_non_json_output_is_an_error(self) -> None:
        tools = AvatarMotionTools(cli="x.py", runner=FakeRunner(stdout="Traceback..."), gpu_check=GPU_FREE)
        self.assertFalse(tools.avatar_motion_status()["ok"])
        self.assertFalse(AvatarMotionTools(cli="", runner=self.runner).avatar_motion_status()["ok"])

    def test_through_tool_loop_and_guard(self) -> None:
        message = {"tool_calls": [
            {"function": {"name": "avatar_copy_move_from_video",
                          "arguments": json.dumps({"video": str(self.video), "name": "swing"})}},
            {"function": {"name": "avatar_motion_job_status", "arguments": {"job_id": "20261004-120000-abc123"}}},
        ]}
        results = run_turn(message, self.tools.handlers())
        self.assertEqual([r["name"] for r in results], ["avatar_copy_move_from_video", "avatar_motion_job_status"])
        with self.assertRaises(GuardError):
            validate_call("avatar_copy_move_from_video", {"video": "x", "shell": "calc"})
        with self.assertRaises(GuardError):
            validate_call("avatar_render_motion", {"motion": "x"})

    def test_remote_identities_only_get_read_only_tools(self) -> None:
        gate = IdentityGate()
        gate.pair("phone")
        self.assertTrue(gate.allow("phone", "avatar_motion_job_status", remote=True))
        self.assertFalse(gate.allow("phone", "avatar_copy_move_from_video", remote=True))
        self.assertFalse(gate.allow("phone", "avatar_render_motion", remote=True))
        self.assertTrue(gate.allow("phone", "avatar_copy_move_from_video", remote=False))


if __name__ == "__main__":
    unittest.main()
