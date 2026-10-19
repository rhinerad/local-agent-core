from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from local_agent_core.tool_guard import ALLOWED_TOOLS, OPTIONAL_ARGS, GuardError, validate_call
from local_agent_core.tool_loop import run_turn
from local_agent_core.transport_gate import IdentityGate
from local_agent_core.video_finish_tool import TOOL_NAMES, TOOL_SCHEMAS, VideoFinishTools


class FakeRunner:
    """Records the command line and answers like video_finish.py would."""

    def __init__(self, reply: dict | None = None, stdout: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.reply = reply if reply is not None else {"ok": True, "id": "20261017-173903-4135bd", "state": "queued"}
        self.stdout = stdout

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        out = self.stdout if self.stdout is not None else json.dumps(self.reply)
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


class VideoFinishToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.clips = []
        for i in range(3):
            clip = self.root / f"clip_{i + 1:02d}.mp4"
            clip.write_bytes(b"not really a video")
            self.clips.append(str(clip))
        self.runner = FakeRunner()
        self.tools = VideoFinishTools(cli="video_finish.py", python="python", media_roots=[], runner=self.runner)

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

    def test_start_builds_command_in_order(self) -> None:
        out_dir = self.root / "finished"
        res = self.tools.video_finish_clips(self.clips, name="park_test", output_dir=str(out_dir))
        self.assertTrue(res["ok"])
        cmd = self.runner.calls[0]
        self.assertEqual(cmd[:4], ["python", "video_finish.py", "start", "--clips"])
        self.assertEqual(cmd[4:7], [str(Path(c).resolve()) for c in self.clips])     # playback order kept
        self.assertEqual(cmd[cmd.index("--name") + 1], "park_test")
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], str(out_dir.resolve()))
        self.assertNotIn("--bglock", cmd)          # r3: no plate lock by default

    def test_background_lock_can_be_turned_on(self) -> None:
        self.tools.video_finish_clips(self.clips[:1], lock_background=True)
        self.assertIn("--bglock", self.runner.calls[0])
        self.assertFalse(self.tools.video_finish_clips(self.clips, lock_background="no")["ok"])
        self.assertEqual(len(self.runner.calls), 1)

    def test_hold_camera_still_can_be_turned_off(self) -> None:
        self.tools.video_finish_clips(self.clips)
        self.assertNotIn("--no-stabilize", self.runner.calls[0])
        self.tools.video_finish_clips(self.clips, hold_camera_still=False)
        self.assertIn("--no-stabilize", self.runner.calls[1])
        self.assertFalse(self.tools.video_finish_clips(self.clips, hold_camera_still="yes")["ok"])
        self.assertEqual(len(self.runner.calls), 2)

    def test_bad_inputs_rejected_before_running(self) -> None:
        notes = self.root / "notes.txt"
        notes.write_text("x")
        cases = [
            lambda: self.tools.video_finish_clips([]),
            lambda: self.tools.video_finish_clips(["clip_01.mp4"]),                             # relative
            lambda: self.tools.video_finish_clips([str(self.root / "missing.mp4")]),
            lambda: self.tools.video_finish_clips([str(notes)]),
            lambda: self.tools.video_finish_clips(self.clips * 21),                             # > 60 clips
            lambda: self.tools.video_finish_clips(self.clips, name="../evil"),
            lambda: self.tools.video_finish_clips(self.clips, output_dir="relative/dir"),
            lambda: self.tools.video_finish_clips(self.clips, output_dir=self.clips[0]),        # a file
            lambda: self.tools.video_finish_job_status("x; rm -rf"),
            lambda: self.tools.video_finish_cancel("../../jobs"),
        ]
        for case in cases:
            self.assertFalse(case()["ok"])
        self.assertEqual(self.runner.calls, [])

    def test_media_roots_enforced(self) -> None:
        other = tempfile.TemporaryDirectory()
        try:
            tools = VideoFinishTools(cli="x.py", runner=self.runner, media_roots=[other.name])
            self.assertFalse(tools.video_finish_clips(self.clips)["ok"])
            ok = VideoFinishTools(cli="x.py", runner=self.runner, media_roots=[str(self.root)])
            self.assertFalse(ok.video_finish_clips(self.clips, output_dir=other.name)["ok"])
            self.assertTrue(ok.video_finish_clips(self.clips)["ok"])
            self.assertEqual(len(self.runner.calls), 1)
        finally:
            other.cleanup()

    def test_job_commands(self) -> None:
        self.tools.video_finish_job_status("20261017-173903-4135bd")
        self.tools.video_finish_cancel("20261017-173903-4135bd")
        self.tools.video_finish_status()
        self.tools.video_finish_list_jobs()
        self.tools.video_finish_selftest()
        self.assertEqual([c[2] for c in self.runner.calls], ["job", "cancel", "status", "list", "selftest"])

    def test_non_json_output_is_an_error(self) -> None:
        tools = VideoFinishTools(cli="x.py", runner=FakeRunner(stdout="Traceback..."))
        self.assertFalse(tools.video_finish_status()["ok"])
        self.assertFalse(VideoFinishTools(cli="", runner=self.runner).video_finish_status()["ok"])
        # the last stdout line is the JSON (worker chatter above it is ignored)
        chatty = VideoFinishTools(cli="x.py", runner=FakeRunner(stdout='warming up\n{"ok": true}\n'))
        self.assertTrue(chatty.video_finish_status()["ok"])

    def test_through_tool_loop_and_guard(self) -> None:
        message = {"tool_calls": [
            {"function": {"name": "video_finish_clips",
                          "arguments": json.dumps({"clips": self.clips, "name": "park"})}},
            {"function": {"name": "video_finish_job_status", "arguments": {"job_id": "20261017-173903-4135bd"}}},
        ]}
        results = run_turn(message, self.tools.handlers())
        self.assertEqual([r["name"] for r in results], ["video_finish_clips", "video_finish_job_status"])
        with self.assertRaises(GuardError):
            validate_call("video_finish_clips", {"clips": self.clips, "shell": "calc"})
        with self.assertRaises(GuardError):
            validate_call("video_finish_job_status", {})

    def test_remote_identities_only_get_read_only_tools(self) -> None:
        gate = IdentityGate()
        gate.pair("phone")
        self.assertTrue(gate.allow("phone", "video_finish_job_status", remote=True))
        self.assertTrue(gate.allow("phone", "video_finish_status", remote=True))
        self.assertFalse(gate.allow("phone", "video_finish_clips", remote=True))
        self.assertFalse(gate.allow("phone", "video_finish_cancel", remote=True))
        self.assertFalse(gate.allow("phone", "video_finish_selftest", remote=True))
        self.assertTrue(gate.allow("phone", "video_finish_clips", remote=False))


if __name__ == "__main__":
    unittest.main()
