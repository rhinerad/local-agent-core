from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent_core.file_edit_gate import FileEditGate, FileEditGateError, edit_key
from local_agent_core.gpu_gate import GpuGate, GpuGateError


class GpuGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.gate = GpuGate(Path(self._tmp.name) / "gpu_gate.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_default_mode_asks(self) -> None:
        result = self.gate.request("load model A", source="chat", key="model-a")
        self.assertFalse(result["granted"])
        self.assertEqual(result["mode"], "ask")
        self.assertEqual(len(self.gate.snapshot()["pending"]), 1)

    def test_same_key_reuses_pending_request(self) -> None:
        first = self.gate.request("load", source="chat", key="model-a")
        second = self.gate.request("load", source="chat", key="model-a")
        self.assertEqual(first["request"]["id"], second["request"]["id"])
        self.assertEqual(len(self.gate.snapshot()["pending"]), 1)

    def test_approval_is_one_shot(self) -> None:
        req = self.gate.request("load", source="chat", key="model-a")["request"]
        self.gate.decide(req["id"], "approve")
        self.assertTrue(self.gate.request("load", source="chat", key="model-a")["granted"])
        again = self.gate.request("load", source="chat", key="model-a")
        self.assertFalse(again["granted"])
        self.assertIsNotNone(again["request"])

    def test_approval_does_not_cover_other_key(self) -> None:
        req = self.gate.request("load", source="chat", key="model-a")["request"]
        self.gate.decide(req["id"], "approve")
        self.assertFalse(self.gate.request("load", source="chat", key="model-b")["granted"])

    def test_deny(self) -> None:
        req = self.gate.request("load", source="chat", key="model-a")["request"]
        decided = self.gate.decide(req["id"], "deny")
        self.assertEqual(decided["decision"], "deny")
        self.assertFalse(self.gate.request("load", source="chat", key="model-a")["granted"])

    def test_repeat_decision_is_idempotent(self) -> None:
        req = self.gate.request("load", source="chat", key="model-a")["request"]
        self.gate.decide(req["id"], "approve")
        repeat = self.gate.decide(req["id"], "approve")
        self.assertEqual(repeat["id"], req["id"])
        self.assertEqual(self.gate.snapshot()["approved_keys"], ["model-a"])

    def test_block_and_allow_modes(self) -> None:
        self.gate.set_mode("block")
        self.assertTrue(self.gate.request("load", source="chat", key="k")["blocked"])
        self.gate.set_mode("allow")
        self.assertTrue(self.gate.request("load", source="chat", key="k")["granted"])

    def test_bad_inputs(self) -> None:
        with self.assertRaises(GpuGateError):
            self.gate.set_mode("yes")
        with self.assertRaises(GpuGateError):
            self.gate.request("load", source="chat", key="")
        with self.assertRaises(GpuGateError):
            self.gate.decide("gpu_missing", "approve")

    def test_corrupt_state_falls_back_to_ask(self) -> None:
        self.gate.state_path.write_text('{"mode": "anything"}', encoding="utf-8")
        self.assertEqual(self.gate.snapshot()["mode"], "ask")
        self.gate.state_path.write_text("not json", encoding="utf-8")
        self.assertEqual(self.gate.snapshot()["mode"], "ask")


class FileEditGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.gate = FileEditGate(self.root / "file_edit_gate.json")
        self.target = self.root / "config.toml"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _approve(self, path: Path, content: str) -> None:
        req = self.gate.request(path, content)["request"]
        self.gate.decide(req["id"], True)

    def test_key_depends_on_path_and_content(self) -> None:
        self.assertNotEqual(edit_key("a.txt", "x"), edit_key("a.txt", "y"))
        self.assertNotEqual(edit_key("a.txt", "x"), edit_key("b.txt", "x"))

    def test_unapproved_edit_is_not_written(self) -> None:
        result = self.gate.write_if_approved(self.target, "mode = 1\n")
        self.assertFalse(result["granted"])
        self.assertFalse(self.target.exists())

    def test_approved_edit_is_written_once(self) -> None:
        self._approve(self.target, "mode = 1\n")
        self.assertTrue(self.gate.write_if_approved(self.target, "mode = 1\n")["granted"])
        self.assertEqual(self.target.read_text(encoding="utf-8"), "mode = 1\n")
        self.assertFalse(self.gate.write_if_approved(self.target, "mode = 1\n")["granted"])

    def test_approval_cannot_be_reused_for_other_content(self) -> None:
        self._approve(self.target, "mode = 1\n")
        result = self.gate.write_if_approved(self.target, "mode = 2\n")
        self.assertFalse(result["granted"])
        self.assertFalse(self.target.exists())

    def test_approval_cannot_be_moved_to_other_path(self) -> None:
        self._approve(self.target, "mode = 1\n")
        other = self.root / "other.toml"
        self.assertFalse(self.gate.write_if_approved(other, "mode = 1\n")["granted"])
        self.assertFalse(other.exists())

    def test_check_without_consume(self) -> None:
        self._approve(self.target, "mode = 1\n")
        peek = self.gate.request(self.target, "mode = 1\n", consume=False)
        self.assertTrue(peek["granted"])
        self.assertTrue(self.gate.write_if_approved(self.target, "mode = 1\n")["granted"])

    def test_denied_edit_stays_blocked(self) -> None:
        req = self.gate.request(self.target, "mode = 1\n")["request"]
        self.gate.decide(req["id"], False)
        self.assertFalse(self.gate.write_if_approved(self.target, "mode = 1\n")["granted"])

    def test_metadata_is_truncated_and_stringified(self) -> None:
        req = self.gate.request(self.target, "x", {"reason": "r" * 900, "n": 3})["request"]
        self.assertEqual(len(req["metadata"]["reason"]), 500)
        self.assertEqual(req["metadata"]["n"], "3")

    def test_unknown_request(self) -> None:
        with self.assertRaises(FileEditGateError):
            self.gate.decide("edit_missing", True)


if __name__ == "__main__":
    unittest.main()
