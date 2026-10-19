from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_agent_core.eval_harness import evaluate
from local_agent_core.preflight import gpu_backend_claimed, port_is_listening
from local_agent_core.tool_guard import GuardError, resolve_workspace_path, validate_call
from local_agent_core.tool_loop import run_turn
from local_agent_core.transport_gate import IdentityGate


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "synthetic"


class ToolLoopTests(unittest.TestCase):
    def test_native_multi_call(self) -> None:
        message = {
            "tool_calls": [
                {"function": {"name": "echo", "arguments": {"text": "one"}}},
                {"function": {"name": "echo", "arguments": json.dumps({"text": "two"})}},
            ]
        }
        results = run_turn(message, {"echo": lambda text: text})
        self.assertEqual([item["result"] for item in results], ["one", "two"])
        self.assertTrue(all(item["source"] == "native" for item in results))

    def test_legacy_fallback(self) -> None:
        message = {"content": 'ignored\nTOOL: echo {"text": "hi"}\n'}
        results = run_turn(message, {"echo": lambda text: text})
        self.assertEqual(results[0]["source"], "legacy")
        self.assertEqual(results[0]["result"], "hi")

    def test_unknown_tool_rejected(self) -> None:
        message = {"tool_calls": [{"function": {"name": "explode", "arguments": {}}}]}
        with self.assertRaises(GuardError):
            run_turn(message, {})


class GuardTests(unittest.TestCase):
    def test_workspace_relative_ok(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            target = workspace / "note.txt"
            target.write_text("ok", encoding="utf-8")
            resolved = resolve_workspace_path(workspace, "note.txt")
            self.assertEqual(resolved.read_text(encoding="utf-8"), "ok")

    def test_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            with self.assertRaises(GuardError):
                resolve_workspace_path(Path(raw), "../secret.txt")

    def test_whitelist(self) -> None:
        validate_call("echo", {"text": "x"})
        with self.assertRaises(GuardError):
            validate_call("echo", {"text": "x", "extra": 1})


class TransportTests(unittest.TestCase):
    def test_unpaired_denied(self) -> None:
        gate = IdentityGate()
        self.assertFalse(gate.allow("alice", "echo", remote=True))

    def test_remote_cannot_read_workspace(self) -> None:
        gate = IdentityGate()
        gate.pair("alice")
        self.assertFalse(gate.allow("alice", "read_workspace_file", remote=True))
        self.assertTrue(gate.allow("alice", "echo", remote=True))


class EvalTests(unittest.TestCase):
    def test_synthetic_corpus_aggregates_only(self) -> None:
        report = evaluate(FIXTURES)
        self.assertIn("corpus_sha256", report)
        blob = json.dumps(report)
        self.assertNotIn("title:", blob)
        self.assertGreaterEqual(report["corpus_file_count"], 3)
        self.assertGreaterEqual(report["invalid_count"], 1)


class PreflightTests(unittest.TestCase):
    def test_loopback_only(self) -> None:
        with self.assertRaises(ValueError):
            port_is_listening("8.8.8.8", 80)
        claimed = gpu_backend_claimed(port=9)
        self.assertIn(claimed.ok, {True, False})


if __name__ == "__main__":
    unittest.main()
