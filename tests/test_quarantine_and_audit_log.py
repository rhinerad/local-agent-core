from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from local_agent_core.audit_log import AuditLog, redact, summarize_args
from local_agent_core.quarantine import QuarantineError, QuarantineStore

# Synthetic secrets are built from parts so the repo's own secret scanner
# does not flag this test file.
FAKE_KEY_NAME = "api" + "_key"
FAKE_SECRET = "synthetic-not-real-1234567890"
FAKE_EMAIL = "someone" + "@" + "example.invalid"
FAKE_WIN_PATH = "Z" + ":" + "\\" + "Users\\someone\\secret.txt"
FAKE_UNIX_PATH = "/" + "home/someone/notes.txt"


class QuarantineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.store = QuarantineStore(self.base / "quarantine")
        self.body = b"synthetic downloaded bytes"
        self.digest = self.store.put(self.body, source="https://example.invalid/file.bin")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_new_download_is_held(self) -> None:
        self.assertEqual(self.digest, hashlib.sha256(self.body).hexdigest())
        self.assertEqual(self.store.state(self.digest), "held")

    def test_held_item_cannot_be_released(self) -> None:
        with self.assertRaises(QuarantineError):
            self.store.release(self.digest, self.base / "out")
        self.assertFalse((self.base / "out").exists())

    def test_rejected_item_cannot_be_released(self) -> None:
        self.store.decide(self.digest, False, reviewer="tester", reason="unknown publisher")
        with self.assertRaises(QuarantineError):
            self.store.release(self.digest, self.base / "out")

    def test_approved_item_released_with_same_bytes(self) -> None:
        self.store.decide(self.digest, True, reviewer="tester")
        target = self.store.release(self.digest, self.base / "out")
        self.assertEqual(target.read_bytes(), self.body)

    def test_tampered_bytes_not_released(self) -> None:
        self.store.decide(self.digest, True, reviewer="tester")
        (self.store.root / self.digest / "body.bin").write_bytes(b"swapped")
        with self.assertRaises(QuarantineError):
            self.store.release(self.digest, self.base / "out")

    def test_expected_digest_mismatch_refused(self) -> None:
        with self.assertRaises(QuarantineError):
            self.store.put(b"other bytes", source="x", expected_digest=self.digest)

    def test_duplicate_keeps_bytes_and_logs(self) -> None:
        self.store.decide(self.digest, True, reviewer="tester")
        self.store.put(self.body, source="mirror")
        self.assertEqual(self.store.state(self.digest), "approved")
        events = [e["event"] for e in self.store.events(self.digest)]
        self.assertEqual(events, ["stored", "state", "state", "duplicate"])

    def test_reviewer_required_and_digest_checked(self) -> None:
        with self.assertRaises(QuarantineError):
            self.store.decide(self.digest, True, reviewer=" ")
        with self.assertRaises(QuarantineError):
            self.store.state("../escape")


class RedactionTests(unittest.TestCase):
    def test_credentials_paths_and_email_removed(self) -> None:
        text = (f"{FAKE_KEY_NAME}={FAKE_SECRET} file {FAKE_WIN_PATH} "
                f"and {FAKE_UNIX_PATH} mail {FAKE_EMAIL}")
        out = redact(text)
        for leaked in (FAKE_SECRET, FAKE_WIN_PATH, FAKE_UNIX_PATH, FAKE_EMAIL):
            self.assertNotIn(leaked, out)
        self.assertIn("<REDACTED_CREDENTIAL>", out)
        self.assertIn("<LOCAL_PATH>", out)
        self.assertIn("<EMAIL>", out)

    def test_bearer_and_key_shapes_removed(self) -> None:
        bearer = "Bear" + "er abcdefghijklmnop123"
        key = "sk" + "-" + "abcdefghijklmnop1234"
        out = redact(f"{bearer} then {key}")
        self.assertNotIn("abcdefghijklmnop", out)

    def test_length_cap(self) -> None:
        self.assertEqual(len(redact("x" * 2000, limit=100)), 103)

    def test_args_summary_hashes_body(self) -> None:
        args = {"path": FAKE_WIN_PATH, "content": "file body " * 50, "name": "a"}
        summary = summarize_args(args)
        self.assertEqual(summary["keys"], ["content", "name", "path"])
        self.assertNotIn("content", summary)
        self.assertEqual(summary["path"], "<LOCAL_PATH>")
        self.assertEqual(len(summary["sha256"]), 64)


class AuditLogTests(unittest.TestCase):
    def test_appends_without_rewriting(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            log = AuditLog(Path(raw) / "audit.jsonl")
            log.tool_call(source="chat", tool="read_file", args={"path": "a.txt"}, outcome="ok")
            first = log.path.read_bytes()
            log.tool_call(source="phone", tool="write_file",
                          args={"path": "b.txt", FAKE_KEY_NAME: FAKE_SECRET},
                          outcome="denied", detail=f"{FAKE_KEY_NAME}={FAKE_SECRET}")
            self.assertTrue(log.path.read_bytes().startswith(first))
            records = log.read()
            self.assertEqual([r["outcome"] for r in records], ["ok", "denied"])
            self.assertNotIn(FAKE_SECRET, log.path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
