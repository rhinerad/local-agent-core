from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent_core.sandbox_guard import mode_is_write, path_allowed
from local_agent_core.sandbox_runner import SandboxError, run_python


class PathRuleTests(unittest.TestCase):
    def test_write_modes(self) -> None:
        self.assertFalse(mode_is_write("r"))
        self.assertFalse(mode_is_write("rb"))
        for mode in ("w", "a", "x", "r+", "wb"):
            self.assertTrue(mode_is_write(mode), mode)

    def test_run_dir_and_interpreter_roots(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            run_dir = root / "run"
            lib = root / "lib"
            run_dir.mkdir()
            lib.mkdir()
            roots = (lib,)
            self.assertTrue(path_allowed(run_dir / "a.txt", run_dir, for_write=True, interp_roots=roots))
            self.assertTrue(path_allowed(lib / "m.py", run_dir, for_write=False, interp_roots=roots))
            self.assertFalse(path_allowed(lib / "m.py", run_dir, for_write=True, interp_roots=roots))
            self.assertFalse(path_allowed(root / "x.txt", run_dir, for_write=False, interp_roots=roots))
            self.assertFalse(path_allowed(run_dir / ".." / "x.txt", run_dir, for_write=True, interp_roots=roots))


class SandboxRunTests(unittest.TestCase):
    """Each test starts a real child interpreter under the guard."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.sandbox = self.base / "sandbox"
        self.outside = self.base / "outside.txt"
        self.outside.write_text("synthetic outside file", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_code(self, code: str, **kwargs) -> dict:
        return run_python(code, self.sandbox, timeout=kwargs.pop("timeout", 30), **kwargs)

    def test_plain_code_runs(self) -> None:
        result = self.run_code("import json\nprint(json.dumps({'sum': 1 + 2}))")
        self.assertEqual(result["exit_code"], 0, result["stderr"])
        self.assertIn('"sum": 3', result["stdout"])
        self.assertFalse(result["network"])

    def test_write_inside_run_dir(self) -> None:
        code = "open('note.txt', 'w').write('ok')\nprint(open('note.txt').read())"
        result = self.run_code(code)
        self.assertEqual(result["exit_code"], 0, result["stderr"])
        self.assertIn("ok", result["stdout"])

    def test_read_outside_refused(self) -> None:
        for code in (
            f"open({str(self.outside)!r}).read()",
            f"import pathlib\npathlib.Path({str(self.outside)!r}).read_text()",
        ):
            result = self.run_code(code)
            self.assertNotEqual(result["exit_code"], 0)
            self.assertIn("PermissionError", result["stderr"])

    def test_write_outside_refused(self) -> None:
        target = self.base / "escape.txt"
        result = self.run_code(f"open({str(target)!r}, 'w').write('x')")
        self.assertNotEqual(result["exit_code"], 0)
        self.assertFalse(target.exists())

    def test_subprocess_refused(self) -> None:
        result = self.run_code("import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'print(1)'])")
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("process creation is disabled", result["stderr"])

    def test_network_refused(self) -> None:
        for code in (
            "import socket\nsocket.socket()",
            "import socket\nsocket.getaddrinfo('localhost', 80)",
            "import urllib.request\nurllib.request.urlopen('http://127.0.0.1:9', timeout=2)",
        ):
            result = self.run_code(code)
            self.assertNotEqual(result["exit_code"], 0, code)
            self.assertIn("network is disabled", result["stderr"], code)

    def test_network_flag_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.run_code("print(1)", allow_network=True)

    def test_timeout(self) -> None:
        result = self.run_code("while True:\n    pass", timeout=2)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["exit_code"], -1)

    def test_oversized_code_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.run_code("#" * 200_001)


if __name__ == "__main__":
    unittest.main()
