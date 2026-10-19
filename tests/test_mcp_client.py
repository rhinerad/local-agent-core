from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from local_agent_core import comfy_fallback
from local_agent_core.mcp_client import (
    McpClient,
    McpError,
    McpTimeout,
    child_env,
    comfy_url,
    encode_message,
    parse_frames,
    unwrap_tool_result,
)

MOCK_SERVER = Path(__file__).resolve().parent / "fixtures" / "mock_mcp_server.py"


def mock_client(**kwargs) -> McpClient:
    env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "PATH"}}
    return McpClient(argv=[sys.executable, "-I", str(MOCK_SERVER)], env=env,
                     handshake_s=10, **kwargs)


class FramingTests(unittest.TestCase):
    def test_encode_is_one_line(self) -> None:
        self.assertTrue(encode_message({"a": 1}).endswith(b"\n"))
        self.assertEqual(encode_message({"a": 1}).count(b"\n"), 1)

    def test_parse_ndjson_with_preamble(self) -> None:
        buf = bytearray(b'downloading...\n{"id":1}\n{"id":2}\n{"id":')
        self.assertEqual(parse_frames(buf), [{"id": 1}, {"id": 2}])
        self.assertEqual(bytes(buf), b'{"id":')

    def test_parse_content_length(self) -> None:
        body = b'{"id":7}'
        buf = bytearray(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.assertEqual(parse_frames(buf), [{"id": 7}])

    def test_tool_error_raises(self) -> None:
        with self.assertRaises(McpError):
            unwrap_tool_result({"isError": True, "content": [{"type": "text", "text": "x"}]})

    def test_text_result_json_decoded(self) -> None:
        result = {"content": [{"type": "text", "text": '{"ok": true}'}]}
        self.assertEqual(unwrap_tool_result(result), {"ok": True})


class ConfigTests(unittest.TestCase):
    def test_non_loopback_url_refused(self) -> None:
        with mock.patch.dict(os.environ, {"COMFYUI_URL": "http://example.invalid:8188"}):
            with self.assertRaises(McpError):
                comfy_url()

    def test_child_env_targets_loopback(self) -> None:
        with mock.patch.dict(os.environ, {"COMFYUI_URL": "http://127.0.0.1:8190"}):
            env = child_env()
        self.assertEqual(env["COMFYUI_PORT"], "8190")
        self.assertEqual(env["COMFYUI_MCP_AUTO_UPDATE_DISABLE"], "1")


class LiveMockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = mock_client(stall_s=10)

    def tearDown(self) -> None:
        self.client.close()

    def test_spawn_false_never_starts(self) -> None:
        with self.assertRaises(McpError) as ctx:
            self.client.call("queue", {"action": "list"}, spawn=False)
        self.assertIn("not started", str(ctx.exception))
        self.assertFalse(self.client.ready())

    def test_call_after_start(self) -> None:
        self.assertEqual(self.client.call("queue", {"action": "list"}), {"running": 0, "pending": 2})
        self.assertTrue(self.client.ready())
        # Once running, spawn=False calls reuse the live session.
        self.assertEqual(self.client.call("clear_vram", spawn=False), "VRAM cleared successfully")

    def test_tool_and_rpc_errors(self) -> None:
        with self.assertRaises(McpError):
            self.client.call("fail")
        with self.assertRaises(McpError):
            self.client.call("no_such_tool")

    def test_timeout(self) -> None:
        with self.assertRaises(McpTimeout):
            self.client.call("slow", timeout=1)


class FallbackTests(unittest.TestCase):
    URL = "http://127.0.0.1:8188"

    def test_http_answer_used_without_mcp(self) -> None:
        mcp_call = mock.Mock()
        idle, meta = comfy_fallback.queue_idle(
            http_get=lambda url, t: {"queue_running": [], "queue_pending": []},
            mcp_call=mcp_call, base_url=self.URL)
        self.assertTrue(idle)
        self.assertEqual(meta["source"], "http")
        mcp_call.assert_not_called()

    def test_mcp_used_only_when_http_unreadable(self) -> None:
        def broken(url, timeout):
            raise OSError("synthetic")
        mcp_call = mock.Mock(return_value={"running": 1, "pending": 0})
        idle, meta = comfy_fallback.queue_idle(http_get=broken, mcp_call=mcp_call, base_url=self.URL)
        self.assertFalse(idle)
        self.assertEqual(meta["source"], "mcp")
        self.assertFalse(mcp_call.call_args.kwargs["spawn"])

    def test_both_unreadable_is_not_idle(self) -> None:
        def broken(url, timeout):
            raise OSError("synthetic")
        mcp_call = mock.Mock(side_effect=McpError("MCP client is not started"))
        idle, meta = comfy_fallback.queue_idle(http_get=broken, mcp_call=mcp_call, base_url=self.URL)
        self.assertFalse(idle)
        self.assertIn("mcp_error", meta)

    def test_clear_vram_uses_http_when_mcp_not_started(self) -> None:
        posts = []
        mcp_call = mock.Mock(side_effect=McpError("MCP client is not started"))
        ok, why = comfy_fallback.clear_vram(
            vram_used=lambda: 300, mcp_call=mcp_call, base_url=self.URL,
            http_post=lambda url, body, t: posts.append(url) or 200)
        self.assertTrue(ok, why)
        self.assertEqual(posts, [self.URL + "/free"])
        self.assertFalse(mcp_call.call_args.kwargs["spawn"])

    def test_clear_vram_uses_running_mcp_session(self) -> None:
        http_post = mock.Mock()
        ok, why = comfy_fallback.clear_vram(
            vram_used=lambda: 300, http_post=http_post, base_url=self.URL,
            mcp_call=mock.Mock(return_value="VRAM cleared successfully"))
        self.assertTrue(ok, why)
        self.assertIn("mcp", why)
        http_post.assert_not_called()

    def test_clear_vram_verifies_memory(self) -> None:
        ok, why = comfy_fallback.clear_vram(
            vram_used=lambda: 5000, base_url=self.URL, http_post=lambda u, b, t: 200)
        self.assertFalse(ok)
        self.assertIn("5000", why)
        ok, _ = comfy_fallback.clear_vram(
            vram_used=lambda: None, base_url=self.URL, http_post=lambda u, b, t: 200)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
