"""Tiny stand-in MCP server for tests. Speaks newline-delimited JSON-RPC."""
import json
import sys
import time

print("mock-mcp ready", file=sys.stderr, flush=True)
# Simulate npx noise on stdout before the first real message.
sys.stdout.write("npm notice fetching package\n")
sys.stdout.flush()


def reply(req_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def text(value, is_error=False):
    return {"content": [{"type": "text", "text": value}], "isError": is_error}


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if "id" not in msg:
        continue  # notification
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        reply(msg["id"], {"serverInfo": {"name": "mock", "version": "0"}})
    elif method == "tools/call":
        name = params.get("name")
        # A progress notification first, to check the client skips it.
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress"}) + "\n")
        if name == "queue":
            reply(msg["id"], text(json.dumps({"running": 0, "pending": 2})))
        elif name == "clear_vram":
            reply(msg["id"], text("VRAM cleared successfully"))
        elif name == "fail":
            reply(msg["id"], text("synthetic tool failure", is_error=True))
        elif name == "slow":
            time.sleep(5)
            reply(msg["id"], text("late"))
        else:
            reply(msg["id"], error={"code": -32601, "message": "unknown tool"})
    else:
        reply(msg["id"], error={"code": -32601, "message": "unknown method"})
