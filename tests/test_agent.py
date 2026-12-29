"""Run with: python -m unittest discover tests

The end-to-end test drives the real SDK against a local server that replays
scripted streaming responses, so it needs no API key.
"""

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import anthropic

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import agent as app  # noqa: E402

SCENARIO = ROOT / "context_sample" / "scenario_1_requirement"


def text(value):
    return {"type": "text", "text": value}


def call(id_, tool, /, **args):
    return {"type": "tool_use", "id": id_, "name": tool, "input": args}


def sse(blocks, stop_reason):
    events = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            start, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [
            {"type": "content_block_start", "index": i, "content_block": start},
            {"type": "content_block_delta", "index": i, "delta": delta},
            {"type": "content_block_stop", "index": i},
        ]
    events += [
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class FakeAPI:
    def __init__(self, *replies):
        self.requests = []
        replies = list(replies)
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                api.requests.append(json.loads(body))
                payload = sse(*replies.pop(0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = anthropic.Anthropic(
            api_key="test", max_retries=0, base_url=f"http://127.0.0.1:{self.server.server_port}",
            http_client=anthropic.DefaultHttpxClient(trust_env=False))
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.folder = self.base / "project"
        self.folder.mkdir()
        (self.folder / "a.md").write_text("xin chào", encoding="utf-8")
        (self.folder / ".env").write_text("SECRET=1")
        (self.base / "outside.md").write_text("outside")
        self.ws = app.Workspace(self.folder, self.base / "out")

    def test_lists_and_reads_visible_files_only(self):
        self.assertEqual(self.ws.list_files(), "a.md")
        self.assertEqual(self.ws.read_file("a.md"), "xin chào")

    def test_refuses_paths_it_should_not_read(self):
        (self.folder / "link.md").symlink_to(self.base / "outside.md")
        (self.folder / "alias.md").symlink_to(self.folder / ".env")
        for path in ("../outside.md", str(self.base / "outside.md"), "link.md", ".env", "alias.md", "none.md", "a\0b"):
            with self.subTest(path), self.assertRaises(app.ToolError):
                self.ws.run("read_file", {"path": path})

    def test_all_frameworks_load(self):
        for name in app.FRAMEWORKS:
            self.assertIn("# MISSION", self.ws.load_framework(name))


class SessionTest(unittest.TestCase):
    def run_cli(self, api, inputs, out_dir):
        make = app.Workspace
        out = io.StringIO()
        with (mock.patch.object(app.anthropic, "Anthropic", return_value=api.client),
              mock.patch.object(app, "Workspace", lambda folder: make(folder, out_dir)),
              mock.patch("builtins.input", side_effect=inputs),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(out)):
            code = app.main([str(SCENARIO)])
        return code, out.getvalue()

    def test_full_session(self):
        with tempfile.TemporaryDirectory() as tmp, FakeAPI(
            ([call("t1", "list_files")], "tool_use"),
            ([call("t2", "read_file", path="01_prd_bnpl.md"), call("t3", "read_file", path="../nope")], "tool_use"),
            ([call("t4", "load_framework", name="socratic")], "tool_use"),
            ([text("Câu hỏi đầu tiên?")], "end_turn"),
            ([text("Câu hỏi thứ hai?")], "end_turn"),
            ([call("t5", "save_summary", markdown="# Tóm tắt")], "tool_use"),
            ([text("Làm việc này trước.")], "end_turn"),
        ) as api:
            code, out = self.run_cli(api, ["Vì tốc độ.", "/done"], tmp)
            saved = list(Path(tmp).glob("*.md"))
            self.assertEqual(code, 0, out)
            self.assertEqual([p.read_text(encoding="utf-8") for p in saved], ["# Tóm tắt\n"])
        self.assertIn("Câu hỏi đầu tiên?", out)
        results = api.requests[2]["messages"][-1]["content"]
        self.assertIn("BNPL", results[0]["content"])
        self.assertTrue(results[1]["is_error"])
        # History is append-only: every request extends the previous one.
        for before, after in zip(api.requests, api.requests[1:]):
            self.assertEqual(after["messages"][:len(before["messages"])], before["messages"])

    def test_failed_turn_is_rolled_back_and_session_continues(self):
        with tempfile.TemporaryDirectory() as tmp, FakeAPI(
            ([text("Q1?")], "end_turn"),
            ([call("t1", "save_summary", markdown="cut")], "max_tokens"),
            ([text("Q2?")], "end_turn"),
        ) as api:
            code, out = self.run_cli(api, ["lost", "kept", "/quit"], tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(code, 0)
        self.assertIn("max_tokens", out)
        self.assertEqual([m["content"] for m in api.requests[2]["messages"] if m["role"] == "user"][1:], ["kept"])

    def test_done_does_not_accept_an_earlier_summary(self):
        with tempfile.TemporaryDirectory() as tmp, FakeAPI(
            ([call("t1", "save_summary", markdown="early")], "tool_use"),
            ([text("Q1?")], "end_turn"),
            ([text("cut")], "max_tokens"),
            ([call("t2", "save_summary", markdown="final")], "tool_use"),
            ([text("Next.")], "end_turn"),
        ) as api:
            code, out = self.run_cli(api, ["/done", "/done"], tmp)
        self.assertEqual(code, 0)
        self.assertIn("Summary not saved", out)
        self.assertEqual(len(api.requests), 5)


if __name__ == "__main__":
    unittest.main()
