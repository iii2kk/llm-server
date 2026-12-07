"""Fake inference engine for tests. Standard library only.

Started as a real process by the tests. It mimics the parts of llama-server /
Maya / Strata / YASAKANI that the proxy depends on: GET /health, POST
endpoints (echoed back as JSON), SSE streams in the three API formats, and
process trees that misbehave on exit.

Per-request behaviour is selected with extra keys in the JSON body:
  fake_stream: "ok" | "error" | "error_first" | "error_no_key" | "truncate"
  fake_delay:  seconds to wait after the first SSE event
  fake_wait_release: true to hold the rest of the SSE stream after the first
                     event until GET /release is called (10 second limit)
  fake_plain_404: true to answer with a plain-text 404
  fake_cut_error: true to send a 500 header and close in the middle of the body
  fake_gzip: true to send the SSE stream gzip-compressed (Content-Encoding: gzip)

GET /exit-parent makes the parent exit with code 3 after replying, leaving any
child process behind.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

STUBBORN_CHILD = (
    "import signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print('stubborn child running', flush=True)\n"
    "time.sleep(600)\n"
)

STATE: dict[str, Any] = {
    "started_at": time.monotonic(),
    "received": [],
    "child_pid": None,
}
LOCK = threading.Lock()
RELEASE = threading.Event()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", default="fake-engine")
    parser.add_argument("--ready-delay", type=float, default=0.0)
    parser.add_argument("--exit-immediately", type=int, default=None, metavar="CODE")
    parser.add_argument("--child", choices=("none", "sleep", "stubborn"), default="none")
    parser.add_argument("--parent-exit-immediately", action="store_true")
    args, _unknown = parser.parse_known_args()
    return args


ARGS = parse_args()


def start_child() -> None:
    if ARGS.child == "sleep":
        child = subprocess.Popen(["sleep", "600"], stdout=subprocess.DEVNULL)
    elif ARGS.child == "stubborn":
        # Inherits stdout, so the proxy's pipe stays open while this child lives.
        child = subprocess.Popen([sys.executable, "-c", STUBBORN_CHILD])
    else:
        return
    STATE["child_pid"] = child.pid
    print(f"child pid {child.pid}", flush=True)


def sse(data: Any, event: str | None = None) -> bytes:
    text = data if isinstance(data, str) else json.dumps(data)
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {text}\n\n".encode()


def chat_events(variant: str) -> list[bytes]:
    error = sse({"error": {"message": "fake failure", "type": "server_error"}})
    first = sse({
        "id": "chatcmpl-fake",
        "model": ARGS.name,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}],
    })
    if variant == "error_first":
        return [error]
    events = [first, sse({"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]})]
    if variant == "error":
        return events + [error]
    if variant == "truncate":
        return events
    return events + [sse("[DONE]")]


def anthropic_events(variant: str) -> list[bytes]:
    def event(data: dict[str, Any]) -> bytes:
        return sse(data, event=str(data["type"]))

    error = event({"type": "error", "error": {"type": "overloaded_error", "message": "fake failure"}})
    if variant == "error_first":
        return [error]
    events = [
        event({
            "type": "message_start",
            "message": {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": ARGS.name,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 5, "output_tokens": 0},
            },
        }),
        event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        event({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
        event({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
        event({"type": "content_block_stop", "index": 0}),
        event({
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_fake", "name": "get_weather", "input": {}},
        }),
        event({
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": "{\"city\": "},
        }),
        event({
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": "\"Tokyo\"}"},
        }),
        event({"type": "content_block_stop", "index": 1}),
    ]
    if variant == "error":
        return events + [error]
    if variant == "truncate":
        return events
    return events + [
        event({
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 7},
        }),
        event({"type": "message_stop"}),
    ]


def responses_events(variant: str) -> list[bytes]:
    def event(data: dict[str, Any]) -> bytes:
        return sse(data, event=str(data["type"]))

    base = {"id": "resp_fake", "object": "response", "model": ARGS.name}
    failed = event({
        "type": "response.failed",
        "response": {**base, "status": "failed", "output": [], "error": {"code": "server_error", "message": "fake failure"}},
    })
    error_no_key = event({"type": "error", "code": "server_error", "message": "fake failure"})
    if variant == "error_first":
        return [failed]
    events = [
        event({"type": "response.created", "response": {**base, "status": "in_progress", "output": []}}),
        event({"type": "response.output_text.delta", "delta": "Hel"}),
        event({"type": "response.output_text.delta", "delta": "lo"}),
    ]
    if variant == "error":
        return events + [failed]
    if variant == "error_no_key":
        return events + [error_no_key]
    if variant == "truncate":
        return events
    return events + [
        event({
            "type": "response.completed",
            "response": {
                **base,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello"}],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
            },
        }),
    ]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def send_body(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, payload: Any) -> None:
        self.send_body(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:
        if self.path == "/health":
            if time.monotonic() - STATE["started_at"] < ARGS.ready_delay:
                self.send_json(503, {"status": "loading"})
            else:
                self.send_json(200, {"status": "ok"})
            return
        if self.path == "/exit-parent":
            self.send_json(200, {"exiting": True})
            self.wfile.flush()
            print("parent exiting, child left behind", flush=True)
            os._exit(3)
        if self.path == "/release":
            RELEASE.set()
            self.send_json(200, {"released": True})
            return
        if self.path == "/debug":
            with LOCK:
                received = list(STATE["received"])
            self.send_json(
                200,
                {
                    "name": ARGS.name,
                    "argv": sys.argv,
                    "env": dict(os.environ),
                    "cwd": os.getcwd(),
                    "received": received,
                    "child_pid": STATE["child_pid"],
                },
            )
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = {"raw": raw.decode(errors="replace")}
        with LOCK:
            STATE["received"].append({"path": self.path, "model": payload.get("model")})

        if self.path == "/v1/messages/count_tokens" or payload.get("fake_plain_404"):
            self.send_body(404, b"Not Found: fake engine does not support this path", "text/plain; charset=utf-8")
            return

        if payload.get("fake_cut_error"):
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "cut')
            self.wfile.flush()
            self.close_connection = True
            return

        if not payload.get("stream"):
            self.send_json(
                200,
                {
                    "engine": ARGS.name,
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "json": payload,
                },
            )
            return

        variant = str(payload.get("fake_stream") or "ok")
        if self.path == "/v1/messages":
            events = anthropic_events(variant)
        elif self.path == "/v1/responses":
            events = responses_events(variant)
        else:
            events = chat_events(variant)
        if payload.get("fake_gzip"):
            body = gzip.compress(b"".join(events))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for index, event in enumerate(events):
            self.wfile.write(event)
            self.wfile.flush()
            if index == 0 and payload.get("fake_delay"):
                time.sleep(float(payload["fake_delay"]))
            if index == 0 and payload.get("fake_wait_release"):
                RELEASE.wait(10)
        self.close_connection = True


def main() -> None:
    if ARGS.exit_immediately is not None:
        print(f"exiting with {ARGS.exit_immediately}", flush=True)
        sys.exit(ARGS.exit_immediately)
    start_child()
    if ARGS.parent_exit_immediately:
        print("parent exiting immediately, child left behind", flush=True)
        os._exit(3)
    server = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    server.daemon_threads = True
    print(f"fake engine {ARGS.name} listening on {ARGS.host}:{ARGS.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
