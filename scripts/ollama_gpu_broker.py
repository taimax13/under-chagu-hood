#!/usr/bin/env python3
"""Under Chagu Hood: tiny priority broker for one constrained Ollama GPU.

This is a scheduling-layer optimization, not a kernel optimization. It gives
multiple local clients one controlled queue in front of one Ollama daemon.

Start:

    python3 ollama_gpu_broker.py --backend http://127.0.0.1:11434 --port 18080

Call:

    curl -s http://127.0.0.1:18080/generate \
      -H 'Content-Type: application/json' \
      -d '{"model":"llama3.2:3b","prompt":"say hi","priority":5}'

Lower priority numbers run first. Same-model requests are slightly favored to
reduce model swap thrash.
"""

from __future__ import annotations

import argparse
import itertools
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(order=True)
class BrokerJob:
    sort_key: tuple[int, int, int]
    request_id: int = field(compare=False)
    payload: dict[str, Any] = field(compare=False)
    done: threading.Event = field(default_factory=threading.Event, compare=False)
    response: dict[str, Any] | None = field(default=None, compare=False)
    error: str | None = field(default=None, compare=False)


class BrokerState:
    def __init__(self, backend: str) -> None:
        self.backend = backend.rstrip("/")
        self.jobs: queue.PriorityQueue[BrokerJob] = queue.PriorityQueue()
        self.ids = itertools.count(1)
        self.loaded_model = ""
        self.lock = threading.Lock()
        self.started_at = time.time()

    def submit(self, payload: dict[str, Any]) -> BrokerJob:
        priority = int(payload.pop("priority", 10))
        model = str(payload.get("model", ""))
        with self.lock:
            same_model_bonus = 0 if model and model == self.loaded_model else 1
            request_id = next(self.ids)
        job = BrokerJob((priority, same_model_bonus, request_id), request_id, payload)
        self.jobs.put(job)
        return job

    def worker(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                response = self._call_ollama(job.payload)
                model = str(job.payload.get("model", ""))
                with self.lock:
                    if model:
                        self.loaded_model = model
                job.response = response
            except Exception as exc:  # noqa: BLE001 - return errors to waiting client.
                job.error = str(exc)
            finally:
                job.done.set()
                self.jobs.task_done()

    def _call_ollama(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = dict(payload)
        payload.setdefault("stream", False)
        payload.setdefault("keep_alive", "10m")
        req = urllib.request.Request(
            self.backend + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=1800) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama backend {self.backend}: {exc}") from exc


class BrokerHandler(BaseHTTPRequestHandler):
    state: BrokerState

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(404, {"error": "not found"})
            return
        with self.state.lock:
            loaded_model = self.state.loaded_model
        self._send_json(
            200,
            {
                "ok": True,
                "queued": self.state.jobs.qsize(),
                "loaded_model_hint": loaded_model,
                "uptime_s": round(time.time() - self.state.started_at, 1),
            },
        )

    def do_POST(self) -> None:
        if self.path != "/generate":
            self._send_json(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - malformed client input.
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        if "model" not in payload or "prompt" not in payload:
            self._send_json(400, {"error": "expected JSON with model and prompt"})
            return

        job = self.state.submit(payload)
        if not job.done.wait(timeout=1900):
            self._send_json(504, {"error": "request timed out in broker", "request_id": job.request_id})
            return
        if job.error:
            self._send_json(502, {"error": job.error, "request_id": job.request_id})
            return

        result = dict(job.response or {})
        result["broker_request_id"] = job.request_id
        self._send_json(200, result)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[broker] {self.address_string()} - {fmt % args}")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority broker for one Ollama backend.")
    parser.add_argument("--backend", default="http://127.0.0.1:11434")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()

    state = BrokerState(args.backend)
    BrokerHandler.state = state
    threading.Thread(target=state.worker, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), BrokerHandler)
    print(f"Broker listening on http://{args.host}:{args.port}, backend={args.backend}")
    server.serve_forever()


if __name__ == "__main__":
    main()
