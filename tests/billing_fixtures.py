"""A stand-in for the site's charges API and for the worker pools, shared by the
billing tests."""
import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.server.worker import GenerationCancelled

SERVICE_KEY = "service-key-secret-5f1c"
TOKEN = "access-token-secret-9b2e"


@dataclass
class Reply:
    status: int = 200
    body: object = None
    delay: float = 0.0
    headers: tuple = ()


def refusal(status, code, delay=0.0):
    return Reply(status, {"statusCode": status, "data": {"code": code}}, delay)


class FakeSite:
    """``/api/backend/v1`` over real HTTP, on a thread.

    Every call is recorded. :meth:`script` queues replies for an action
    (``config``, ``reserve``, ``commit``, ``release``, ``heartbeat``); a reply
    without a body, or no reply at all, gets the normal answer after its delay.
    """

    def __init__(self):
        self.calls = []  # (action, charge id or None, body, authorization)
        self.version = 1
        self.priority = "normal"
        self.priorities = {"normal": 0, "high": 1}
        self.charges = {}  # idempotency key: charge id
        self._scripts = {}
        self._lock = threading.Lock()
        self._closing = threading.Event()
        site = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                site._serve(self)

            do_POST = do_GET

            def log_message(self, *args):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass  # A caller that timed out has closed its connection.

        self._server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._closing.set()
        self._server.shutdown()
        self._server.server_close()

    def script(self, action, *replies):
        with self._lock:
            self._scripts.setdefault(action, []).extend(replies)

    def of(self, action):
        with self._lock:
            return [call for call in self.calls if call[0] == action]

    def actions(self, *, without=("config",)):
        with self._lock:
            return [call[0] for call in self.calls if call[0] not in without]

    def wait_for(self, action, count=1, timeout=5.0):
        deadline = time.monotonic() + timeout
        while len(self.of(action)) < count:
            assert time.monotonic() < deadline, f"no {action} call; got {self.actions()}"
            time.sleep(0.005)
        return self.of(action)

    def _serve(self, request):
        length = int(request.headers.get("Content-Length") or 0)
        raw = request.rfile.read(length)
        body = json.loads(raw) if raw else None
        parts = request.path.removeprefix("/api/backend/v1").strip("/").split("/")
        action = {1: "config" if parts[0] == "config" else "reserve", 3: parts[-1]}.get(len(parts), "?")
        charge = parts[1] if len(parts) == 3 else None
        with self._lock:
            self.calls.append((action, charge, body, request.headers.get("Authorization")))
            queue = self._scripts.get(action)
            reply = queue.pop(0) if queue else Reply()
        if reply.delay and self._closing.wait(reply.delay):
            return
        payload = reply.body if reply.body is not None else self._answer(action, charge, body)
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        request.send_response(reply.status)
        for name, value in reply.headers:
            request.send_header(name, value)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        request.wfile.write(data)

    def _answer(self, action, charge, body):
        if action == "config":
            return {"version": self.version, "plans": [], "costs": {}, "priorities": self.priorities}
        if action == "reserve":
            with self._lock:
                charge = self.charges.setdefault(body["idempotency_key"], f"charge-{len(self.charges) + 1}")
            return {"charge_id": charge, "credits": 5, "priority": self.priority, "max_batch": 4,
                    "user_id": "user-1", "available_after": 95, "config_version": self.version}
        status = {"commit": "committed", "release": "released", "heartbeat": "reserved"}[action]
        return {"charge_id": charge, "status": status, "expires_at": "2026-01-01T00:00:00Z",
                "config_version": self.version}


class Lines(logging.Handler):
    """Every ``skintokens.serve`` log line."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def text(self):
        return "\n".join(record.getMessage() for record in list(self.records))

    def summaries(self):
        return [r for r in list(self.records) if " status=" in r.getMessage()]

    def summary(self, timeout=5.0):
        """The one request summary line, which follows the settle."""
        deadline = time.monotonic() + timeout
        while True:
            found = self.summaries()
            if found:
                assert len(found) == 1, [r.getMessage() for r in found]
                return found[0]
            assert time.monotonic() < deadline, self.text()
            time.sleep(0.005)


def payload(index):
    """Sample *index* of a :class:`StubPool` result; each has its own length."""
    return f"payload-{index};".encode() * (index + 1)


class StubPool:
    """Both worker pools in one, whose waiting and outcome the test controls."""

    def __init__(self):
        self.info = {"predict_transform": None}
        self.submissions = []  # (stage, priority)
        self.samples = None  # the number of outputs, else the request's num_samples
        self.make_payload = payload
        self.errors = {}  # stage: exception it raises
        # While set to an unset event, that stage waits (as if queued or running).
        self.gates = {}
        self.waiting = threading.Event()
        # While set to an unset event, a cancelled stage has not stopped yet.
        self.stop_gate = None
        self.cancelled = threading.Event()

    async def start(self):
        pass

    async def close(self):
        pass

    def would_queue(self):
        return False

    def status(self):
        return {"workers": 1, "queued": 0}

    def block(self, stage):
        self.gates[stage] = threading.Event()
        return self.gates[stage]

    async def submit(self, params, upload, *, cancelled=None, priority=0, **options):
        stage = params.get("stage", "infer")
        self.submissions.append((stage, priority))
        if options.get("on_start") is not None:  # The real pool calls it when a worker takes the job.
            await options["on_start"]()
        gate = self.gates.get(stage)
        if gate is not None:
            self.waiting.set()
            while not gate.is_set():
                if cancelled is not None and cancelled.is_set():
                    self.cancelled.set()
                    while self.stop_gate is not None and not self.stop_gate.is_set():
                        await asyncio.sleep(0.005)
                    raise GenerationCancelled("generation cancelled")
                await asyncio.sleep(0.005)
        if stage in self.errors:
            raise self.errors[stage]
        if stage == "prepare":
            return {"infer": b"points", "export": b"scene"}
        if stage == "infer":
            return b"predictions"
        return [self.make_payload(index) for index in range(self.samples or params["num_samples"])]
