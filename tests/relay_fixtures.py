"""Signed relay headers and a stand-in for the worker pools, shared by the relay
tests."""
import asyncio
import logging
import threading
import time
import uuid

from src.server import relay_gate
from src.server.worker import GenerationCancelled

SECRET = "relay-secret-for-tests-5f1c"
TOKEN = "access-token-secret-9b2e"


def signed(method, path, *, secret=SECRET, now=None, **identity):
    """The headers MotionCrossOL's relay sends with a request
    (src/server/relay_gate.py): ``identity`` takes user, client_ip, priority,
    charge and credits. A job handshake gets a charge id of its own unless one
    is given."""
    if method == "WS" and "charge" not in identity:
        identity["charge"] = uuid.uuid4().hex
    names = ("user", "client_ip", "priority", "charge", "credits")
    values = ["" if identity.get(name) is None else str(identity[name]) for name in names]
    time_value = str(int(time.time() if now is None else now))
    headers = {"X-MCX-Time": time_value,
               "X-MCX-Signature": relay_gate.sign(secret, method, path, time_value, values)}
    for name, value in zip(names, values):
        if value:
            headers["X-MCX-" + {"client_ip": "Client-IP"}.get(name, name.capitalize())] = value
    return headers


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
        """The one request summary line."""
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
        self.info = {"predict_transform": None, "candidate_count": 4}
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
        return [(self.make_payload(index), {}) for index in range(self.samples or params["num_samples"])]
