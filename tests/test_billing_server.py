"""The gateway with billing on: reserve before the upload, commit once the result
frame is sent, release otherwise (README, "Accounts and Credits"); and the
one-frame result of every request, billed or not."""
import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import re
import socket
import struct
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import Field

import load_test
import serve
import skintokens_client
from billing_fixtures import (SERVICE_KEY, TOKEN, FakeSite, Lines, Reply, StubPool, payload,
                              refusal)
from src.errors import GenerationError, InputError
from src.server import billing
from src.server.config import GenParams
from src.server.pool import WorkerCrashed

HEADER = {"filename": "a.glb"}
UPLOAD = b"upload"


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    site = FakeSite()
    yield site
    site.close()


@pytest.fixture(autouse=True)
def log():
    handler = Lines()
    serve.logger.setLevel(logging.DEBUG)  # conftest restores it.
    serve.logger.addHandler(handler)
    yield handler
    serve.logger.removeHandler(handler)
    assert TOKEN not in handler.text() and SERVICE_KEY not in handler.text()


@pytest.fixture(autouse=True)
def output_root(monkeypatch, tmp_path):
    root = tmp_path / "outputs"
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(root))
    yield root
    for path in root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert TOKEN.encode() not in content and SERVICE_KEY.encode() not in content, path


class FourSamples(GenParams):
    """The parameters of a server allowing four samples, as Compose does."""
    num_samples: int = Field(default=1, ge=1, le=4)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in ("SITE_URL", "SERVICE_KEY", "SITE_TIMEOUT_SEC", "CHARGE_HEARTBEAT_SEC"):
        monkeypatch.delenv(f"SKINTOKENS_{name}", raising=False)
    monkeypatch.setattr(serve, "GenParams", FourSamples)


@pytest.fixture
def pool(monkeypatch):
    """One stub as both worker pools, started by the server's own lifespan."""
    pool = StubPool()
    monkeypatch.setattr(serve, "WorkerPool", lambda *args, **kwargs: pool)
    monkeypatch.setattr(serve, "visible_gpu_count", lambda: 1)
    return pool


@pytest.fixture
def billed(monkeypatch, site):
    """Billing on, against the fake site; returns the settings to change."""
    settings = {"url": site.url, "service_key": SERVICE_KEY, "timeout_sec": 5, "heartbeat_sec": 300}

    def from_env(env=None):
        values = dict(settings)
        return billing.BillingConfig(values.pop("url"), **values)

    monkeypatch.setattr(billing.BillingConfig, "from_env", from_env)
    return settings


@pytest.fixture
def client(pool, billed):
    # As MotionCrossOL's relay sends them: with the service key (src/server/relay_gate.py).
    with TestClient(serve.app, headers=RELAY) as client:
        serve.state.billing_service.retry_delays = (0.01, 0.01, 0.01)
        yield client
    assert serve.state.billing_service is None
    assert serve.state.admitted == 0


@pytest.fixture
def free_client(pool):
    with TestClient(serve.app) as client:
        yield client
    assert serve.state.admitted == 0


RELAY = {"Authorization": f"Bearer {SERVICE_KEY}"}


def header(*, auth=True, **extra):
    frame = {**HEADER, **extra}
    if auth is True:
        auth = {"access_token": TOKEN}
    if auth is not False:
        frame["auth"] = auth
    return frame


def terminal(ws):
    """The next ``done``, ``error`` or ``cancelled`` message."""
    while True:
        message = ws.receive_json()
        if message["stage"] in ("done", "error", "cancelled"):
            return message


def exchange(client, *, upload=UPLOAD, **extra):
    """One request to its end: ``(done or error message, result frame)``."""
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header(**extra))
        if upload is not None:
            ws.send_bytes(upload)
        message = terminal(ws)
        frame = ws.receive_bytes() if message["stage"] == "done" else None
    return message, frame


def samples_of(done, frame):
    assert sum(done["payload_sizes"]) == done["payload_size"] == len(frame)
    assert len(done["payload_sizes"]) == done["num_samples"]
    return skintokens_client._split_result(frame, done["payload_sizes"])


# ── result framing ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("billing_on", [False, True])
def test_a_request_gets_one_done_message_and_one_frame(request, pool, count, billing_on):
    client = request.getfixturevalue("client" if billing_on else "free_client")
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header(num_samples=count, seed=7))
        ws.send_bytes(UPLOAD)
        done = terminal(ws)
        frame = ws.receive_bytes()
        assert ws.receive()["type"] == "websocket.close"  # Nothing follows the frame.
    assert samples_of(done, frame) == [payload(index) for index in range(count)]
    if count == 1:
        assert frame == payload(0)
    assert done["num_samples"] == count and done["seed"] == 7 and "sample_index" not in done
    assert ("charge_id" in done) is billing_on


@pytest.mark.parametrize("sizes, frame", [(None, b"ab"), ([], b""), ([1], b"ab"), ([3], b"ab"),
                                          ([-1, 3], b"ab"), (["2"], b"ab")])
def test_the_client_refuses_sizes_that_do_not_fit_the_frame(sizes, frame):
    with pytest.raises(RuntimeError):
        skintokens_client._split_result(frame, sizes)


# ── billing off ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("auth", [False, None, "anything", {"access_token": 1},
                                  {"access_token": TOKEN, "parent_charge_id": "p"}])
def test_billing_off_makes_no_calls_and_ignores_auth(free_client, site, log, pool, auth):
    assert free_client.get("/health").json()["billing"] == "off"
    done, _ = exchange(free_client, auth=auth)
    assert done["stage"] == "done" and "charge_id" not in done and "code" not in done
    line = log.summary()
    assert " billing=off" in line.getMessage() and line.levelno == logging.INFO
    assert " op=" not in line.getMessage()
    assert site.calls == [] and {priority for _, priority in pool.submissions} == {0}


@pytest.mark.parametrize("env", [{"SKINTOKENS_SITE_URL": "https://site.example"},
                                 {"SKINTOKENS_SERVICE_KEY": "key"},
                                 {"SKINTOKENS_SITE_TIMEOUT_SEC": "never"}])
def test_an_invalid_configuration_fails_startup_before_any_model_loads(monkeypatch, env):
    monkeypatch.delenv("SKINTOKENS_BILLING", raising=False)
    started = []
    monkeypatch.setattr(serve, "WorkerPool", lambda *args, **kwargs: started.append(args))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="SKINTOKENS_"):
        with TestClient(serve.app):
            pass
    assert not started


def test_without_billing_or_billing_off_startup_fails(monkeypatch):
    monkeypatch.delenv("SKINTOKENS_BILLING", raising=False)
    started = []
    monkeypatch.setattr(serve, "WorkerPool", lambda *args, **kwargs: started.append(args))
    with pytest.raises(ValueError, match="billing is required"):
        with TestClient(serve.app):
            pass
    assert not started


def test_the_environment_turns_billing_on(pool, site, monkeypatch, log):
    monkeypatch.delenv("SKINTOKENS_BILLING", raising=False)
    monkeypatch.setenv("SKINTOKENS_SITE_URL", site.url)
    monkeypatch.setenv("SKINTOKENS_SERVICE_KEY", SERVICE_KEY)
    with TestClient(serve.app, headers=RELAY) as client:
        health = client.get("/health").json()
        assert health["billing"] == "ok" and health["status"] == "ok"
        assert not set(client.get("/limits").json()) & {"SITE_TIMEOUT_SEC", "CHARGE_HEARTBEAT_SEC",
                                                        "SITE_URL", "SERVICE_KEY"}
    assert site.actions(without=()) == ["config"]
    assert f"Billing is on, site={site.url}" in log.text()


def test_a_refused_service_key_fails_startup(pool, site, billed):
    site.script("config", refusal(401, "invalid_service_key"))
    with pytest.raises(RuntimeError, match="invalid_service_key"):
        with TestClient(serve.app):
            pass
    assert serve.state.billing_service is None and serve.state.pool is None


def test_billing_stops_when_the_pools_fail_to_start(pool, billed, monkeypatch):
    async def fail():
        raise RuntimeError("no model")

    monkeypatch.setattr(pool, "start", fail)
    with pytest.raises(RuntimeError, match="no model"):
        with TestClient(serve.app):
            pass
    assert serve.state.billing_service is None


# ── refusals ────────────────────────────────────────────────────────────────

def refused(client, log, output_root, *, auth=True, **extra):
    """A request refused before its upload (none is sent)."""
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header(auth=auth, **extra))
        error = terminal(ws)
    line = log.summary()
    assert "status=rejected" in line.getMessage(), line.getMessage()
    assert not output_root.exists()
    return error, line


@pytest.mark.parametrize("auth", [False, None, {}, {"access_token": ""}, {"access_token": None},
                                  {"parent_charge_id": "p"}])
def test_a_request_without_a_token_is_refused_before_its_upload(client, site, log, output_root,
                                                                pool, auth):
    error, line = refused(client, log, output_root, auth=auth)
    assert error == {"stage": "error", "message": "Sign in to use Rig", "code": "auth_required"}
    assert line.levelno == logging.WARNING and " op=rig " in line.getMessage()
    assert site.actions() == [] and pool.submissions == []
    assert serve.state.admitted == 0


@pytest.mark.parametrize("auth", ["token", [TOKEN], {"access_token": 1},
                                  {"access_token": [TOKEN]}])
def test_a_malformed_auth_is_a_client_error(client, site, log, output_root, auth):
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header(auth=auth))
        error = terminal(ws)
    assert error["message"].startswith("auth") and "code" not in error
    assert log.summary().levelno == logging.WARNING
    assert site.actions() == [] and not output_root.exists()


@pytest.mark.parametrize("status, code", [
    (401, "auth_required"), (402, "insufficient_credits"), (409, "batch_limit"),
    (409, "concurrency_limit"), (403, "account_suspended"),
])
def test_account_refusals_reach_the_client_with_their_code(client, site, log, output_root,
                                                           pool, status, code):
    site.script("reserve", refusal(status, code))
    error, line = refused(client, log, output_root)
    assert error["code"] == code and error["message"] and "busy" not in error
    assert line.levelno == logging.WARNING and " op=rig " in line.getMessage()
    assert site.actions() == ["reserve"] and pool.submissions == []
    assert serve.state.admitted == 0


@pytest.mark.parametrize("status, code", [
    (401, "invalid_service_key"), (403, "operation_not_allowed"), (400, "invalid_input"),
    (409, "idempotency_conflict")])
def test_configuration_errors_are_hidden_and_logged_as_errors(client, site, log, output_root,
                                                              status, code):
    site.script("reserve", refusal(status, code))
    error, line = refused(client, log, output_root)
    assert error == {"stage": "error", "message": "service unavailable"}
    assert line.levelno == logging.ERROR


@pytest.mark.parametrize("outage", ["timeout", "5xx", "refused"])
def test_an_outage_refuses_the_request_as_busy(client, site, log, output_root, pool, outage):
    service = serve.state.billing_service
    if outage == "refused":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        service.client.config = billing.BillingConfig(url, SERVICE_KEY, 5)
    elif outage == "timeout":
        service.client.config = billing.BillingConfig(site.url, SERVICE_KEY, 0.2)
        site.script("reserve", Reply(delay=1.5))
    else:
        # The lookups for the lost reservation fail too.
        site.script("reserve", *[Reply(503, {})] * 4)
    error, line = refused(client, log, output_root)
    assert error["code"] == "billing_unavailable" and error["busy"] is True
    assert line.levelno == logging.WARNING and pool.submissions == []
    health = client.get("/health").json()
    assert health["status"] == "ok"  # Billing changes only its own field.
    if outage == "timeout":
        site.wait_for("release")  # The charge the site may have made.
        assert "commit" not in site.actions()
    else:
        assert health["billing"] == "unavailable"


def test_a_full_server_is_refused_without_calling_the_site(client, site, monkeypatch):
    monkeypatch.setattr(serve, "_admission_limit", lambda: 0)
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        assert "server busy" in terminal(ws)["message"]
    assert site.actions() == []


def test_a_token_being_checked_holds_no_queue_slot(client, site, monkeypatch):
    # The site answers slowly and then refuses the token: meanwhile the request
    # takes none of the server's slots, so bogus tokens cannot fill the queue.
    monkeypatch.setattr(serve, "_admission_limit", lambda: 1)
    site.script("reserve", refusal(401, "auth_required", delay=0.5))
    with client.websocket_connect("/ws/generate") as first:
        first.send_json(header())
        site.wait_for("reserve")
        assert serve.state.admitted == 0 and serve.state.uploading == 0
        assert terminal(first)["code"] == "auth_required"
    assert serve.state.admitted == 0


def test_with_billing_only_the_relay_gets_in(pool, billed, site):
    from starlette.websockets import WebSocketDisconnect
    with TestClient(serve.app) as bare:
        for path in ("/health", "/limits"):
            assert bare.get(path).status_code == 401, path
        with pytest.raises(WebSocketDisconnect):
            with bare.websocket_connect("/ws/generate") as ws:
                ws.send_json(header())
                ws.send_bytes(UPLOAD)
                ws.receive_json()
    # Refused before the handler: nothing was reserved.
    assert site.actions() == []


def test_a_real_server_refuses_a_handshake_without_the_key(pool, billed, site):
    from websockets.legacy.client import connect
    from websockets.exceptions import InvalidStatusCode

    async def run():
        async with uvicorn_server(relay=False) as (_, port):
            with pytest.raises(InvalidStatusCode) as refused:
                async with connect(f"ws://127.0.0.1:{port}/ws/generate"):
                    pass
            return refused.value.status_code

    assert asyncio.run(run()) == 403
    assert site.actions() == []


# ── commit ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("count", [1, 4])
def test_a_delivered_result_is_committed_once(client, site, log, count):
    done, frame = exchange(client, num_samples=count,
                           auth={"access_token": TOKEN, "parent_charge_id": "theirs"})
    assert done["stage"] == "done" and done["charge_id"] == "charge-1"
    assert len(samples_of(done, frame)) == count
    line = log.summary()
    assert site.actions() == ["reserve", "commit"]
    assert ("op=rig charge=charge-1 credits=5 priority=normal user=user-1 "
            "settle=committed") in line.getMessage()
    assert "status=done" in line.getMessage() and line.levelno == logging.INFO
    ((_, _, body, authorization),) = site.of("reserve")
    assert body == {"access_token": TOKEN, "operation": "rig", "batch": count,
                    "request_ref": done["request_id"], "idempotency_key": done["request_id"]}
    assert authorization == f"Bearer {SERVICE_KEY}"
    assert site.of("commit")[0][1] == "charge-1"


@pytest.mark.parametrize("value, batch", [({}, 1), ({"num_samples": None}, 1),
                                          ({"num_samples": 2}, 2)])
def test_the_batch_is_the_number_of_samples(client, site, value, batch):
    done, _ = exchange(client, operation="bone_naming", **value)
    ((_, _, body, _),) = site.of("reserve")
    assert (body["operation"], body["batch"], done["num_samples"]) == ("rig", batch, batch)
    site.wait_for("commit")


@pytest.mark.parametrize("priority, rank", [("high", 1), ("normal", 0), ("unknown", 0)])
def test_the_reserved_priority_orders_every_stage(client, site, pool, priority, rank):
    site.priority = priority
    exchange(client)
    assert pool.submissions == [("prepare", rank), ("infer", rank), ("export", rank)]
    site.wait_for("commit")


# ── release ─────────────────────────────────────────────────────────────────

def assert_released(site, log, status):
    line = log.summary()
    assert site.actions() == ["reserve", "release"]
    assert f"status={status} " in line.getMessage(), line.getMessage()
    assert "settle=released" in line.getMessage()
    return line


def test_a_late_upload_releases(client, site, log, monkeypatch):
    monkeypatch.setattr(serve.config, "UPLOAD_TIMEOUT_SEC", 0.1)
    error, _ = exchange(client, upload=None)
    assert "not received" in error["message"]
    assert_released(site, log, "rejected")


def test_the_upload_timeout_starts_after_the_reserve(client, site, log, monkeypatch):
    monkeypatch.setattr(serve.config, "UPLOAD_TIMEOUT_SEC", 0.2)
    site.script("reserve", Reply(delay=0.5))
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        site.wait_for("reserve")
        time.sleep(0.55)
        ws.send_bytes(UPLOAD)
        assert terminal(ws)["stage"] == "done"
        ws.receive_bytes()


def test_a_text_upload_releases(client, site, log):
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        ws.send_text("not a file")
        assert "binary" in terminal(ws)["message"]
    assert_released(site, log, "rejected")


@pytest.mark.parametrize("stage, error, dumped", [
    ("prepare", InputError("no triangles"), False),
    ("infer", GenerationError("no usable rig"), True),
    ("infer", RuntimeError("boom"), True),
    ("export", WorkerCrashed("worker exited"), True),
])
def test_a_failed_generation_releases(client, site, log, pool, output_root, stage, error, dumped):
    pool.errors[stage] = error
    message, _ = exchange(client)
    assert message["stage"] == "error" and "code" not in message
    assert_released(site, log, "error")
    assert bool(list(output_root.glob("dump/*/*"))) == dumped


def test_failures_on_the_clients_input_count_as_interruptions_but_server_errors_do_not(
        client, site, pool):
    pool.errors["infer"] = RuntimeError("boom")
    for _ in range(serve.config.INTERRUPTION_LIMIT):
        exchange(client)
    assert serve.interruption_rate.retry_after("user:user-1") == 0
    pool.errors["infer"] = InputError("no usable mesh")
    for _ in range(serve.config.INTERRUPTION_LIMIT):
        exchange(client)
    assert serve.interruption_rate.retry_after("user:user-1") > 0
    pool.errors.clear()
    message, _ = exchange(client)
    assert message["stage"] == "error" and message["code"] == "too_many_interruptions"


def test_one_user_cannot_hold_more_than_the_admitted_cap(client, site, monkeypatch):
    monkeypatch.setattr(serve.config, "USER_MAX_ADMITTED", 1)
    serve.user_admitted["user:user-1"] = 1  # another of the user's requests is running
    message, _ = exchange(client)
    assert message["stage"] == "error" and message["code"] == "too_many_requests"
    assert serve.user_admitted == {"user:user-1": 1}
    serve.user_admitted.clear()


def test_a_cancel_message_releases(client, site, log, pool):
    pool.block("infer")
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        assert pool.waiting.wait(5)
        ws.send_json({"type": "cancel"})
        assert terminal(ws)["stage"] == "cancelled"
    assert_released(site, log, "cancelled")


def test_a_disconnect_during_the_upload_releases(client, site, log):
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        site.wait_for("reserve")
        ws.close()
        assert_released(site, log, "disconnected")


@pytest.mark.parametrize("stage", ["prepare", "infer", "export"])
def test_a_disconnect_while_waiting_for_a_stage_releases(client, site, log, pool, stage):
    pool.block(stage)  # Never opened: the request is queued or running there.
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        assert pool.waiting.wait(5)
        ws.close()
        assert_released(site, log, "cancelled")


def test_a_cancelled_job_keeps_its_charge_until_its_worker_stops(client, site, log, pool):
    pool.block("infer")
    pool.stop_gate = threading.Event()
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        assert pool.waiting.wait(5)
        ws.close()
        assert pool.cancelled.wait(5)
        time.sleep(0.2)
        assert site.actions() == ["reserve"] and serve.state.admitted == 1
        pool.stop_gate.set()
        assert_released(site, log, "cancelled")


class Socket:
    """A handler's socket, for the interruptions the test client cannot make."""

    def __init__(self, *, fail_on=None, failure=None, close_failure=None, events=None):
        self.incoming = [json.dumps(header()), UPLOAD]
        self.fail_on = fail_on
        self.failure = failure
        self.close_failure = close_failure
        self.events = [] if events is None else events
        self.client = None

    async def accept(self):
        pass

    async def receive_text(self):
        if self.incoming:
            return self.incoming.pop(0)
        await asyncio.Event().wait()  # The client waits for its result.

    async def receive_bytes(self):
        return self.incoming.pop(0)

    async def send_json(self, message):
        self._send(message["stage"])

    async def send_bytes(self, data):
        self._send("binary")

    def _send(self, what):
        if what == self.fail_on:
            raise self.failure
        self.events.append(what)

    async def close(self):
        self.events.append("close")
        if self.close_failure is not None:
            raise self.close_failure


def run_handler(socket_, pool, *, during=None):
    """Run one request through the handler, with billing on the same loop."""
    async def main():
        serve.state.pool = serve.state.cpu_pool = pool
        serve.state.billing_service = billing.Billing(billing.BillingConfig.from_env(),
                                                      retry_delays=(0.01,))
        try:
            task = asyncio.create_task(serve.ws_generate(socket_))
            if during is not None:
                await during(task)
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        finally:
            await serve._stop_billing()

    asyncio.run(main())
    assert serve.state.admitted == 0


GONE = [serve.WebSocketDisconnect(1006),
        RuntimeError('Cannot call "send" once a close message has been sent.')]


@pytest.mark.parametrize("frame", ["done", "binary"])
@pytest.mark.parametrize("failure", GONE)
def test_a_client_gone_before_the_result_frame_releases(pool, billed, site, log, frame, failure):
    socket_ = Socket(fail_on=frame, failure=failure)
    run_handler(socket_, pool)
    assert "binary" not in socket_.events
    assert_released(site, log, "disconnected")


def test_the_commit_follows_the_frame_and_precedes_the_close(pool, billed, site, log, monkeypatch):
    events = []
    commit = billing.Charge.commit

    def committing(charge):
        events.append("commit")
        commit(charge)

    monkeypatch.setattr(billing.Charge, "commit", committing)
    run_handler(Socket(events=events), pool)
    assert events[-4:] == ["done", "binary", "commit", "close"]
    assert site.actions() == ["reserve", "commit"]


@pytest.mark.parametrize("failure", [*GONE, OSError("reset")])
def test_a_failing_close_keeps_the_commit(pool, billed, site, log, failure):
    run_handler(Socket(close_failure=failure), pool)
    assert site.actions() == ["reserve", "commit"]
    line = log.summary()
    assert "status=done" in line.getMessage() and "settle=committed" in line.getMessage()


@pytest.mark.parametrize("stage", ["prepare", "infer"])
def test_a_cancelled_handler_releases(pool, billed, site, log, stage):
    pool.block(stage)

    async def cancel(task):
        while not pool.waiting.is_set():
            await asyncio.sleep(0.005)
        task.cancel()

    run_handler(Socket(), pool, during=cancel)
    assert_released(site, log, "cancelled")


def test_a_handler_cancelled_during_its_reserve_releases(pool, billed, site, log):
    site.script("reserve", Reply(delay=0.2))

    async def cancel(task):
        while not site.of("reserve"):
            await asyncio.sleep(0.005)
        task.cancel()

    run_handler(Socket(), pool, during=cancel)
    assert site.actions() == ["reserve", "release"]
    assert "status=cancelled" in log.summary().getMessage()
    assert pool.submissions == []


def test_a_server_error_after_the_reserve_releases_and_dumps_no_token(client, site, log, pool,
                                                                      output_root):
    pool.errors["infer"] = RuntimeError("boom")
    exchange(client)
    assert_released(site, log, "error")
    (dump,) = output_root.glob("dump/*/*")
    assert json.loads((dump / "params.json").read_text()) == HEADER
    # The output_root fixture checks every dumped file for the token and key.


# ── heartbeat, settling and shutdown ────────────────────────────────────────

def test_heartbeats_cover_the_running_request(client, site, pool):
    serve.state.billing_service.config = billing.BillingConfig(site.url, SERVICE_KEY, 5, 0.03)
    gate = pool.block("infer")
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        site.wait_for("heartbeat", 3)
        gate.set()
        assert terminal(ws)["stage"] == "done"
        ws.receive_bytes()
        site.wait_for("commit")
        time.sleep(0.1)
        count = len(site.of("heartbeat"))
        time.sleep(0.2)
    assert len(site.of("heartbeat")) == count


@pytest.mark.parametrize("action, error", [("commit", True), ("release", False)])
def test_a_settle_that_keeps_failing_is_logged(client, site, log, pool, action, error):
    site.script(action, *[Reply(500, {})] * 4)
    if action == "release":
        pool.errors["infer"] = InputError("bad")
    exchange(client)
    assert "settle=failed" in log.summary().getMessage()
    assert len(site.of(action)) == 4
    messages = [r for r in log.records if f"{action} of charge charge-1 failed" in r.getMessage()]
    assert [r.levelno for r in messages] == [logging.ERROR if error else logging.WARNING]


def test_a_late_commit_is_logged_as_an_error(client, site, log):
    site.script("commit", refusal(409, "charge_expired"))
    exchange(client)
    assert "settle=failed" in log.summary().getMessage()
    assert any(r.levelno == logging.ERROR and "charge_expired" in r.getMessage()
               for r in log.records)


def test_shutdown_waits_for_pending_settles(pool, billed, site, log):
    with TestClient(serve.app, headers=RELAY) as client:
        site.script("commit", Reply(delay=0.5))
        exchange(client)
        assert not log.summaries()
    assert "settle=committed" in log.summary(timeout=0).getMessage()


# ── the real transport ──────────────────────────────────────────────────────

def as_relayed(app):
    """The app as MotionCrossOL's relay reaches it: every request carries the
    service key (src/server/relay_gate.py), which the clients themselves never
    hold. They reach the server through the site."""
    async def relayed(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"authorization"]
            scope = {**scope, "headers": headers + [(b"authorization", f"Bearer {SERVICE_KEY}".encode())]}
        await app(scope, receive, send)
    return relayed


@contextlib.asynccontextmanager
async def uvicorn_server(relay=True):
    """The app on a real Uvicorn server, configured as ``serve.main`` does
    (the default WebSocket implementation of the installed version), behind
    a stand-in for the site's relay unless ``relay`` is false."""
    import uvicorn

    app = as_relayed(serve.app) if relay else serve.app
    server = uvicorn.Server(uvicorn.Config(app, ws_per_message_deflate=False,
                                           log_config=None, access_log=False))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            await until(lambda: server.started)
            yield server, port
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 15)


async def until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.005)


def test_billing_over_a_real_websocket(pool, billed, site, log):
    """Uvicorn reports disconnects, failed sends and its shutdown differently
    from the test client."""
    from websockets.asyncio.client import connect

    async def send(ws):
        await ws.send(json.dumps(header()))
        await ws.send(UPLOAD)

    async def run():
        async with uvicorn_server() as (server, port):
            url = f"ws://127.0.0.1:{port}/ws/generate"
            # Delivered to a client that closes at once: committed.
            async with connect(url) as ws:
                await send(ws)
                while json.loads(await asyncio.wait_for(ws.recv(), 5))["stage"] != "done":
                    pass
                assert await asyncio.wait_for(ws.recv(), 5) == payload(0)
            await until(lambda: len(site.of("commit")) == 1)
            # Left while waiting for a worker: released at once.
            pool.block("prepare")
            async with connect(url) as ws:
                await send(ws)
                await until(pool.waiting.is_set)
            await until(lambda: len(site.of("release")) == 1)
            # Server shutdown releases what is still running.
            pool.gates.clear()
            pool.waiting.clear()
            pool.block("infer")
            async with connect(url) as ws:
                await send(ws)
                await until(pool.waiting.is_set)
                server.should_exit = True
                await until(lambda: len(site.of("release")) == 2)

    asyncio.run(run())
    assert len(site.of("commit")) == 1 and len(site.of("release")) == 2
    assert len(site.of("reserve")) == 3
    assert [line.getMessage().count("settle=released") for line in log.summaries()].count(1) == 2


def _client_frame(opcode: int, data: bytes) -> bytes:
    """A masked WebSocket frame, as a client sends it (short payloads only)."""
    key = os.urandom(4)
    masked = bytes(byte ^ key[i % 4] for i, byte in enumerate(data))
    length = (bytes([0x80 | len(data)]) if len(data) < 126
              else bytes([0x80 | 126]) + struct.pack("!H", len(data)))
    return bytes([0x80 | opcode]) + length + key + masked


async def _abort_during_the_result(port: int, behaviour: str, size: int) -> int:
    """Request a rig, read part of the result frame, then break the connection
    as *behaviour* says. Returns the bytes read."""
    loop = asyncio.get_running_loop()
    sock = socket.socket()
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        sock.setblocking(False)
        await loop.sock_connect(sock, ("127.0.0.1", port))
        key = base64.b64encode(os.urandom(16)).decode()
        await loop.sock_sendall(sock, (
            "GET /ws/generate HTTP/1.1\r\nHost: test\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        response = b""
        while not response.endswith(b"\r\n\r\n"):
            byte = await asyncio.wait_for(loop.sock_recv(sock, 1), 10)
            assert byte, "no handshake response"
            response += byte
        await loop.sock_sendall(sock, _client_frame(1, json.dumps(header()).encode()))
        await loop.sock_sendall(sock, _client_frame(2, UPLOAD))
        received = 0
        while received < size // 2:
            chunk = await asyncio.wait_for(loop.sock_recv(sock, 65536), 10)
            assert chunk, "the server closed the connection early"
            received += len(chunk)
        if behaviour in ("close frame", "stall"):
            if behaviour == "close frame":
                await loop.sock_sendall(sock, _client_frame(8, struct.pack("!H", 1000)))
            await asyncio.sleep(2.5)  # Read nothing more past the ping timeout.
        if behaviour != "close":
            # Reset instead of closing: unread data makes the peer's send fail.
            linger = struct.pack("hh" if os.name == "nt" else "ii", 1, 0)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
        return received
    finally:
        sock.close()


@pytest.mark.parametrize("behaviour", ["reset", "close", "close frame", "stall"])
def test_an_aborted_transfer_is_still_charged(pool, billed, site, log, monkeypatch, behaviour):
    """The commit rests on this: no client can read part of a result and make
    the send fail. If an upgrade breaks it, commit before the frame is sent."""
    import uvicorn

    size = 32 * 2**20
    pool.make_payload = lambda index: bytes(size)
    configure = uvicorn.Config.__init__

    def quick_pings(self, *args, **kwargs):
        configure(self, *args, **kwargs, ws_ping_interval=0.5, ws_ping_timeout=0.5)

    monkeypatch.setattr(uvicorn.Config, "__init__", quick_pings)

    async def run():
        async with uvicorn_server() as (_, port):
            received = await _abort_during_the_result(port, behaviour, size)
            assert received < size
            await until(lambda: log.summaries())

    asyncio.run(run())
    assert site.actions() == ["reserve", "commit"]
    assert "settle=committed" in log.summary().getMessage()


# ── clients ─────────────────────────────────────────────────────────────────

def client_args(tmp_path, port, **values):
    source = tmp_path / "mesh.gltf"
    source.write_text("{}")
    return argparse.Namespace(**{
        "server": f"127.0.0.1:{port}", "timeout": 5, "input": str(source), "num_samples": 3,
        "seed": 1, "output_format": "rig", "auto_ground": True,
        "output": str(tmp_path / "out.glb"), "access_token": TOKEN, **values})


@pytest.mark.parametrize("count", [1, 3])
def test_the_client_saves_every_sample_of_a_billed_request(pool, billed, site, monkeypatch,
                                                           tmp_path, capsys, count):
    monkeypatch.setattr(skintokens_client, "_rebuilder",
                        lambda *args: lambda sample: b"rigged:" + sample)

    async def run():
        async with uvicorn_server() as (_, port):
            await skintokens_client._run(client_args(tmp_path, port, num_samples=count))
            await until(lambda: site.of("commit"))

    asyncio.run(run())
    names = ["out.glb"] if count == 1 else [f"out_{index}.glb" for index in range(count)]
    assert sorted(path.name for path in tmp_path.glob("out*")) == names
    for index, name in enumerate(names):
        assert (tmp_path / name).read_bytes() == b"rigged:" + payload(index)
    printed = capsys.readouterr().out
    assert "[client] charge charge-1" in printed and TOKEN not in printed
    assert site.of("reserve")[0][2]["batch"] == count


@pytest.mark.parametrize("token, code", [(None, "auth_required"), (TOKEN, "insufficient_credits")])
def test_the_client_reports_an_error_code(pool, billed, site, monkeypatch, tmp_path, token, code):
    monkeypatch.setattr(skintokens_client, "_rebuilder", lambda *args: None)
    site.script("reserve", refusal(402, "insufficient_credits"))

    async def run():
        async with uvicorn_server() as (_, port):
            await skintokens_client._run(client_args(tmp_path, port, access_token=token))

    with pytest.raises(RuntimeError, match=rf"\[{code}\] "):
        asyncio.run(run())


def test_the_load_test_splits_the_result_frame(pool, monkeypatch, tmp_path):
    pool.samples = 3
    monkeypatch.setattr(billing.BillingConfig, "from_env", lambda env=None: None)

    async def run():
        async with uvicorn_server() as (_, port):
            return await load_test.one_request(
                f"127.0.0.1:{port}", "mesh.glb", UPLOAD, 1, "rig", time.perf_counter(),
                get_rebuild=lambda name: lambda sample: sample, save_dir=str(tmp_path / "saved"))

    row = asyncio.run(run())
    assert row["ok"] and row["num_samples"] == 3, row
    assert row["output_size"] == sum(len(payload(index)) for index in range(3))
    assert [path.read_bytes() for path in sorted((tmp_path / "saved").iterdir())] == [
        payload(index) for index in range(3)]


# ── deployment ──────────────────────────────────────────────────────────────

def test_compose_commits_no_billing_setting():
    """The service key is a secret and the site a deployment's own: Compose takes
    the billing settings from the host or .env, with no value in the repository."""
    root = Path(__file__).resolve().parents[1]
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    for name in ("SITE_URL", "SERVICE_KEY", "SITE_TIMEOUT_SEC", "CHARGE_HEARTBEAT_SEC"):
        values = re.findall(rf"^\s*SKINTOKENS_{name}:\s*(.*?)\s*$", compose, re.MULTILINE)
        assert values == [f"${{SKINTOKENS_{name}:-}}"]
    assert not re.search(r"mcxsk_[A-Za-z0-9_-]{20,}", compose)
    assert ".env" in (root / ".gitignore").read_text(encoding="utf-8").split()
