"""The gateway behind MotionCrossOL's relay (MotionCrossOL
docs/refactor-relay-billing.md): only signed requests get in, a request queues
at the priority the relay gives it, and the per-user limits count against the
user it names; and result framing. The site reserves
and settles the charges; the server never calls it."""
import argparse
import asyncio
import contextlib
import gzip
import json
import logging
import re
import socket
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import Field
from starlette.websockets import WebSocketDisconnect

import load_test
import serve
import skintokens_client
from relay_fixtures import SECRET, TOKEN, Lines, StubPool, payload, signed
from src.errors import InputError
from src.server.config import GenParams

HEADER = {"filename": "a.glb"}
UPLOAD = b"upload"
USER = "01a23f34-6e44-7ac3"


@pytest.fixture(autouse=True)
def log():
    handler = Lines()
    serve.logger.setLevel(logging.DEBUG)  # conftest restores it.
    serve.logger.addHandler(handler)
    yield handler
    serve.logger.removeHandler(handler)
    assert TOKEN not in handler.text() and SECRET not in handler.text()


@pytest.fixture(autouse=True)
def output_root(monkeypatch, tmp_path):
    root = tmp_path / "outputs"
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(root))
    yield root
    for path in root.rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes(), path


class FourSamples(GenParams):
    """Exercise legacy multi-payload framing with an older server contract."""
    num_samples: int = Field(default=1, ge=1, le=4)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setattr(serve, "GenParams", FourSamples)


@pytest.fixture
def pool(monkeypatch):
    """One stub as both worker pools, started by the server's own lifespan."""
    pool = StubPool()
    monkeypatch.setattr(serve, "WorkerPool", lambda *args, **kwargs: pool)
    monkeypatch.setattr(serve, "visible_gpu_count", lambda: 1)
    return pool


@pytest.fixture
def relayed(monkeypatch):
    """Relay access, with the tests' secret."""
    monkeypatch.delenv("SKINTOKENS_ACCESS", raising=False)
    monkeypatch.setenv("SKINTOKENS_RELAY_SECRET", SECRET)


@pytest.fixture
def client(pool, relayed):
    with TestClient(serve.app) as client:
        yield client
    assert serve.state.admitted == 0


@pytest.fixture
def open_client(pool):
    with TestClient(serve.app) as client:
        yield client
    assert serve.state.admitted == 0


def header(*, auth=None, **extra):
    frame = {**HEADER, **extra}
    if auth is not None:
        frame["auth"] = auth
    return frame


def terminal(ws):
    """The next ``done``, ``error`` or ``cancelled`` message."""
    while True:
        message = ws.receive_json()
        if message["stage"] in ("done", "error", "cancelled"):
            return message


def connect(client, **identity):
    """A job socket as the relay opens it (for ``USER`` unless told otherwise),
    or a direct one with ``relay=False``."""
    if identity.pop("relay", True) is False:
        return client.websocket_connect("/ws/generate")
    identity.setdefault("user", USER)
    return client.websocket_connect("/ws/generate", headers=signed("WS", "/ws/generate", **identity))


def exchange(client, *, upload=UPLOAD, identity=None, **extra):
    """One request to its end: ``(done or error message, result frame)``."""
    with connect(client, **(identity or {})) as ws:
        ws.send_json(header(**extra))
        if upload is not None:
            ws.send_bytes(upload)
        message = terminal(ws)
        frame = ws.receive_bytes() if message["stage"] == "done" else None
    return message, frame


def test_gzip_transport_only_reaches_prepare(client, pool, monkeypatch):
    from src.server import stages

    submit = pool.submit
    monkeypatch.setitem(stages.STAGES, "prepare", lambda source, *_: (source.data, None))

    async def inspect(params, upload, **kwargs):
        if params.get("stage") == "prepare":
            prepared = stages.run_job(params, upload, stages.Cancellation())
            assert stages.unpack(prepared["infer"]) == UPLOAD
        else:
            assert "upload_encoding" not in params
        return await submit(params, upload, **kwargs)

    monkeypatch.setattr(pool, "submit", inspect)
    done, _ = exchange(client, upload=gzip.compress(UPLOAD), upload_encoding="gzip")
    assert done["stage"] == "done"
    error, _ = exchange(client, upload=None, upload_encoding="zip")
    assert "upload_encoding" in error["message"]


def samples_of(done, frame):
    assert sum(done["payload_sizes"]) == done["payload_size"] == len(frame)
    assert len(done["payload_sizes"]) == done["num_samples"]
    return skintokens_client._split_result(frame, done["payload_sizes"])


# ── result framing ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("accept,size", [(False, 150000), (True, 131072), (True, 150000), (True, 262144)])
def test_rig_result_chunks(client, pool, accept, size):
    pool.make_payload = lambda index: bytes([index]) * size
    with connect(client) as ws:
        ws.send_json(header(num_samples=2, accept_result_chunks=accept))
        ws.send_bytes(UPLOAD)
        done = terminal(ws)
        if accept and 2 * size > 256 * 1024:
            assert done["payload_chunks"] == 2
            first = ws.receive_bytes()
            assert len(first) == 256 * 1024
            frame = first + ws.receive_bytes()
        else:
            assert "payload_chunks" not in done
            frame = ws.receive_bytes()
        assert ws.receive()["type"] == "websocket.close"
    assert samples_of(done, frame) == [pool.make_payload(i) for i in range(2)]

@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("relay", [False, True])
def test_a_request_gets_one_done_message_and_one_frame(request, pool, count, relay):
    client = request.getfixturevalue("client" if relay else "open_client")
    with connect(client, relay=relay) as ws:
        ws.send_json(header(num_samples=count, seed=7))
        ws.send_bytes(UPLOAD)
        done = terminal(ws)
        frame = ws.receive_bytes()
        assert ws.receive()["type"] == "websocket.close"  # Nothing follows the frame.
    assert samples_of(done, frame) == [payload(index) for index in range(count)]
    if count == 1:
        assert frame == payload(0)
    assert done["num_samples"] == count and done["seed"] == 7 and "sample_index" not in done
    assert "charge_id" not in done


@pytest.mark.parametrize("sizes, frame", [(None, b"ab"), ([], b""), ([1], b"ab"), ([3], b"ab"),
                                          ([-1, 3], b"ab"), (["2"], b"ab")])
def test_the_client_refuses_sizes_that_do_not_fit_the_frame(sizes, frame):
    with pytest.raises(RuntimeError):
        skintokens_client._split_result(frame, sizes)


# ── open access ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("auth", [None, "anything", {"access_token": 1}, {"access_token": TOKEN}])
def test_open_access_serves_clients_directly_and_drops_auth(open_client, log, pool, auth):
    assert "billing" not in open_client.get("/health").json()
    message, _ = exchange(open_client, identity={"relay": False}, auth=auth)
    assert message["stage"] == "done"
    assert " access=open" in log.summary().getMessage()
    assert {priority for _, priority in pool.submissions} == {0}


def test_without_a_secret_or_open_access_startup_fails_before_any_model_loads(pool, monkeypatch):
    monkeypatch.delenv("SKINTOKENS_ACCESS", raising=False)
    monkeypatch.setattr(serve, "WorkerPool", lambda *args, **kwargs: pytest.fail("a model loaded"))
    with pytest.raises(ValueError, match="SKINTOKENS_RELAY_SECRET is required"):
        with TestClient(serve.app):
            pass


@pytest.mark.parametrize("env, message", [
    ({"SKINTOKENS_ACCESS": "open", "SKINTOKENS_RELAY_SECRET": SECRET}, "conflicts"),
    ({"SKINTOKENS_ACCESS": "billing"}, "relay or open"),
    ({"SKINTOKENS_ACCESS": "relay", "SKINTOKENS_RELAY_SECRET": "short"}, "at least 16"),
])
def test_a_bad_access_setting_fails_startup(pool, monkeypatch, env, message):
    monkeypatch.delenv("SKINTOKENS_ACCESS", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        with TestClient(serve.app):
            pass


# ── relay access ────────────────────────────────────────────────────────────

def test_only_signed_requests_get_in(client, pool):
    for path in ("/health", "/limits"):
        assert client.get(path).status_code == 401, path
        assert client.get(path, headers=signed("GET", path, secret="another-secret-0000")).status_code == 401
    assert client.get("/limits", headers=signed("GET", "/limits")).status_code == 200
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/generate") as ws:
            ws.send_json(header())
            ws.receive_json()
    assert pool.submissions == []


def test_a_job_handshake_runs_once(client):
    headers = signed("WS", "/ws/generate", user=USER, charge=uuid.uuid4().hex)
    with client.websocket_connect("/ws/generate", headers=headers) as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        assert terminal(ws)["stage"] == "done"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/generate", headers=headers) as ws:
            ws.receive_json()


@pytest.mark.parametrize("priority", [0, 1, 7])
def test_the_relayed_priority_orders_every_stage(client, pool, priority):
    exchange(client, identity={"priority": priority})
    assert [stage for stage, _ in pool.submissions] == ["prepare", "infer", "export"]
    assert {rank for _, rank in pool.submissions} == {priority}


def test_the_summary_names_what_the_relay_said(client, log):
    charge = f"charge-{uuid.uuid4().hex}"
    exchange(client, identity={"priority": 1, "charge": charge, "credits": 5}, num_samples=2)
    line = log.summary().getMessage()
    assert f" op=rig charge={charge} credits=5 priority=1 user={USER}" in line
    assert "samples=2" in line and "settle=" not in line and "access=open" not in line


def test_a_full_server_is_refused_before_the_upload(client, monkeypatch):
    monkeypatch.setattr(serve, "_admission_limit", lambda: 0)
    with connect(client) as ws:
        ws.send_json(header())
        message = terminal(ws)
    assert "server busy" in message["message"] and message["busy"] is True
    assert serve.user_admitted == {}


@pytest.mark.parametrize("stage, error", [("prepare", InputError("no usable mesh")),
                                          ("infer", RuntimeError("boom"))])
def test_a_token_in_the_header_reaches_no_log_or_dump(client, pool, stage, error):
    pool.errors[stage] = error
    message, _ = exchange(client, auth={"access_token": TOKEN})
    assert message["stage"] == "error"


# ── per-user limits ─────────────────────────────────────────────────────────

def test_failures_on_the_clients_input_count_as_interruptions_but_server_errors_do_not(client, pool):
    pool.errors["infer"] = RuntimeError("boom")
    for _ in range(serve.config.INTERRUPTION_LIMIT):
        exchange(client)
    assert serve.interruption_rate.retry_after(f"user:{USER}") == 0
    pool.errors["infer"] = InputError("no usable mesh")
    for _ in range(serve.config.INTERRUPTION_LIMIT):
        exchange(client)
    assert serve.interruption_rate.retry_after(f"user:{USER}") > 0
    pool.errors.clear()
    message, _ = exchange(client)
    assert message["stage"] == "error" and message["code"] == "too_many_interruptions"
    # Another user is not affected.
    assert exchange(client, identity={"user": "someone-else"})[0]["stage"] == "done"


def test_interruptions_in_open_access_do_not_count(open_client, pool):
    pool.errors["infer"] = InputError("no usable mesh")
    for _ in range(serve.config.INTERRUPTION_LIMIT + 1):
        exchange(open_client, identity={"relay": False})
    pool.errors.clear()
    assert exchange(open_client, identity={"relay": False})[0]["stage"] == "done"


def test_one_user_cannot_hold_more_than_the_admitted_cap(client, monkeypatch):
    monkeypatch.setattr(serve.config, "USER_MAX_ADMITTED", 1)
    serve.user_admitted[f"user:{USER}"] = 1  # another of the user's requests is running
    message, _ = exchange(client)
    assert message["stage"] == "error" and message["code"] == "too_many_requests"
    assert serve.user_admitted == {f"user:{USER}": 1}
    serve.user_admitted.clear()


def test_a_cancel_message_ends_the_request(client, log, pool):
    pool.block("infer")
    with connect(client) as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        assert pool.waiting.wait(5)
        ws.send_json({"type": "cancel"})
        assert terminal(ws)["stage"] == "cancelled"
    assert "status=cancelled " in log.summary().getMessage()


def test_a_cancelled_job_keeps_its_slots_until_its_worker_stops(client, log, pool):
    pool.block("infer")
    pool.stop_gate = threading.Event()
    with connect(client) as ws:
        ws.send_json(header())
        ws.send_bytes(UPLOAD)
        assert pool.waiting.wait(5)
        ws.close()
        assert pool.cancelled.wait(5)
        time.sleep(0.2)
        assert serve.state.admitted == 1 and serve.user_admitted == {f"user:{USER}": 1}
        pool.stop_gate.set()
        assert "status=cancelled " in log.summary().getMessage()
    assert serve.user_admitted == {}


# ── clients ─────────────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def uvicorn_server():
    """The app on a real Uvicorn server, configured as ``serve.main`` does
    (the default WebSocket implementation of the installed version), in open
    access: the clients reach a relayed server only through the site."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(serve.app, ws_per_message_deflate=False,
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


def client_args(tmp_path, port, **values):
    source = tmp_path / "mesh.gltf"
    source.write_text("{}")
    return argparse.Namespace(**{
        "server": f"127.0.0.1:{port}", "timeout": 5, "input": str(source), "num_samples": 3,
        "seed": 1, "output_format": "rig", "auto_ground": True,
        "output": str(tmp_path / "out.glb"), "access_token": TOKEN, **values})


@pytest.mark.parametrize("count", [1, 3])
def test_the_client_saves_every_sample(pool, monkeypatch, tmp_path, capsys, count):
    monkeypatch.setattr(skintokens_client, "_rebuilder",
                        lambda *args: lambda sample: b"rigged:" + sample)

    async def run():
        async with uvicorn_server() as (_, port):
            await skintokens_client._run(client_args(tmp_path, port, num_samples=count))

    asyncio.run(run())
    names = ["out.glb"] if count == 1 else [f"out_{index}.glb" for index in range(count)]
    assert sorted(path.name for path in tmp_path.glob("out*")) == names
    for index, name in enumerate(names):
        assert (tmp_path / name).read_bytes() == b"rigged:" + payload(index)
    assert TOKEN not in capsys.readouterr().out


def test_the_client_reports_an_error_code(pool, monkeypatch, tmp_path):
    monkeypatch.setattr(skintokens_client, "_rebuilder", lambda *args: None)
    pool.errors["prepare"] = InputError("no usable mesh")

    async def run():
        async with uvicorn_server() as (_, port):
            await skintokens_client._run(client_args(tmp_path, port))

    with pytest.raises(RuntimeError, match=r"request failed|no usable mesh"):
        asyncio.run(run())


def test_the_load_test_splits_the_result_frame(pool, monkeypatch, tmp_path):
    pool.samples = 3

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

def test_compose_commits_no_relay_secret():
    """The relay secret is a deployment's own: Compose takes it from the host or
    .env, with no value in the repository."""
    root = Path(__file__).resolve().parents[1]
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert re.findall(r"^\s*SKINTOKENS_RELAY_SECRET:\s*(.*?)\s*$", compose, re.MULTILINE) == [
        "${SKINTOKENS_RELAY_SECRET:-}"]
    for name in ("SKINTOKENS_SITE_URL", "SKINTOKENS_SERVICE_KEY", "SKINTOKENS_SITE_TIMEOUT_SEC",
                 "SKINTOKENS_CHARGE_HEARTBEAT_SEC"):
        assert name not in compose
    assert not re.search(r"mcxsk_[A-Za-z0-9_-]{20,}", compose)
    assert ".env" in (root / ".gitignore").read_text(encoding="utf-8").split()


def test_client_saves_skeleton_without_rebuilding_glb(pool, tmp_path):
    async def run():
        async with uvicorn_server() as (_, port):
            args = client_args(tmp_path, port, num_samples=1, skeleton_only=True,
                               output=str(tmp_path / "out.json"))
            await skintokens_client._run(args)

    asyncio.run(run())
    assert (tmp_path / "out.json").read_bytes() == payload(0)


def test_load_test_can_request_skeleton_json(pool):
    async def run():
        async with uvicorn_server() as (_, port):
            return await load_test.one_request(
                f"127.0.0.1:{port}", "mesh.glb", UPLOAD, 1, "skeleton", time.perf_counter())

    result = asyncio.run(run())
    assert result["ok"] and result["output_size"] == len(payload(0))
