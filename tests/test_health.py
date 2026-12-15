"""Health reports whether another generation request can be admitted."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import serve


def get(path):
    async def request():
        # Skip the model-loading lifespan; fixtures supply the pool state.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=serve.app), base_url="http://testserver"
        ) as client:
            return await client.get(path, headers={"Origin": "http://localhost:3000"})

    return asyncio.run(request())


@pytest.mark.parametrize("active_jobs", [0, 1])
def test_health_tracks_admission_capacity(monkeypatch, active_jobs):
    pool = SimpleNamespace(status=lambda: {"workers": 1, "queued": 0})
    serve.state.pool = serve.state.cpu_pool = pool
    serve.state.active_jobs = active_jobs
    monkeypatch.setattr(serve, "_admission_limit", lambda: 8)

    # Uploads also occupy admission slots, even before generation starts.
    for admitted, expected in [(7, "ok"), (8, "busy"), (9, "busy"), (7, "ok")]:
        serve.state.admitted = admitted
        response = get("/health")
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "*"
        body = response.json()
        assert body["status"] == expected
        assert body["admitted"] == admitted
        assert body["max_admitted"] == 8
        assert body["working"] is (active_jobs > 0)
        assert "busy" not in body


def test_health_loading_takes_precedence_over_full_queue():
    serve.state.admitted = 1000
    response = get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}
    assert response.headers["access-control-allow-origin"] == "*"


def test_limits_reports_effective_configuration_without_workers(monkeypatch):
    monkeypatch.setattr(serve.state, "ready", False)
    monkeypatch.setattr(serve, "MAX_UPLOAD_MB", 32)
    geometry = {
        "INPUT_MAX_NODES": 100,
        "INPUT_MAX_VERTICES": 200,
        "INPUT_MAX_FACES": 300,
        "INPUT_MAX_MESH_INSTANCES": 40,
        "INPUT_MAX_PRIMITIVES": 50,
    }
    for name, value in geometry.items():
        monkeypatch.setenv(f"SKINTOKENS_{name}", str(value))

    response = get("/limits")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["cache-control"] == "max-age=300"
    assert response.json() == {
        "MAX_UPLOAD_MB": 32,
        "GZIP_UPLOAD_MIN_BYTES": 65536,
        **geometry,
        "MAX_NUM_SAMPLES": serve.config.MAX_NUM_SAMPLES,
        "HEADER_TIMEOUT_SEC": serve.config.HEADER_TIMEOUT_SEC,
        "UPLOAD_TIMEOUT_SEC": serve.config.UPLOAD_TIMEOUT_SEC,
        "MAX_QUEUE": serve.config.MAX_QUEUE,
    }


def test_text_message_limit_counts_utf8_bytes(monkeypatch):
    monkeypatch.setattr(serve.config, "MAX_TEXT_MESSAGE_BYTES", 12)
    assert serve._parse_text_message('{"x":"é"}') == {"x": "é"}
    with pytest.raises(ValueError, match="JSON message too large"):
        serve._parse_text_message('{"x":"ééé"}')


@pytest.mark.parametrize("value", ["0", "SKINTOKENS_INVALID"])
def test_limits_hides_invalid_configuration(monkeypatch, value):
    monkeypatch.setenv("SKINTOKENS_INPUT_MAX_NODES", value)

    response = get("/limits")

    assert response.status_code == 500
    assert response.json() == {"detail": "input limits are unavailable"}


@pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
def test_api_metadata_hides_internal_name(path):
    response = get(path)
    assert response.status_code == 200
    assert "skintokens" not in response.text.lower()


def test_websocket_hides_invalid_limit_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("SKINTOKENS_INPUT_MAX_NODES", "0")
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    pool = SimpleNamespace(would_queue=lambda: False)
    monkeypatch.setattr(serve.state, "pool", pool)
    monkeypatch.setattr(serve.state, "cpu_pool", pool)
    monkeypatch.setattr(serve, "_admission_limit", lambda: 1)

    async def generate(*args, **kwargs):
        serve.InputLimits.from_env()

    monkeypatch.setattr(serve, "_generate", generate)
    with TestClient(serve.app).websocket_connect("/ws/generate") as ws:
        ws.send_json({"filename": "mesh.glb"})
        ws.send_bytes(b"glTF")
        message = ws.receive_json()
        while message["stage"] in {"queued", "processing"}:
            message = ws.receive_json()

    assert message["stage"] == "error"
    assert message["message"].startswith("input limits are unavailable; request ")
    assert "skintokens" not in message["message"].lower()
    dump = next((tmp_path / "dump").glob("*/*/traceback.txt"))
    assert "SKINTOKENS_INPUT_MAX_NODES" in dump.read_text(encoding="utf-8")


def test_skeleton_only_worker_advertises_and_checks_format_before_upload(monkeypatch):
    pool = SimpleNamespace(status=lambda: {"workers": 1, "queued": 0},
                           info={"output_formats": ["skeleton"]})
    serve.state.pool = serve.state.cpu_pool = pool
    monkeypatch.setattr(serve.config, "BATCH_SLOTS", 3)
    body = get("/health").json()
    assert body["candidate_count"] == 3
    assert body["output_formats"] == ["skeleton"]
    with TestClient(serve.app).websocket_connect("/ws/generate") as ws:
        ws.send_json({"filename": "mesh.glb"})
        message = ws.receive_json()
        assert message["stage"] == "error"
        assert "skeleton_only=true" in message["message"]
