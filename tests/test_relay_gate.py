"""src.server.relay_gate: only MotionCrossOL's relay, with the service key, gets through."""
import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.server import relay_gate

KEY = "mcxsk_test-key"


def make_app(key=KEY, allowed=None):
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/who")
    async def who(request: Request):
        return relay_gate.relay_identity(request)

    @app.websocket("/ws/job")
    async def job(ws: WebSocket):
        await ws.accept()
        await ws.send_json(relay_gate.relay_identity(ws))
        await ws.close()

    app.add_middleware(relay_gate.RelayGate, key=lambda: key,
                       allowed_ips=relay_gate.parse_allowed_ips(allowed))
    return app


def client(app, host="203.0.113.5", **kwargs):
    return TestClient(app, client=(host, 50000), **kwargs)


RELAY = {"Authorization": f"Bearer {KEY}"}


def test_requests_without_the_service_key_are_refused():
    app = make_app()
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}):
        response = client(app).get("/who", headers=headers)
        assert response.status_code == 401
        assert response.json() == {"error": "relay_required"}
        assert client(app).get("/health", headers=headers).status_code == 401
        with pytest.raises(WebSocketDisconnect) as refused:
            with client(app).websocket_connect("/ws/job", headers=headers):
                pass
        assert refused.value.code == 1008


def test_the_relay_gets_through_and_says_who_it_relays_for():
    app = make_app()
    headers = {**RELAY, "X-MCX-User": "01a23f34-6e44-7ac3", "X-MCX-Client-IP": "198.51.100.7"}
    assert client(app).get("/who", headers=headers).json() == {"user": "01a23f34-6e44-7ac3", "client_ip": "198.51.100.7"}
    with client(app).websocket_connect("/ws/job", headers=headers) as ws:
        assert ws.receive_json() == {"user": "01a23f34-6e44-7ac3", "client_ip": "198.51.100.7"}
    # What is not a user id or an address is dropped.
    odd = {**RELAY, "X-MCX-User": "a b; drop", "X-MCX-Client-IP": "not-an-ip"}
    assert client(app).get("/who", headers=odd).json() == {}


def test_identity_headers_count_only_with_the_key():
    app = make_app(key=None)
    headers = {"X-MCX-User": "someone", "X-MCX-Client-IP": "198.51.100.7"}
    assert client(app).get("/who", headers=headers).json() == {}


def test_without_a_key_clients_connect_directly():
    app = make_app(key=None)
    assert client(app).get("/who").status_code == 200
    with client(app).websocket_connect("/ws/job") as ws:
        assert ws.receive_json() == {}


def test_the_health_check_from_the_host_itself_stays_open():
    app = make_app(allowed="192.0.2.0/24")
    for host in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        assert client(app, host=host).get("/health").status_code == 200
        # Only the health check.
        assert client(app, host=host).get("/who").status_code in (401, 403)


@pytest.mark.parametrize("allowed", ["192.0.2.10", "192.0.2.0/24, 2001:db8::/32"])
def test_only_allowed_addresses_may_connect(allowed):
    app = make_app(allowed=allowed)
    assert client(app, host="192.0.2.10").get("/who", headers=RELAY).status_code == 200
    # Even with the key.
    assert client(app, host="203.0.113.5").get("/who", headers=RELAY).status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client(app, host="203.0.113.5").websocket_connect("/ws/job", headers=RELAY):
            pass


def test_allowed_addresses_apply_without_a_key_too():
    app = make_app(key=None, allowed="192.0.2.10")
    assert client(app, host="192.0.2.10").get("/who").status_code == 200
    assert client(app, host="203.0.113.5").get("/who").status_code == 403


@pytest.mark.parametrize("value", ["192.0.2.300", "10.0.0.0/33", "example.com"])
def test_a_bad_allowed_address_fails_startup(value):
    with pytest.raises(ValueError, match="SKINTOKENS_ALLOWED_IPS"):
        relay_gate.parse_allowed_ips(value, "SKINTOKENS_ALLOWED_IPS")


def test_an_empty_allow_list_allows_everyone():
    assert relay_gate.parse_allowed_ips("") is None
    assert relay_gate.parse_allowed_ips(None) is None
