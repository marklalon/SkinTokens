"""src/server/relay_gate.py: only requests MotionCrossOL's relay signed get through."""
import time

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.server import relay_gate
from relay_fixtures import signed

SECRET = "relay-secret-for-tests-5f1c"


def make_app(secret=SECRET, allowed=None, skew=300):
    secrets = None if secret is None else (secret,) if isinstance(secret, str) else tuple(secret)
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

    app.add_middleware(relay_gate.RelayGate, secrets=lambda: secrets, max_skew_sec=lambda: skew,
                       allowed_ips=relay_gate.parse_allowed_ips(allowed))
    return app


def client(app, host="203.0.113.5", **kwargs):
    return TestClient(app, client=(host, 50000), **kwargs)


def refused_socket(app, path="/ws/job", headers=None, host="203.0.113.5"):
    with pytest.raises(WebSocketDisconnect) as refused:
        with client(app, host=host).websocket_connect(path, headers=headers or {}):
            pass
    return refused.value.code


def test_the_signature_matches_the_sites():
    # The same vector as MotionCrossOL's tests/unit/relay.test.ts.
    canonical = relay_gate.canonical_request("GET", "/health", "1", ["", "", "", "", ""])
    assert canonical == "mcx-relay-v1\nGET\n/health\n1\n\n\n\n\n"


def test_unsigned_or_badly_signed_requests_are_refused():
    app = make_app()
    good = signed("GET", "/who", user="u1")
    for headers in ({}, {"Authorization": f"Bearer {SECRET}"},
                    signed("GET", "/who", secret="another-secret-0000", user="u1"),
                    {**good, "X-MCX-User": "u2"},                       # altered identity
                    signed("GET", "/other", user="u1"),                  # signed for another path
                    signed("WS", "/who", user="u1"),                     # signed for a socket
                    {**good, "X-MCX-Signature": "zz"}):
        response = client(app).get("/who", headers=headers)
        assert response.status_code == 401, headers
        assert response.json() == {"error": "relay_required"}
    assert client(app).get("/health").status_code == 401
    assert refused_socket(app) == 1008
    assert refused_socket(app, headers=signed("GET", "/ws/job")) == 1008


def test_the_query_is_signed_too():
    app = make_app()
    assert client(app).get("/who?a=1", headers=signed("GET", "/who?a=1")).status_code == 200
    assert client(app).get("/who?a=2", headers=signed("GET", "/who?a=1")).status_code == 401


def test_a_signature_outside_the_time_window_is_refused():
    app = make_app(skew=60)
    assert client(app).get("/who", headers=signed("GET", "/who", now=time.time() - 50)).status_code == 200
    for offset in (-61, 61):
        assert client(app).get("/who", headers=signed("GET", "/who", now=time.time() + offset)).status_code == 401


def test_any_of_several_secrets_is_accepted():
    # One backend serving several regions, each signing with its own key.
    other = "region-two-secret-9a7e"
    app = make_app(secret=(SECRET, other))
    for key in (SECRET, other):
        assert client(app).get("/who", headers=signed("GET", "/who", secret=key, user="u1")).json() == {"user": "u1"}
        with client(app).websocket_connect("/ws/job", headers=signed("WS", "/ws/job", secret=key,
                                                                      charge=f"c-{key[:6]}")) as ws:
            assert ws.receive_json()["charge"] == f"c-{key[:6]}"
    assert client(app).get("/who", headers=signed("GET", "/who", secret="another-secret-0000")).status_code == 401


def test_the_relay_says_who_it_relays_for():
    app = make_app()
    identity = {"user": "01a23f34-6e44-7ac3", "client_ip": "198.51.100.7", "priority": 1,
                "charge": "0196-c4a1", "credits": 5}
    assert client(app).get("/who", headers=signed("GET", "/who", **identity)).json() == identity
    with client(app).websocket_connect("/ws/job", headers=signed("WS", "/ws/job", **identity)) as ws:
        assert ws.receive_json() == identity
    # Signed, but not a user id, an address or a number: dropped.
    odd = {"user": "a b; drop", "client_ip": "not-an-ip", "priority": "-1", "credits": "x"}
    assert client(app).get("/who", headers=signed("GET", "/who", **odd)).json() == {}


def test_a_job_handshake_is_not_accepted_twice():
    app = make_app()
    headers = signed("WS", "/ws/job", user="u1", charge="charge-1")
    with client(app).websocket_connect("/ws/job", headers=headers) as ws:
        assert ws.receive_json()["charge"] == "charge-1"
    assert refused_socket(app, headers=headers) == 1008
    # GETs carry no charge and may repeat.
    get = signed("GET", "/who", user="u1")
    assert [client(app).get("/who", headers=get).status_code for _ in range(2)] == [200, 200]


def test_identity_headers_count_only_when_signed():
    app = make_app(secret=None)
    headers = {"X-MCX-User": "someone", "X-MCX-Client-IP": "198.51.100.7"}
    assert client(app).get("/who", headers=headers).json() == {}


def test_in_open_mode_clients_connect_directly():
    app = make_app(secret=None)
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
    assert client(app, host="192.0.2.10").get("/who", headers=signed("GET", "/who")).status_code == 200
    # Even signed.
    assert client(app, host="203.0.113.5").get("/who", headers=signed("GET", "/who")).status_code == 403
    assert refused_socket(app, headers=signed("WS", "/ws/job")) == 1008


def test_allowed_addresses_apply_in_open_mode_too():
    app = make_app(secret=None, allowed="192.0.2.10")
    assert client(app, host="192.0.2.10").get("/who").status_code == 200
    assert client(app, host="203.0.113.5").get("/who").status_code == 403


@pytest.mark.parametrize("value", ["192.0.2.300", "10.0.0.0/33", "example.com"])
def test_a_bad_allowed_address_fails_startup(value):
    with pytest.raises(ValueError, match="SKINTOKENS_ALLOWED_IPS"):
        relay_gate.parse_allowed_ips(value, "SKINTOKENS_ALLOWED_IPS")


def test_an_empty_allow_list_allows_everyone():
    assert relay_gate.parse_allowed_ips("") is None
    assert relay_gate.parse_allowed_ips(None) is None


def test_the_configuration_comes_from_the_environment():
    config = relay_gate.RelayConfig.from_env("X", {"X_RELAY_SECRET": SECRET, "X_RELAY_MAX_SKEW_SEC": "60"})
    assert (config.secrets, config.max_skew_sec) == ((SECRET,), 60)
    assert SECRET not in repr(config)
    assert relay_gate.RelayConfig.from_env("X", {"X_ACCESS": "open"}).secrets is None
    with pytest.raises(ValueError, match="X_RELAY_SECRET is required"):
        relay_gate.RelayConfig.from_env("X", {})


def test_several_secrets_are_separated_by_commas():
    other = "region-two-secret-9a7e"
    config = relay_gate.RelayConfig.from_env("X", {"X_RELAY_SECRET": f" {SECRET} ,{other},,{SECRET} "})
    assert config.secrets == (SECRET, other)
    assert other not in repr(config)
    for value in (f"{SECRET},short", f"{SECRET},with space-0000000"):
        with pytest.raises(ValueError, match="X_RELAY_SECRET"):
            relay_gate.RelayConfig.from_env("X", {"X_RELAY_SECRET": value})
    with pytest.raises(ValueError, match="X_RELAY_SECRET is required"):
        relay_gate.RelayConfig.from_env("X", {"X_RELAY_SECRET": " , "})
    with pytest.raises(ValueError, match="conflicts"):
        relay_gate.RelayConfig.from_env("X", {"X_ACCESS": "open", "X_RELAY_SECRET": f"{SECRET},{other}"})
