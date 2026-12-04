"""Only MotionCrossOL's relay may use the server (MotionCrossOL docs/plan.md 9.6).

Clients reach the backends through the site, which checks who is asking and
sends every request on with this backend's service key (``SKINTOKENS_SERVICE_KEY``) in
``Authorization: Bearer``: the same key the server calls the charges API with.
With a key configured (billing on), a request without it is refused before it
reaches any endpoint: an HTTP request with 401, a WebSocket handshake with 403.
``/health`` from the server's own host stays open, for the container's health
check.

The relay says who it relays for in ``X-MCX-User`` (the site's user id) and
``X-MCX-Client-IP`` (the client's address as the site resolved it). They are
read only from a request that carries the key, into ``scope["mcx_relay"]``;
the endpoints never read the headers themselves.

Without a key (billing off: development and self-hosting) clients connect
directly, as MotionCross's local mode does. ``SKINTOKENS_ALLOWED_IPS`` (CIDR ranges) can
restrict which addresses may connect at all, in either mode: the site's
outgoing addresses. Behind a reverse proxy on the same host, the address is the
one uvicorn takes from ``X-Forwarded-For`` (``FORWARDED_ALLOW_IPS``).
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import re
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

Networks = tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]

# What the relay may claim: an opaque user id and an address.
_USER = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Refusals are logged at most once per address per window.
_LOG_WINDOW_SEC = 3600.0
_LOG_MAX_KEYS = 1000


def parse_allowed_ips(value: Optional[str], name: str = "ALLOWED_IPS") -> Optional[Networks]:
    """Comma- or space-separated addresses and CIDR ranges; ``None`` when empty
    (every address may connect). Anything else raises ``ValueError``, so that a
    typo cannot quietly open the server."""
    entries = [entry for entry in re.split(r"[\s,]+", value or "") if entry]
    if not entries:
        return None
    networks = []
    for entry in entries:
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            raise ValueError(f"{name}: {entry!r} is not an IP address or CIDR range") from None
    return tuple(networks)


def _address(value: Optional[str]):
    if not value:
        return None
    try:
        address = ipaddress.ip_address(value.strip().split("%", 1)[0])
    except ValueError:
        return None
    # An IPv4 client of a dual-stack socket.
    mapped = getattr(address, "ipv4_mapped", None)
    return mapped or address


def _header(scope: dict, name: bytes) -> Optional[str]:
    for key, value in scope.get("headers") or ():
        if key.lower() == name:
            try:
                return value.decode("latin-1")
            except Exception:
                return None
    return None


class RelayGate:
    """ASGI middleware: refuses what did not come through the relay.

    ``key`` returns the service key, or ``None`` to let clients connect
    directly; it is asked per request, so that the key read at startup counts.
    """

    def __init__(self, app, *, key: Callable[[], Optional[str]], allowed_ips: Optional[Networks] = None,
                 open_paths: tuple[str, ...] = ("/health",)) -> None:
        self.app = app
        self.key = key
        self.allowed_ips = allowed_ips
        self.open_paths = open_paths
        self._logged: dict[str, float] = {}

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        address = _address(client[0] if client else None)
        scope.pop("mcx_relay", None)
        # The container's own health check.
        if address is not None and address.is_loopback and scope.get("path") in self.open_paths:
            await self.app(scope, receive, send)
            return
        if self.allowed_ips is not None and not (
                address is not None and any(address in network for network in self.allowed_ips)):
            self._log(f"addr:{address}", f"refused a request from {address}: not in the allowed addresses")
            await self._refuse(scope, receive, send, 403, "forbidden")
            return
        key = self.key()
        if key is None:
            await self.app(scope, receive, send)
            return
        given = _header(scope, b"authorization") or ""
        if not hmac.compare_digest(given.encode("latin-1", "replace"), f"Bearer {key}".encode("latin-1")):
            self._log(f"key:{address}", f"refused a request from {address} without the service key"
                      f" ({scope.get('type')} {scope.get('path')})")
            await self._refuse(scope, receive, send, 401, "relay_required")
            return
        relay: dict[str, str] = {}
        user = _header(scope, b"x-mcx-user")
        if user and _USER.match(user):
            relay["user"] = user
        client_ip = _address(_header(scope, b"x-mcx-client-ip"))
        if client_ip is not None:
            relay["client_ip"] = str(client_ip)
        scope["mcx_relay"] = relay
        await self.app(scope, receive, send)

    async def _refuse(self, scope, receive, send, status: int, code: str) -> None:
        if scope["type"] == "websocket":
            # Answered before the handshake completes: the client gets HTTP 403.
            message = await receive()
            if message.get("type") == "websocket.connect":
                await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"error": code}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode()),
                                (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": body})

    def _log(self, key: str, message: str) -> None:
        now = time.monotonic()
        last = self._logged.get(key)
        if last is not None and now - last < _LOG_WINDOW_SEC:
            return
        if last is None and len(self._logged) >= _LOG_MAX_KEYS:
            self._logged.clear()
        self._logged[key] = now
        logger.warning(message)


def relay_identity(connection: Any) -> dict[str, str]:
    """What the relay said about a request (or WebSocket) that came through it:
    ``user`` and ``client_ip`` when given; empty for a direct connection."""
    scope = getattr(connection, "scope", None)
    return (scope.get("mcx_relay") if isinstance(scope, dict) else None) or {}
