"""Only MotionCrossOL's relay may use the server (MotionCrossOL
docs/refactor-relay-billing.md 3).

Clients reach the backends through the site, which checks who is asking,
reserves a job's cost in its own ledger, and signs every request it passes on
with the secret it shares with this server (``SKINTOKENS_RELAY_SECRET``)::

    X-MCX-Time:      unix seconds
    X-MCX-User:      the site's user id
    X-MCX-Client-IP: the client's address as the site resolved it
    X-MCX-Priority:  the job's queue rank, higher first     (jobs)
    X-MCX-Charge:    the site's charge id, for the logs      (jobs)
    X-MCX-Credits:   the credits reserved, for the logs      (jobs)
    X-MCX-Signature: hex HMAC-SHA256(secret, canonical string)

``SKINTOKENS_RELAY_SECRET`` may list several keys, separated by commas: a request
signed with any of them is accepted. One backend can so serve several regions
of the site, each of which signs with its own backend key.

The canonical string joins with newlines ``mcx-relay-v1``, the method (``GET``,
or ``WS`` for a WebSocket handshake), the path with its query, then the
time and the other headers above in that order (an absent one is empty). The
check is local: nothing goes back to the site. A request whose signature is
wrong, or whose time is more than ``SKINTOKENS_RELAY_MAX_SKEW_SEC`` (300) away
from this server's clock, is refused: an HTTP request with 401, a WebSocket
handshake with 403. So is a job handshake whose charge id was already seen
within that window, so that a captured handshake cannot run a second job.
``/health`` from the server's own host stays open, for the container's health
check.

The headers are read only from a verified request, into ``scope["mcx_relay"]``
(see :func:`relay_identity`); the endpoints never read them themselves.

``SKINTOKENS_ACCESS=open`` (development and self-hosting) runs without a secret:
clients connect directly, as MotionCross's local mode does, and nothing is
billed. Without a secret and without it, the server does not start.
``SKINTOKENS_ALLOWED_IPS`` (CIDR ranges) can restrict which addresses may connect
at all, in either mode: the site's outgoing addresses. Behind a reverse proxy on
the same host, the address is the one uvicorn takes from ``X-Forwarded-For``
(``FORWARDED_ALLOW_IPS``).
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

Networks = tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]

SIGNATURE_VERSION = "mcx-relay-v1"
# The headers the signature covers after the time, in its order, with the key
# relay_identity() gives each.
_FIELDS = ((b"x-mcx-user", "user"), (b"x-mcx-client-ip", "client_ip"), (b"x-mcx-priority", "priority"),
           (b"x-mcx-charge", "charge"), (b"x-mcx-credits", "credits"))
# What the relay may claim: opaque ids, small integers and an address.
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SIGNATURE = re.compile(r"^[0-9a-f]{64}$")
_MAX_PRIORITY = 1000
# Refusals are logged at most once per address per window.
_LOG_WINDOW_SEC = 3600.0
_LOG_MAX_KEYS = 1000
# Charge ids remembered for the replay check; past this many, the oldest go.
_MAX_SEEN_CHARGES = 100_000


@dataclass(frozen=True)
class RelayConfig:
    """``secrets`` is None in open mode: else the keys a relayed request may be
    signed with, one per site region this backend serves."""

    secrets: Optional[tuple[str, ...]] = field(default=None, repr=False)
    max_skew_sec: int = 300

    @classmethod
    def from_env(cls, prefix: str, env: Optional[Mapping[str, str]] = None) -> "RelayConfig":
        """The configuration of ``<prefix>_ACCESS`` (``relay``, the default, or
        ``open``), ``<prefix>_RELAY_SECRET`` (one key, or several separated by
        commas) and ``<prefix>_RELAY_MAX_SKEW_SEC``.
        Anything invalid raises ``ValueError``, so that a deployment that lost
        its secret never serves paid requests for free."""
        env = os.environ if env is None else env
        access = env.get(f"{prefix}_ACCESS", "").strip().lower() or "relay"
        if access not in ("relay", "open"):
            raise ValueError(f"{prefix}_ACCESS must be relay or open")
        raw = env.get(f"{prefix}_RELAY_MAX_SKEW_SEC", "").strip()
        try:
            skew = int(raw) if raw else 300
        except ValueError:
            raise ValueError(f"{prefix}_RELAY_MAX_SKEW_SEC must be an integer, got {raw!r}") from None
        if not 30 <= skew <= 3600:
            raise ValueError(f"{prefix}_RELAY_MAX_SKEW_SEC must be in [30, 3600]")
        obsolete = [name for name in (f"{prefix}_BILLING", f"{prefix}_SITE_URL", f"{prefix}_SERVICE_KEY",
                                      f"{prefix}_SITE_TIMEOUT_SEC", f"{prefix}_CHARGE_HEARTBEAT_SEC")
                    if env.get(name, "").strip()]
        if obsolete:
            logger.warning("%s no longer read: the site's relay bills jobs itself", ", ".join(obsolete))
        secret = env.get(f"{prefix}_RELAY_SECRET", "").strip()
        if access == "open":
            if secret:
                raise ValueError(f"{prefix}_ACCESS=open conflicts with {prefix}_RELAY_SECRET: unset one of them")
            return cls(None, skew)
        secrets = tuple(dict.fromkeys(part.strip() for part in secret.split(",") if part.strip()))
        if not secrets:
            hint = (f" (the old {prefix}_SERVICE_KEY can serve as it)" if f"{prefix}_SERVICE_KEY" in obsolete else "")
            raise ValueError(f"{prefix}_RELAY_SECRET is required{hint}: the secret MotionCrossOL signs relayed "
                             f"requests with; or {prefix}_ACCESS=open to serve every request directly, free and "
                             "without sign-in (development and self-hosting only)")
        for key in secrets:
            if len(key) < 16 or not (key.isascii() and key.isprintable() and " " not in key):
                raise ValueError(f"{prefix}_RELAY_SECRET must be one or more comma-separated keys, each at least 16 "
                                 "printable ASCII characters without spaces or commas")
        return cls(secrets, skew)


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


def _small_int(value: Optional[str], maximum: int) -> Optional[int]:
    if value is None or not value.isdigit() or len(value) > 9:
        return None
    number = int(value)
    return number if number <= maximum else None


def canonical_request(method: str, path: str, time_value: str, fields: list[str]) -> str:
    """The string the relay signs (MotionCrossOL server/lib/relay/signing.ts)."""
    return "\n".join([SIGNATURE_VERSION, method, path, time_value, *fields])


def sign(secret: str, method: str, path: str, time_value: str, fields: list[str]) -> str:
    return hmac.new(secret.encode("utf-8"), canonical_request(method, path, time_value, fields).encode("utf-8"),
                    hashlib.sha256).hexdigest()


def _request_path(scope: dict) -> str:
    """The path with its query, as the relay addressed it: under the app's
    root path when it is mounted below one."""
    path = scope.get("path") or "/"
    root = scope.get("root_path") or ""
    if root and path.startswith(root):
        path = path[len(root):] or "/"
    query = scope.get("query_string") or b""
    return f"{path}?{query.decode('latin-1')}" if query else path


class RelayGate:
    """ASGI middleware: refuses what did not come through the relay.

    ``secrets`` returns the shared secrets (a request signed with any of them
    gets through), or ``None`` to let clients connect directly (open mode); it
    is asked per request, so that the configuration read at startup counts.
    ``max_skew_sec`` likewise.
    """

    def __init__(self, app, *, secrets: Callable[[], Optional[Sequence[str]]], allowed_ips: Optional[Networks] = None,
                 max_skew_sec: Callable[[], int] = lambda: 300, open_paths: tuple[str, ...] = ("/health",),
                 clock: Callable[[], float] = time.time) -> None:
        self.app = app
        self.secrets = secrets
        self.allowed_ips = allowed_ips
        self.max_skew_sec = max_skew_sec
        self.open_paths = open_paths
        self.clock = clock
        self._logged: dict[str, float] = {}
        # Charge ids of job handshakes, by when they may be forgotten (time.monotonic()).
        self._seen_charges: OrderedDict[str, float] = OrderedDict()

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
        secrets = self.secrets()
        if secrets is None:
            await self.app(scope, receive, send)
            return
        identity, problem = self._verify(scope, secrets)
        if identity is None:
            self._log(f"sig:{address}:{problem}", f"refused a request from {address}: {problem}"
                      f" ({scope.get('type')} {scope.get('path')})")
            await self._refuse(scope, receive, send, 401, "relay_required")
            return
        scope["mcx_relay"] = identity
        await self.app(scope, receive, send)

    def _verify(self, scope: dict, secrets: Sequence[str]) -> tuple[Optional[dict[str, Any]], str]:
        """``(identity, "")`` for a request the relay signed, else ``(None, why)``."""
        time_value = _header(scope, b"x-mcx-time") or ""
        given = _header(scope, b"x-mcx-signature") or ""
        if not time_value or not given:
            return None, "not signed by the relay"
        if not time_value.isdigit() or len(time_value) > 12 or not _SIGNATURE.match(given):
            return None, "malformed signature"
        values = [_header(scope, name) or "" for name, _ in _FIELDS]
        method = "WS" if scope["type"] == "websocket" else scope.get("method", "GET")
        path = _request_path(scope)
        given_bytes = given.encode("ascii")
        # Every key is tried, so that the time taken does not tell which matched.
        matched = [hmac.compare_digest(given_bytes, sign(secret, method, path, time_value, values).encode("ascii"))
                   for secret in secrets]
        if not any(matched):
            return None, "bad signature"
        skew = self.max_skew_sec()
        if abs(self.clock() - int(time_value)) > skew:
            return None, "signature outside the time window (check both clocks)"
        raw = dict(zip((key for _, key in _FIELDS), values))
        identity: dict[str, Any] = {}
        if _ID.match(raw["user"]):
            identity["user"] = raw["user"]
        client_ip = _address(raw["client_ip"])
        if client_ip is not None:
            identity["client_ip"] = str(client_ip)
        priority = _small_int(raw["priority"] or None, _MAX_PRIORITY)
        if priority is not None:
            identity["priority"] = priority
        if _ID.match(raw["charge"]):
            identity["charge"] = raw["charge"]
            if scope["type"] == "websocket" and not self._first_use(raw["charge"], skew):
                return None, f"charge {raw['charge']} replayed"
        credits = _small_int(raw["credits"] or None, 10**9)
        if credits is not None:
            identity["credits"] = credits
        return identity, ""

    def _first_use(self, charge: str, skew: int) -> bool:
        """Whether a job handshake's charge id is new: one charge, one job."""
        now = time.monotonic()
        seen = self._seen_charges
        while seen and next(iter(seen.values())) <= now:
            seen.popitem(last=False)
        if charge in seen:
            return False
        if len(seen) >= _MAX_SEEN_CHARGES:
            seen.popitem(last=False)
        # Remembered as long as its signature could still be accepted.
        seen[charge] = now + 2 * skew
        return True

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


def relay_identity(connection: Any) -> dict[str, Any]:
    """What the relay said about a request (or WebSocket) that came through it:
    ``user``, ``client_ip``, ``priority`` (int), ``charge`` and ``credits``
    (int) when given; empty for a direct connection (open mode)."""
    scope = getattr(connection, "scope", None)
    return (scope.get("mcx_relay") if isinstance(scope, dict) else None) or {}
