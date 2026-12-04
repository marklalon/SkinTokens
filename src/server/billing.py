"""The gateway's side of MotionCrossOL's charges API (``/api/backend/v1/*``).

This is the only code that talks to the site, with the standard library only,
so the gateway stays free of model imports. A charged request reserves its
cost before it queues (:meth:`Billing.reserve`) and ends its :class:`Charge`
with exactly one commit or release; a heartbeat keeps the reservation open
until then. Settling runs in its own task, so a cancelled request still
settles, and a reserve whose answer was lost is looked up again and released.

The access token and the service key are sent to the site and nowhere else:
neither is ever part of a log message.

Adapted from the AnyCross server's billing module.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import logging
import os
import re
import socket
import ssl
import urllib.error
import urllib.request
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Mapping, Optional
from urllib.parse import urlsplit

logger = logging.getLogger("skintokens.serve")

# Refusals that concern the user's account; their code goes to the client.
ACCOUNT_CODES = frozenset({"auth_required", "insufficient_credits", "batch_limit",
                           "concurrency_limit", "account_suspended"})
# Refusals that mean this server or its key is set up wrongly.
CONFIGURATION_CODES = frozenset({"invalid_service_key", "operation_not_allowed", "invalid_input",
                                 "idempotency_conflict"})
# Answers about a charge that can no longer be changed as asked.
CHARGE_CODES = frozenset({"charge_committed", "charge_released", "charge_expired", "charge_not_found"})

# Waits before each retry of a settle, or of the search for a lost reservation.
RETRY_DELAYS_SEC = (1.0, 2.0, 4.0)
# How long shutdown waits for pending settles, and within that for the requests
# still finishing to settle their own charge.
DRAIN_TIMEOUT_SEC = 10.0
_DRAIN_GRACE_SEC = 1.0

_MAX_ANSWER_BYTES = 2**20
# Charge and user ids are put in request paths and log lines.
_ID = re.compile(r"[0-9A-Za-z_-]{1,128}")


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration and errors
# ═══════════════════════════════════════════════════════════════════════════════

def _env_seconds(env: Mapping[str, str], name: str, default: int, minimum: int, maximum: int) -> int:
    raw = env.get(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True)
class BillingConfig:
    site_url: str
    service_key: str = field(repr=False)
    timeout_sec: float = 5
    heartbeat_sec: float = 300

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> Optional["BillingConfig"]:
        """The configuration, or ``None`` when billing is off. An empty variable
        counts as unset; any invalid value raises ``ValueError``.

        Billing is required: without the site URL and service key the server
        does not start, so that a deployment that lost them never serves paid
        requests for free and without sign-in. ``SKINTOKENS_BILLING=off`` runs
        without billing on purpose (development, self-hosting, tests)."""
        env = os.environ if env is None else env
        mode = env.get("SKINTOKENS_BILLING", "").strip().lower() or "on"
        if mode not in ("on", "off"):
            raise ValueError("SKINTOKENS_BILLING must be on or off")
        timeout = _env_seconds(env, "SKINTOKENS_SITE_TIMEOUT_SEC", 5, 1, 60)
        heartbeat = _env_seconds(env, "SKINTOKENS_CHARGE_HEARTBEAT_SEC", 300, 30, 1500)
        url = env.get("SKINTOKENS_SITE_URL", "").strip()
        key = env.get("SKINTOKENS_SERVICE_KEY", "").strip()
        if mode == "off":
            if url or key:
                raise ValueError("SKINTOKENS_BILLING=off conflicts with SKINTOKENS_SITE_URL / SKINTOKENS_SERVICE_KEY: "
                                 "unset them, or remove SKINTOKENS_BILLING=off")
            return None
        if not url and not key:
            raise ValueError("billing is required: set SKINTOKENS_SITE_URL and SKINTOKENS_SERVICE_KEY, or "
                             "SKINTOKENS_BILLING=off to serve every request free and without sign-in "
                             "(development and self-hosting only)")
        if not url or not key:
            raise ValueError("SKINTOKENS_SITE_URL and SKINTOKENS_SERVICE_KEY must be set together")
        try:
            parts = urlsplit(url)
            parts.port  # Raises on a port that is not a number.
            valid = (parts.scheme in ("http", "https") and bool(parts.hostname)
                     and "@" not in parts.netloc and not parts.query and not parts.fragment
                     and url.isascii() and url.isprintable() and " " not in url)
        except ValueError:
            valid = False
        if not valid:
            # The value is not echoed: a URL can carry credentials.
            raise ValueError("SKINTOKENS_SITE_URL must be an http or https base URL "
                             "without credentials, query or fragment")
        # Checked here because an HTTP header error would quote the key.
        if not (key.isascii() and key.isprintable() and " " not in key):
            raise ValueError("SKINTOKENS_SERVICE_KEY must be printable ASCII without spaces")
        return cls(url.rstrip("/"), key, timeout, heartbeat)


class BillingError(Exception):
    """A call to the site that did not succeed; ``code`` is the site's own."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class AccountRefusal(BillingError):
    """The user's account does not allow the request."""


class ConfigurationError(BillingError):
    """The site refused this server: its key or what it sent is wrong."""


class ChargeEnded(BillingError):
    """The charge has already ended another way, or is not this service's."""


class BillingUnavailable(BillingError):
    """No usable answer: a timeout, no connection, a 5xx or something unexpected.

    *may_have_arrived* tells whether the site may have acted on the request.
    """

    def __init__(self, detail: str, *, may_have_arrived: bool) -> None:
        super().__init__("billing_unavailable")
        self.detail = detail
        self.may_have_arrived = may_have_arrived

    def __str__(self) -> str:
        return self.detail


# ═══════════════════════════════════════════════════════════════════════════════
# Site client
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Reservation:
    charge_id: str
    credits: int
    priority: str
    user_id: str
    config_version: int


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the service key to wherever it points."""

    def redirect_request(self, *args, **kwargs):
        return None


def _refusal(status: int, code: Optional[str]) -> BillingError:
    if status >= 500:
        return BillingUnavailable(f"HTTP {status}", may_have_arrived=True)
    if code in ACCOUNT_CODES:
        return AccountRefusal(code)
    if code in CONFIGURATION_CODES:
        return ConfigurationError(code)
    if code in CHARGE_CODES:
        return ChargeEnded(code)
    return BillingUnavailable(f"unexpected answer: HTTP {status}", may_have_arrived=False)


def _error_code(error: urllib.error.HTTPError) -> Optional[str]:
    """``data.code`` of a refusal's body, if it has one."""
    try:
        code = json.loads(error.read(_MAX_ANSWER_BYTES))["data"]["code"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RecursionError):
        return None
    return code if isinstance(code, str) else None


class SiteClient:
    """The charges API. Each call is a blocking ``urllib`` request run in a thread."""

    def __init__(self, config: BillingConfig) -> None:
        self.config = config
        # Whether the last finished call got an answer this server can use.
        self.healthy = True
        self._opener = urllib.request.build_opener(_NoRedirect)

    async def config_data(self) -> tuple[int, dict[str, int]]:
        """``(version, priority ranks)`` of ``GET /config``."""
        answer = await self._call("GET", "/config")
        version, priorities = answer.get("version"), answer.get("priorities")
        if (type(version) is not int or not isinstance(priorities, dict)
                or any(type(rank) is not int for rank in priorities.values())):
            raise self._unreadable("config")
        return version, dict(priorities)

    async def reserve(self, body: Mapping[str, Any]) -> Reservation:
        answer = await self._call("POST", "/charges", body)
        charge_id, user_id = answer.get("charge_id"), answer.get("user_id")
        credits, priority = answer.get("credits"), answer.get("priority")
        version = answer.get("config_version")
        if not (isinstance(charge_id, str) and _ID.fullmatch(charge_id)
                and isinstance(user_id, str) and _ID.fullmatch(user_id)
                and type(credits) is int and isinstance(priority, str) and _ID.fullmatch(priority)
                and type(version) is int):
            raise self._unreadable("reservation")
        return Reservation(charge_id, credits, priority, user_id, version)

    async def commit(self, charge_id: str) -> Optional[int]:
        return await self._settle(charge_id, "commit")

    async def release(self, charge_id: str) -> Optional[int]:
        return await self._settle(charge_id, "release")

    async def heartbeat(self, charge_id: str) -> Optional[int]:
        return await self._settle(charge_id, "heartbeat")

    async def _settle(self, charge_id: str, action: str) -> Optional[int]:
        """The answer's ``config_version``."""
        answer = await self._call("POST", f"/charges/{charge_id}/{action}")
        version = answer.get("config_version")
        return version if type(version) is int else None

    def _unreadable(self, what: str) -> BillingUnavailable:
        self.healthy = False
        return BillingUnavailable(f"unreadable {what} answer", may_have_arrived=True)

    async def _call(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None) -> dict:
        # urllib's timeout covers each socket operation, not name lookup or an
        # answer that trickles in: the whole call is bounded here too. Not with
        # wait_for, which before Python 3.12 can swallow a cancellation.
        call = asyncio.ensure_future(asyncio.to_thread(self._request, method, path, body))
        try:
            finished, _ = await asyncio.wait({call}, timeout=self.config.timeout_sec + 0.5)
        finally:
            call.cancel()  # A no-op once it finished.
        if not finished:
            self.healthy = False
            raise BillingUnavailable("timed out", may_have_arrived=True)
        try:
            answer = call.result()
        except (BillingUnavailable, ConfigurationError):
            self.healthy = False
            raise
        except BillingError:
            self.healthy = True
            raise
        self.healthy = True
        return answer

    def _request(self, method: str, path: str, body: Optional[Mapping[str, Any]]) -> dict:
        headers = {"Authorization": f"Bearer {self.config.service_key}", "Accept": "application/json",
                   "User-Agent": "TokenRig"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif method == "POST":
            data = b""
        request = urllib.request.Request(f"{self.config.site_url}/api/backend/v1{path}",
                                         data=data, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=self.config.timeout_sec) as response:
                raw = response.read(_MAX_ANSWER_BYTES)
        except urllib.error.HTTPError as error:
            with error:
                raise _refusal(error.code, _error_code(error)) from None
        except (OSError, http.client.HTTPException) as error:
            reason = error.reason if isinstance(error, urllib.error.URLError) else error
            # Refused, unresolved and untrusted connections never carried it.
            unsent = isinstance(reason, (ConnectionRefusedError, socket.gaierror,
                                         ssl.SSLCertVerificationError))
            raise BillingUnavailable(f"{type(reason).__name__}: {reason}",
                                     may_have_arrived=not unsent) from None
        try:
            answer = json.loads(raw)
        except (ValueError, RecursionError):
            answer = None
        if not isinstance(answer, dict):
            raise BillingUnavailable("unreadable answer", may_have_arrived=True)
        return answer


# ═══════════════════════════════════════════════════════════════════════════════
# Charges
# ═══════════════════════════════════════════════════════════════════════════════

class Charge:
    """A reservation from the moment it is made until it is settled."""

    def __init__(self, billing: "Billing", reservation: Reservation) -> None:
        self.billing = billing
        self.id = reservation.charge_id
        self.credits = reservation.credits
        self.priority = reservation.priority
        self.user_id = reservation.user_id
        # "committed", "released" or "failed", once settling ended.
        self.outcome: Optional[str] = None
        # "commit" or "release", once settling began.
        self.action: Optional[str] = None
        self._settling: Optional[asyncio.Task] = None
        self._beating: Optional[asyncio.Task] = None

    @property
    def rank(self) -> int:
        """The queue rank of the reserved priority; higher is served first."""
        return self.billing.rank(self.priority)

    def start_heartbeat(self) -> None:
        self._beating = asyncio.create_task(self._heartbeat())

    def commit(self) -> None:
        """Charge the user: the result was delivered. Only the first settle counts."""
        self._settle("commit")

    def release(self) -> None:
        """Charge nothing. Only the first settle counts."""
        self._settle("release")

    def when_settled(self, callback: Callable[[], Any]) -> None:
        """Run *callback* once :attr:`outcome` is known; settle before calling."""
        assert self._settling is not None

        def done(_task: asyncio.Task) -> None:
            self.outcome = self.outcome or "failed"  # Cancelled at shutdown.
            callback()

        self._settling.add_done_callback(done)

    def _settle(self, action: str) -> None:
        if self.action is not None:
            return
        self.action = action
        if self._beating is not None:
            self._beating.cancel()
        self.billing._open.discard(self)
        self._settling = self.billing._spawn(self._run_settle(action))

    async def _run_settle(self, action: str) -> None:
        call = self.billing.client.commit if action == "commit" else self.billing.client.release
        failure = ""
        for delay in (0.0, *self.billing.retry_delays):
            if delay:
                await asyncio.sleep(delay)
            try:
                version = await call(self.id)
            except BillingUnavailable as exc:
                failure = str(exc)
                continue
            except BillingError as exc:
                # A late or refused commit means a delivered result goes unpaid.
                level = (logging.ERROR if action == "commit" or isinstance(exc, ConfigurationError)
                         else logging.WARNING)
                logger.log(level, "billing: %s of charge %s refused: %s", action, self.id, exc.code)
                self.outcome = "failed"
                return
            self.outcome = "committed" if action == "commit" else "released"
            self.billing._note_version(version)
            return
        self.outcome = "failed"
        if action == "commit":
            logger.error("billing: commit of charge %s failed: %s", self.id, failure)
        else:
            logger.warning("billing: release of charge %s failed, left to the site's expiry: %s",
                           self.id, failure)

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(self.billing.config.heartbeat_sec)
            try:
                self.billing._note_version(await self.billing.client.heartbeat(self.id))
            except BillingUnavailable as exc:
                logger.warning("billing: heartbeat of charge %s failed: %s", self.id, exc)
            except BillingError as exc:
                logger.error("billing: heartbeat of charge %s refused: %s", self.id, exc.code)
                return


class Billing:
    """Reservations, their settling and the cached site configuration."""

    def __init__(self, config: BillingConfig, *,
                 retry_delays: tuple[float, ...] = RETRY_DELAYS_SEC) -> None:
        self.config = config
        self.client = SiteClient(config)
        self.retry_delays = tuple(retry_delays)
        # The cached ``GET /config``: its version and queue priority ranks.
        self.version: Optional[int] = None
        self.priorities: dict[str, int] = {}
        self._open: set[Charge] = set()
        # Settles and searches for lost reservations that are still running.
        self._tasks: set[asyncio.Task] = set()
        self._refreshing: Optional[asyncio.Task] = None

    @property
    def status(self) -> str:
        return "ok" if self.client.healthy else "unavailable"

    def rank(self, priority: str) -> int:
        """Unknown priorities, and all of them before a config arrived, rank 0."""
        return self.priorities.get(priority, 0)

    async def start(self) -> None:
        """Fetch the site's configuration. A refused service key raises; a site
        that cannot be reached is only logged."""
        try:
            await self._load_config()
        except BillingError as exc:
            if exc.code == "invalid_service_key":
                raise RuntimeError("the site refused SKINTOKENS_SERVICE_KEY (invalid_service_key)") from None
            self._log_config_failure(exc)

    async def reserve(self, *, request_id: str, access_token: str, operation: str,
                      batch: int) -> Charge:
        """Reserve the cost of one request; raises :class:`BillingError`."""
        if self.version is None:
            self._refresh_config()
        body = {"access_token": access_token, "operation": operation, "batch": batch,
                "request_ref": request_id, "idempotency_key": request_id}
        call = asyncio.ensure_future(self.client.reserve(body))
        try:
            reservation = await asyncio.shield(call)
        except asyncio.CancelledError:
            # The call goes on: whatever it reserves has to be given back.
            self._spawn(self._discard(call, body))
            raise
        except BillingUnavailable as exc:
            logger.warning("billing: reserve for %s failed: %s", request_id, exc)
            if exc.may_have_arrived:
                self._spawn(self._discard_lost(body))
            raise
        except ChargeEnded as exc:
            logger.warning("billing: reserve for %s refused: %s", request_id, exc.code)
            raise BillingUnavailable(exc.code, may_have_arrived=False) from None
        except ConfigurationError as exc:
            logger.error("billing: reserve for %s refused: %s", request_id, exc.code)
            raise
        self._note_version(reservation.config_version)
        charge = Charge(self, reservation)
        self._open.add(charge)
        charge.start_heartbeat()
        return charge

    async def _discard(self, call: "asyncio.Future[Reservation]", body: dict) -> None:
        """Release what a reserve whose request has gone away reserves."""
        try:
            reservation = await call
        except BillingUnavailable as exc:
            if exc.may_have_arrived:
                await self._discard_lost(body)
        except BillingError:
            pass  # Refused: nothing was reserved.
        else:
            Charge(self, reservation).release()

    async def _discard_lost(self, body: dict) -> None:
        """The site may have reserved without this server learning the charge id.
        The same idempotency key gives that charge back, so it can be released."""
        request_id = body["idempotency_key"]
        failure = ""
        for delay in self.retry_delays:
            await asyncio.sleep(delay)
            try:
                reservation = await self.client.reserve(body)
            except BillingUnavailable as exc:
                failure = str(exc)
                continue
            except BillingError as exc:
                logger.info("billing: no open charge to release for %s: %s", request_id, exc.code)
                return
            logger.info("billing: releasing charge %s of the failed reserve for %s",
                        reservation.charge_id, request_id)
            Charge(self, reservation).release()
            return
        logger.warning("billing: could not look up a charge for %s, left to the site's expiry: %s",
                       request_id, failure)

    async def close(self, timeout: float = DRAIN_TIMEOUT_SEC) -> None:
        """Release what is still open and wait for pending settles."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        grace = min(deadline, loop.time() + _DRAIN_GRACE_SEC)
        while self._open and loop.time() < grace:
            await asyncio.sleep(0.02)
        for charge in list(self._open):
            charge.release()
        while self._tasks and loop.time() < deadline:
            await asyncio.wait(set(self._tasks), timeout=deadline - loop.time(),
                               return_when=asyncio.FIRST_COMPLETED)
        left = set(self._tasks)
        if left:
            logger.error("billing: %d settle task(s) unfinished at shutdown", len(left))
        if self._refreshing is not None:
            left.add(self._refreshing)
        for task in left:
            task.cancel()
        for task in left:
            with suppress(asyncio.CancelledError):
                await task

    def _spawn(self, coroutine: Coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ── site configuration ───────────────────────────────────────────────────

    async def _load_config(self) -> None:
        self.version, self.priorities = await self.client.config_data()

    def _note_version(self, version: Optional[int]) -> None:
        if self.version is None or (version is not None and version > self.version):
            self._refresh_config()

    def _refresh_config(self) -> None:
        """Refetch the configuration in the background, one fetch at a time."""
        if self._refreshing is None or self._refreshing.done():
            self._refreshing = asyncio.create_task(self._refetch_config())

    async def _refetch_config(self) -> None:
        try:
            await self._load_config()
        except BillingError as exc:
            self._log_config_failure(exc)

    def _log_config_failure(self, exc: BillingError) -> None:
        level = logging.ERROR if isinstance(exc, ConfigurationError) else logging.WARNING
        logger.log(level, "billing: cannot fetch the site configuration: %s", exc)
