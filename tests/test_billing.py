"""src.server.billing against a fake site: configuration, error mapping, the
config cache, settling, heartbeats and lost reservations."""
import asyncio
import logging
import socket
import time

import pytest

import serve
from billing_fixtures import SERVICE_KEY, TOKEN, FakeSite, Lines, Reply, refusal
from src.server import billing


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    site = FakeSite()
    yield site
    site.close()


@pytest.fixture
def log():
    handler = Lines()
    serve.logger.setLevel(logging.DEBUG)  # conftest restores it.
    serve.logger.addHandler(handler)
    yield handler
    serve.logger.removeHandler(handler)
    assert TOKEN not in handler.text() and SERVICE_KEY not in handler.text()


def make(url, *, timeout=5, heartbeat=300):
    return billing.Billing(billing.BillingConfig(url, SERVICE_KEY, timeout, heartbeat),
                           retry_delays=(0.01, 0.01, 0.01))


def run(site, body, **kwargs):
    async def main():
        service = make(site.url, **kwargs)
        try:
            return await body(service)
        finally:
            await service.close()
    return asyncio.run(main())


def reserve(service, request_id="request-1", **values):
    return service.reserve(**{"request_id": request_id, "access_token": TOKEN,
                              "operation": "rig", "batch": 2, **values})


async def until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.005)


async def settled(charge):
    await until(lambda: charge.outcome is not None)
    return charge.outcome


def at_level(log, level):
    return [r.getMessage() for r in log.records if r.levelno == level]


# ── configuration ───────────────────────────────────────────────────────────

URL = {"SKINTOKENS_SITE_URL": "https://site.example/", "SKINTOKENS_SERVICE_KEY": "key"}


def test_billing_is_required_unless_turned_off():
    with pytest.raises(ValueError, match="billing is required"):
        billing.BillingConfig.from_env({})
    with pytest.raises(ValueError, match="billing is required"):
        billing.BillingConfig.from_env({"SKINTOKENS_SITE_URL": "", "SKINTOKENS_SERVICE_KEY": " "})
    assert billing.BillingConfig.from_env({"SKINTOKENS_BILLING": "off"}) is None
    assert billing.BillingConfig.from_env({"SKINTOKENS_BILLING": " OFF ", "SKINTOKENS_SITE_URL": ""}) is None


@pytest.mark.parametrize("env", [{**URL, "SKINTOKENS_BILLING": "off"},
                                 {"SKINTOKENS_SERVICE_KEY": "key", "SKINTOKENS_BILLING": "off"}])
def test_billing_off_with_a_site_or_key_is_refused(env):
    with pytest.raises(ValueError, match="conflicts") as error:
        billing.BillingConfig.from_env(env)
    assert "key" not in str(error.value).replace("SERVICE_KEY", "")


def test_billing_takes_only_on_or_off():
    with pytest.raises(ValueError, match="on or off"):
        billing.BillingConfig.from_env({**URL, "SKINTOKENS_BILLING": "maybe"})
    assert billing.BillingConfig.from_env({**URL, "SKINTOKENS_BILLING": "on"}) is not None


def test_configuration_from_the_environment():
    config = billing.BillingConfig.from_env(URL)
    assert config == billing.BillingConfig("https://site.example", "key", 5, 300)
    assert "key" not in repr(config)
    config = billing.BillingConfig.from_env(
        {**URL, "SKINTOKENS_SITE_TIMEOUT_SEC": "60", "SKINTOKENS_CHARGE_HEARTBEAT_SEC": "30"})
    assert (config.timeout_sec, config.heartbeat_sec) == (60, 30)


@pytest.mark.parametrize("env", [
    {"SKINTOKENS_SITE_URL": "https://site.example"},
    {"SKINTOKENS_SERVICE_KEY": "key"},
    {**URL, "SKINTOKENS_SITE_URL": "site.example"},
    {**URL, "SKINTOKENS_SITE_URL": "ftp://site.example"},
    {**URL, "SKINTOKENS_SITE_URL": "https://user:password@site.example"},
    {**URL, "SKINTOKENS_SITE_URL": "https://site.example?x=1"},
    {**URL, "SKINTOKENS_SITE_URL": "https://site.example:port"},
    {**URL, "SKINTOKENS_SERVICE_KEY": "two words"},
    {**URL, "SKINTOKENS_SERVICE_KEY": "line\r\nbreak"},
    {**URL, "SKINTOKENS_SITE_TIMEOUT_SEC": "0"},
    {**URL, "SKINTOKENS_SITE_TIMEOUT_SEC": "61"},
    {**URL, "SKINTOKENS_CHARGE_HEARTBEAT_SEC": "29"},
    {**URL, "SKINTOKENS_CHARGE_HEARTBEAT_SEC": "1501"},
    {"SKINTOKENS_SITE_TIMEOUT_SEC": "soon"},
])
def test_invalid_configuration_is_refused_without_echoing_secrets(env):
    with pytest.raises(ValueError) as error:
        billing.BillingConfig.from_env(env)
    assert "password" not in str(error.value) and "two words" not in str(error.value)
    assert "break" not in str(error.value)


# ── calls and error mapping ─────────────────────────────────────────────────

def test_reserve_sends_the_key_and_the_request_and_settles_once(site, log):
    async def body(service):
        charge = await reserve(service)
        assert (charge.id, charge.credits, charge.priority, charge.user_id) == (
            "charge-1", 5, "normal", "user-1")
        charge.commit()
        charge.release()  # Only the first settle counts.
        charge.commit()
        assert await settled(charge) == "committed"

    run(site, body)
    (call,) = site.of("reserve")
    assert call[2] == {"access_token": TOKEN, "operation": "rig", "batch": 2,
                       "request_ref": "request-1", "idempotency_key": "request-1"}
    assert {call[3] for call in site.calls} == {f"Bearer {SERVICE_KEY}"}
    assert site.actions() == ["reserve", "commit"]
    assert site.of("commit")[0][1] == "charge-1"


@pytest.mark.parametrize("status, code", [
    (401, "auth_required"), (402, "insufficient_credits"), (409, "batch_limit"),
    (409, "concurrency_limit"), (403, "account_suspended"),
])
def test_account_refusals_keep_their_code(site, log, status, code):
    async def body(service):
        site.script("reserve", refusal(status, code))
        with pytest.raises(billing.AccountRefusal) as error:
            await reserve(service)
        assert error.value.code == code and service.status == "ok"

    run(site, body)
    assert site.actions() == ["reserve"]  # Nothing reserved, nothing to release.


@pytest.mark.parametrize("status, code", [
    (401, "invalid_service_key"), (403, "operation_not_allowed"), (400, "invalid_input"),
    (409, "idempotency_conflict"),
])
def test_configuration_errors_are_logged_as_errors(site, log, status, code):
    async def body(service):
        await service.start()  # So no config fetch runs beside the reserve.
        site.script("reserve", refusal(status, code))
        with pytest.raises(billing.ConfigurationError) as error:
            await reserve(service)
        assert error.value.code == code and service.status == "unavailable"

    run(site, body)
    assert any(code in message for message in at_level(log, logging.ERROR))
    assert site.actions() == ["reserve"]


@pytest.mark.parametrize("reply", [
    Reply(429, {"data": {"code": "rate_limited"}}),
    Reply(404, b"<html>not found</html>"),
    Reply(401, {"statusCode": 401}),
    refusal(409, "charge_released"),
])
def test_other_refusals_are_outages_with_nothing_to_release(site, log, reply):
    async def body(service):
        site.script("reserve", reply)
        with pytest.raises(billing.BillingUnavailable):
            await reserve(service)

    run(site, body)
    assert site.actions() == ["reserve"]


def test_redirects_are_not_followed(site, log):
    other = FakeSite()
    try:
        async def body(service):
            site.script("reserve", Reply(307, {}, headers=(("Location", other.url + "/api/backend/v1/charges"),)))
            with pytest.raises(billing.BillingUnavailable):
                await reserve(service)

        run(site, body)
        assert other.calls == []
    finally:
        other.close()


@pytest.mark.parametrize("reply", [
    Reply(500, {}), Reply(502, b"bad gateway"), refusal(503, "invalid_service_key"),
    Reply(200, b"not json"), Reply(200, {"charge_id": "../../escape"}), Reply(delay=1.0),
])
def test_a_reserve_with_an_uncertain_outcome_is_looked_up_and_released(site, log, reply):
    async def body(service):
        await service.start()  # So no config fetch runs beside the reserve.
        site.script("reserve", reply)
        with pytest.raises(billing.BillingUnavailable):
            await reserve(service)
        assert service.status == "unavailable"
        await until(lambda: site.of("release"))
        assert service.status == "ok"

    run(site, body, timeout=0.3)
    first, again = site.of("reserve")
    assert first[2] == again[2]  # The same idempotency key finds the same charge.
    assert site.actions() == ["reserve", "reserve", "release"]


def test_a_lost_reservation_is_left_to_expiry_after_the_retries(site, log):
    async def body(service):
        site.script("reserve", *[Reply(500, {})] * 4)
        with pytest.raises(billing.BillingUnavailable):
            await reserve(service)
        await until(lambda: "left to the site's expiry" in log.text())

    run(site, body)
    assert site.actions() == ["reserve"] * 4


def test_a_refused_lookup_releases_nothing(site, log):
    async def body(service):
        site.script("reserve", Reply(500, {}), refusal(402, "insufficient_credits"))
        with pytest.raises(billing.BillingUnavailable):
            await reserve(service)
        await until(lambda: "no open charge" in log.text())

    run(site, body)
    assert site.actions() == ["reserve", "reserve"]


def test_a_refused_connection_is_an_outage_that_reserved_nothing(log):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{probe.getsockname()[1]}"

    async def main():
        service = make(url)
        await service.start()  # An unreachable site does not fail startup.
        assert service.status == "unavailable" and service.rank("high") == 0
        with pytest.raises(billing.BillingUnavailable) as error:
            await reserve(service)
        assert not error.value.may_have_arrived
        assert not service._tasks
        await service.close()

    asyncio.run(main())


def test_a_request_cancelled_during_its_reserve_gives_the_charge_back(site, log):
    async def body(service):
        site.script("reserve", Reply(delay=0.2))
        request = asyncio.create_task(reserve(service))
        await until(lambda: site.of("reserve"))
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    run(site, body)  # close() waits for the release.
    assert site.actions() == ["reserve", "release"]


# ── settling ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("action", ["commit", "release"])
def test_a_settle_is_retried(site, log, action):
    async def body(service):
        site.script(action, Reply(500, {}), Reply(delay=1.0), Reply(502, {}))
        charge = await reserve(service)
        getattr(charge, action)()
        assert await settled(charge) == ("committed" if action == "commit" else "released")

    run(site, body, timeout=0.3)
    assert len(site.of(action)) == 4


@pytest.mark.parametrize("action, level", [("commit", logging.ERROR), ("release", logging.WARNING)])
def test_a_settle_that_keeps_failing_gives_up(site, log, action, level):
    async def body(service):
        site.script(action, *[Reply(500, {})] * 4)
        charge = await reserve(service)
        getattr(charge, action)()
        assert await settled(charge) == "failed"

    run(site, body)
    assert len(site.of(action)) == 4
    assert any(f"{action} of charge charge-1 failed" in message for message in at_level(log, level))


def test_a_late_commit_is_an_error_and_is_not_retried(site, log):
    async def body(service):
        site.script("commit", refusal(409, "charge_expired"))
        charge = await reserve(service)
        charge.commit()
        assert await settled(charge) == "failed"
        assert service.status == "ok"

    run(site, body)
    assert len(site.of("commit")) == 1
    assert any("charge_expired" in message for message in at_level(log, logging.ERROR))


def test_heartbeats_run_until_the_charge_is_settled(site, log):
    async def body(service):
        site.script("heartbeat", Reply(500, {}))  # A failure does not stop them.
        charge = await reserve(service)
        await until(lambda: len(site.of("heartbeat")) >= 3)
        charge.release()
        await settled(charge)
        await asyncio.sleep(0.05)  # A beat in flight may still arrive.
        count = len(site.of("heartbeat"))
        await asyncio.sleep(0.2)
        assert len(site.of("heartbeat")) == count

    run(site, body, heartbeat=0.03)


def test_a_heartbeat_of_an_ended_charge_stops(site, log):
    async def body(service):
        site.script("heartbeat", refusal(409, "charge_expired"))
        charge = await reserve(service)
        await until(lambda: site.of("heartbeat"))
        await asyncio.sleep(0.2)
        assert len(site.of("heartbeat")) == 1
        charge.release()

    run(site, body, heartbeat=0.03)


def test_close_releases_open_charges_and_waits_for_pending_settles(site, log):
    async def main():
        service = make(site.url)
        pending = await reserve(service, "a")
        await reserve(service, "b")
        site.script("commit", Reply(delay=0.3))
        pending.commit()
        await service.close()
        assert pending.outcome == "committed"

    asyncio.run(main())
    assert sorted(site.actions()) == ["commit", "release", "reserve", "reserve"]
    assert site.of("release")[0][1] == "charge-2"


def test_close_gives_up_at_its_deadline(site, log):
    async def main():
        service = make(site.url)
        charge = await reserve(service)
        site.script("commit", Reply(delay=1.0))
        charge.commit()
        reported = []
        charge.when_settled(lambda: reported.append(charge.outcome))
        started = time.monotonic()
        await service.close(timeout=0.3)
        await asyncio.sleep(0)
        assert time.monotonic() - started < 2 and reported == ["failed"]

    asyncio.run(main())
    assert any("unfinished at shutdown" in message for message in at_level(log, logging.ERROR))


# ── site configuration ──────────────────────────────────────────────────────

def test_priorities_come_from_the_config_and_follow_newer_versions(site, log):
    async def body(service):
        await service.start()
        assert service.version == 1
        assert (service.rank("high"), service.rank("normal"), service.rank("unknown")) == (1, 0, 0)
        (await reserve(service, "a")).release()
        assert len(site.of("config")) == 1  # The same version: no refetch.
        site.version, site.priorities = 2, {"normal": 0, "high": 5}
        charge = await reserve(service, "b")
        await until(lambda: service.version == 2)
        assert service.rank("high") == 5
        # A settle answer announces a newer version too.
        site.version, site.priorities = 3, {"normal": 0, "high": 7}
        charge.release()
        await until(lambda: service.version == 3)
        assert service.rank("high") == 7

    run(site, body)


def test_a_missed_config_is_fetched_on_the_next_reserve(site, log):
    async def body(service):
        site.script("config", Reply(500, {}))
        await service.start()
        assert service.version is None
        site.priority = "high"
        charge = await reserve(service)
        await until(lambda: service.version == 1)
        assert charge.rank == 1

    run(site, body)


def test_a_refused_service_key_fails_startup(site, log):
    async def body(service):
        site.script("config", refusal(401, "invalid_service_key"))
        with pytest.raises(RuntimeError, match="SKINTOKENS_SERVICE_KEY"):
            await service.start()

    run(site, body)
