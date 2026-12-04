"""Logging: one summary line per request, daily archive, failure dumps."""
import logging

import serve
from src.errors import InputError
from src.server import log_archive, logs


def test_prune_logs_keeps_only_recent_days(tmp_path):
    from datetime import date, timedelta
    today = date.today()
    old = (today - timedelta(days=100)).isoformat()
    ancient = (today - timedelta(days=400)).isoformat()
    (tmp_path / f"skintokens-{old}.log").write_text("old\n")
    (tmp_path / f"skintokens-{ancient}.log").write_text("older\n")
    (tmp_path / f"skintokens-{today.isoformat()}.log").write_text("new\n")
    (tmp_path / "skintokens-2026-99-99.log").write_text("undated\n")  # not a real date
    (tmp_path / "other-2026-01-01.log").write_text("foreign\n")  # not this prefix
    log_archive.prune_logs(tmp_path, retention_days=92)
    assert (tmp_path / f"skintokens-{today.isoformat()}.log").exists()
    assert (tmp_path / "skintokens-2026-99-99.log").exists()
    assert (tmp_path / "other-2026-01-01.log").exists()
    assert not (tmp_path / f"skintokens-{old}.log").exists()
    assert not (tmp_path / f"skintokens-{ancient}.log").exists()


def test_prune_dumps_keeps_newest(tmp_path):
    from datetime import date, timedelta
    dump = tmp_path / "dump"
    today = date.today()
    days = [today - timedelta(days=i) for i in range(6)]  # newest first
    for i, day in enumerate(days):
        (dump / day.isoformat() / f"req{i}").mkdir(parents=True)
    # An undated directory is the oldest, so it goes first.
    (dump / "misc").mkdir()
    log_archive.prune_dumps(dump, keep=3)
    # days is newest first, so the three newest are the first three.
    assert sorted(p.name for p in dump.iterdir()) == sorted(
        d.isoformat() for d in days[:3])


def test_prune_dumps_counts_requests_not_days(tmp_path):
    import os
    dump = tmp_path / "dump"
    for i in range(5):  # one day, five requests, increasing mtime
        req = dump / "2026-01-01" / f"req{i}"
        req.mkdir(parents=True)
        os.utime(req, (1000 + i, 1000 + i))
    (dump / "2025-12-31" / "old").mkdir(parents=True)
    log_archive.prune_dumps(dump, keep=2)
    assert sorted(p.name for p in (dump / "2026-01-01").iterdir()) == ["req3", "req4"]
    assert not (dump / "2025-12-31").exists()  # emptied day is removed


def test_prune_dumps_missing_directory_is_a_noop(tmp_path):
    log_archive.prune_dumps(tmp_path / "dump", keep=3)  # no error


def test_daily_log_rotates_at_line_boundary(tmp_path):
    day = ["2026-01-01"]
    archive = log_archive.DailyLog(tmp_path, today=lambda: day[0])
    archive.write(b"one\npart")
    day[0] = "2026-01-02"
    archive.write(b"ial\ntwo\n")
    archive.close()
    assert (tmp_path / "skintokens-2026-01-01.log").read_bytes() == b"one\npartial\n"
    assert (tmp_path / "skintokens-2026-01-02.log").read_bytes() == b"two\n"


def test_failed_request_is_dumped_with_one_log_line(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    record = serve._RequestRecord("abc123", ("1.2.3.4", 5))
    record.raw_header = '{"filename": "a.glb"}'
    record.header_valid = True
    record.filename = "a.glb"
    record.upload = b"glTFdata"
    record.upload_bytes = 8
    serve.logger.setLevel(logging.DEBUG)
    serve.logger.debug("stage detail")
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        record.fail(exc)
    serve.logger.propagate = True
    with caplog.at_level(logging.DEBUG, logger="skintokens.serve"):
        record.save()
    serve.logger.propagate = False
    lines = [r for r in caplog.records if r.getMessage().startswith("[abc123]")]
    assert len(lines) == 1 and lines[0].levelno == logging.ERROR
    assert "status=error" in lines[0].getMessage() and "boom" in lines[0].getMessage()
    dump = next((tmp_path / "dump").glob("*/abc123"))
    assert (dump / "input.glb").read_bytes() == b"glTFdata"
    assert (dump / "params.json").exists()
    assert "RuntimeError: boom" in (dump / "traceback.txt").read_text()
    assert "stage detail" in (dump / "trace.log").read_text()


def test_successful_request_writes_no_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    record = serve._RequestRecord("ok1", None)
    record.status = "done"
    record.save()
    assert not (tmp_path / "dump").exists()


def test_rejections_and_client_errors_write_no_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    busy = serve._RequestRecord("busy1", None)
    busy.reject("server busy: 18 requests running or queued; retry later")
    busy.save()
    assert busy.status == "rejected"
    bad = serve._RequestRecord("bad1", None)
    bad.raw_header = "not json"
    bad.fail(InputError("invalid JSON message"))
    bad.save()
    assert bad.status == "error" and not bad.server_error
    assert not (tmp_path / "dump").exists()


def test_cancellation_and_benign_disconnect_write_no_dump(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    cancelled = serve._RequestRecord("c1", None)
    cancelled.fail(asyncio.CancelledError())
    cancelled.save()
    assert cancelled.status == "cancelled" and not cancelled.server_error
    disconnected = serve._RequestRecord("d1", None)
    disconnected.fail(RuntimeError("cannot call 'send' once 'close' has already been called"))
    disconnected.save()
    assert disconnected.status == "disconnected" and not disconnected.server_error
    assert not (tmp_path / "dump").exists()


def test_generation_cancelled_is_cancelled_not_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SKINTOKENS_OUTPUT_ROOT", str(tmp_path))
    record = serve._RequestRecord("g1", None)
    record.fail(serve.GenerationCancelled("client requested cancellation"))
    record.save()
    assert record.status == "cancelled" and not record.server_error
    assert record.traceback is None
    assert not (tmp_path / "dump").exists()


def test_prune_loop_prunes_and_stops(monkeypatch, tmp_path):
    import threading
    monkeypatch.setattr(log_archive, "PRUNE_INTERVAL_SEC", 0.01)
    calls = []
    monkeypatch.setattr(log_archive, "prune_logs", lambda directory: calls.append("logs"))
    monkeypatch.setattr(log_archive, "prune_dumps", lambda directory: calls.append("dumps"))
    stop = threading.Event()
    thread = threading.Thread(target=log_archive._prune_loop, args=(tmp_path / "logs", stop), daemon=True)
    thread.start()
    for _ in range(50):  # wait for the first prune (runs immediately)
        if calls:
            break
        stop.wait(0.01)
    stop.set()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert calls[:2] == ["logs", "dumps"]  # one full prune ran
    count = len(calls)
    stop.wait(0.05)
    assert len(calls) == count  # the loop has stopped


def test_request_id_is_hhmmss_plus_16_hex():
    import re
    rid = serve.new_request_id()
    assert re.fullmatch(r"\d{6}-[0-9a-f]{16}", rid)
