#!/usr/bin/env python3
"""Run a command and archive everything it prints, one file per day.

    python -m src.server.log_archive <command> [args...]

The container runs the server under this wrapper. Its stdout and stderr still reach this process's stdout and
stderr unchanged, so ``docker logs`` sees exactly what it did before, and are
also appended to ``$SKINTOKENS_OUTPUT_ROOT/logs/skintokens-YYYY-MM-DD.log``, named by
the local date. The file only switches at a line boundary, so no line is split
across two days.

The volume would otherwise grow for the server's life, so the wrapper prunes
it in a background thread: once as the command starts and then every
:data:`PRUNE_INTERVAL_SEC` — daily logs older than
:data:`LOG_RETENTION_DAYS` are deleted, and only the :data:`DUMP_KEEP` newest
failure dumps (``dump/<date>/<request>/`` from :mod:`src.server.logs`) are
kept.

SIGTERM and SIGINT are forwarded only to the command, which owns the shutdown
of its workers and their resources; the wrapper exits with
the command's exit code. Archiving never stops the command: if the log
directory cannot be written, the wrapper says so once on stderr and carries on.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from datetime import date, timedelta
from pathlib import Path
from typing import BinaryIO, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_PREFIX = "skintokens"
# Retention: about three months of daily logs, and the 100 newest failure
# dumps (SKINTOKENS_OUTPUT_ROOT/logs and /dump grow for the life of the
# volume, so both are pruned at server start and then hourly).
LOG_RETENTION_DAYS = 92
DUMP_KEEP = 100
# How often the running wrapper re-prunes the volume (see _prune_loop).
PRUNE_INTERVAL_SEC = 3600


def log_dir() -> Path:
    # Same default as src.server.logs.output_root().
    root = os.environ.get("SKINTOKENS_OUTPUT_ROOT", str(REPO_ROOT / "outputs" / "server"))
    return Path(root).expanduser().resolve() / "logs"


def _date_of(name: str) -> Optional[date]:
    """A ``YYYY-MM-DD`` prefix (the daily log name, a dump's date directory)
    as a date, or None when absent or not a real date."""
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", name)
    if match is None:
        return None
    try:
        return date(*(int(part) for part in match.groups()))
    except ValueError:
        return None


def prune_logs(directory: Path, *, retention_days: int = LOG_RETENTION_DAYS) -> None:
    """Delete this prefix' daily logs older than *retention_days*."""
    cutoff = date.today() - timedelta(days=retention_days)
    for path in Path(directory).glob(f"{LOG_PREFIX}-*.log"):
        file_date = _date_of(path.stem)
        if file_date is not None and file_date < cutoff:
            with suppress(OSError):
                path.unlink()


def prune_dumps(directory: Path, *, keep: int = DUMP_KEEP) -> None:
    """Keep the *keep* newest failure dumps (``<date>/<request>/``, by date,
    then mtime); emptied date directories are removed."""
    root = Path(directory)
    if not root.is_dir():
        return
    epoch = date(1970, 1, 1)
    entries = []  # (date, mtime, dump directory)
    day_dirs = []
    for day_dir in sorted(root.iterdir()):
        try:
            if not day_dir.is_dir():
                continue
            day = _date_of(day_dir.name) or epoch
            day_dirs.append(day_dir)
            # An undated directory is itself the dump.
            children = [day_dir] if _date_of(day_dir.name) is None else [
                p for p in day_dir.iterdir() if p.is_dir()]
            for child in children:
                with suppress(OSError):
                    entries.append((day, child.stat().st_mtime, child))
        except OSError:
            continue
    entries.sort()
    for _, _, path in entries[: max(0, len(entries) - keep)]:
        with suppress(OSError):
            shutil.rmtree(path)
    for day_dir in day_dirs:
        with suppress(OSError):
            day_dir.rmdir()  # only succeeds when empty


def _prune_once(directory: Path) -> None:
    """Delete old daily logs in *directory* and old failure dumps beside it;
    never raises."""
    try:
        prune_logs(directory)
        prune_dumps(Path(directory).parent / "dump")
    except OSError as exc:
        sys.stderr.write(f"[log_archive] retention pruning skipped: {exc}\n")
        sys.stderr.flush()


def _prune_loop(directory: Path, stop: threading.Event) -> None:
    """Prune now, then every :data:`PRUNE_INTERVAL_SEC` until *stop* is set."""
    while not stop.is_set():
        _prune_once(directory)
        if stop.wait(PRUNE_INTERVAL_SEC):
            break


class DailyLog:
    """Append bytes to ``<directory>/<prefix>-YYYY-MM-DD.log`` for the current day."""

    def __init__(self, directory: Path, *, prefix: str = LOG_PREFIX,
                 today: Callable[[], str] = lambda: time.strftime("%Y-%m-%d")) -> None:
        self.directory = Path(directory)
        self.prefix = prefix
        self.today = today
        self._lock = threading.Lock()
        self._file: Optional[BinaryIO] = None
        self._day: Optional[str] = None
        self._at_line_start = True
        self._disabled = False

    def path(self, day: str) -> Path:
        return self.directory / f"{self.prefix}-{day}.log"

    def write(self, data: bytes) -> None:
        if not data:
            return
        with self._lock:
            if self._disabled:
                return
            try:
                day = self.today()
                if self._file is not None and day != self._day and not self._at_line_start:
                    # Finish the line in progress in the old day's file, then
                    # rotate for the rest of the chunk. A read can end mid-line
                    # every time, so waiting for one that ends at a line
                    # boundary could keep yesterday's file open indefinitely.
                    end = data.find(b"\n") + 1
                    if not end:
                        self._append(data)
                        return
                    self._append(data[:end])
                    data = data[end:]
                    if not data:
                        return
                if self._file is None or day != self._day:
                    self._open(day)
                self._append(data)
            except OSError as exc:
                self._disable(exc)

    def _append(self, data: bytes) -> None:
        self._file.write(data)
        self._file.flush()
        self._at_line_start = data.endswith(b"\n")

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def _open(self, day: str) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self.directory.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path(day), "ab")
        self._day = day

    def _disable(self, exc: OSError) -> None:
        self._disabled = True
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
        try:
            sys.stderr.write(f"[log_archive] archiving to {self.directory} disabled: {exc}\n")
            sys.stderr.flush()
        except (OSError, ValueError):
            pass


def _pump(source: BinaryIO, sink: BinaryIO, archive: DailyLog) -> None:
    """Copy *source* to *sink* and the archive as it arrives (no line buffering)."""
    fd = source.fileno()
    sink_ok = True
    while True:
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        if sink_ok:
            try:
                sink.write(chunk)
                sink.flush()
            except (OSError, ValueError):
                sink_ok = False  # Keep archiving even if our own output went away.
        archive.write(chunk)


def run(command: Sequence[str], archive: DailyLog, *,
        stdout: Optional[BinaryIO] = None, stderr: Optional[BinaryIO] = None) -> int:
    """Run *command* with its output teed into *archive*; return its exit code."""
    # Prune the volume in the background: at once, then periodically.
    stop_pruning = threading.Event()
    prune_thread = threading.Thread(
        target=_prune_loop, args=(archive.directory, stop_pruning), name="retention-pruner", daemon=True)
    posix = os.name == "posix"
    process = subprocess.Popen(
        list(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        # Isolate the command and its children from terminal signals sent to
        # the wrapper's group. The command coordinates its workers' shutdown.
        start_new_session=posix,
    )

    def forward(signum, _frame) -> None:
        try:
            # Signalling the whole group kills model/compile workers before
            # the gateway can stop them and unlink their named semaphores.
            process.send_signal(signum)
        except OSError:
            pass  # Already gone.

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, forward)

    pumps = [
        threading.Thread(target=_pump, args=(process.stdout, stdout or sys.stdout.buffer, archive),
                         daemon=True),
        threading.Thread(target=_pump, args=(process.stderr, stderr or sys.stderr.buffer, archive),
                         daemon=True),
    ]
    try:
        for pump in pumps:
            pump.start()
        prune_thread.start()
        code = process.wait()
        for pump in pumps:
            # A grandchild may keep a pipe open after the command exits.
            pump.join(timeout=5)
    finally:
        stop_pruning.set()  # _prune_loop's wait returns at once when set.
        if prune_thread.is_alive():  # not started if a pump failed to start
            prune_thread.join(timeout=1)
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        archive.close()
    # A command killed by a signal exits like a shell reports it.
    return code if code >= 0 else 128 - code


def main(argv: Optional[Sequence[str]] = None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        sys.stderr.write("usage: python -m src.server.log_archive <command> [args...]\n")
        return 2
    return run(command, DailyLog(log_dir()))


if __name__ == "__main__":
    sys.exit(main())
