"""
SkinTokens / TokenRig inference server — FastAPI persistent service.

This process is the gateway: it holds the WebSocket connections and loads no
model. A request runs in three stages on two pools of worker processes
(``src/server/pool.py``), so the CPU and GPU work of different requests
overlap:

1. ``prepare`` on a CPU worker: parse the upload, sample the point clouds.
2. ``infer`` on a GPU worker: generate one batch of skeleton candidates.
3. ``export`` on a CPU worker: select and export one result.

Each GPU worker runs one request at a time, with up to four candidate rows.
The GPU pool runs ``SKINTOKENS_WORKERS`` workers **on each** visible GPU
(pinned round-robin, each worker sees its card as ``cuda:0``). The CPU workers (``SKINTOKENS_CPU_WORKERS``) load no model and
see no GPU (``src/server/stages.py``). So with one GPU worker, the next
request is parsed while the current one is on the GPU, and the previous one
is exported meanwhile. A request waits for each stage's free worker (exports
ahead of new parses; then by the priority MotionCrossOL's relay gives it,
else in FIFO order) and gets a once-per-second queue heartbeat meanwhile.

Clients submit a 3D file (GLB/glTF) and receive one result over WebSocket.
The CPU worker reports available export formats at startup.

MotionCrossOL bills the requests in its relay: it reserves a request's cost
before the request reaches this server, and commits it once it has passed the
result frame on. The server never calls the site (src/server/relay_gate.py).

Run:
    python serve.py --host 0.0.0.0 --port 8087

Environment variables:
    SKINTOKENS_WORKERS        GPU worker processes per GPU (default 1); total
                              GPU workers = this times the number of visible GPUs
    SKINTOKENS_BATCH_SLOTS    Candidates per request (1-4, default 4).
                              0 selects one candidate via transformers.
    SKINTOKENS_CPU_WORKERS    CPU worker processes for parsing and export
                              (default 0 = twice the GPU workers)
    SKINTOKENS_MODEL_CKPT     Path to the model checkpoint
    SKINTOKENS_HF_PATH        Optional HuggingFace model path
    SKINTOKENS_DEVICE         Device override (default: cuda if available)
    SKINTOKENS_ENABLE_GLB_OUTPUT  1 to also serve "output": "glb" (whole GLBs,
                              several times larger); default: rig payloads only
    SKINTOKENS_MAX_QUEUE      Requests that may wait beyond the ones the workers
                              hold (default 16); more are refused with
                              "server busy". Only requests whose upload has
                              arrived count
    SKINTOKENS_MAX_UPLOADING / SKINTOKENS_USER_MAX_UPLOADING
                              Requests receiving their upload at once (16), and
                              per relayed user, or per address in open access (2)
    SKINTOKENS_MAX_PENDING_CONNECTIONS
                              Connections not past their header yet (64)
    SKINTOKENS_HEADER_TIMEOUT_SEC / SKINTOKENS_UPLOAD_TIMEOUT_SEC
                              Time a client has to send its header (30) / file (300)
    SKINTOKENS_MAX_UPLOAD_MB, SKINTOKENS_INPUT_*  Upload size and geometry limits
                              (src/rig_package/glb_io/limits.py)
    SKINTOKENS_RELAY_SECRET   The secret MotionCrossOL's relay signs requests with
                              (this backend's key in the site's /admin); several
                              keys, comma-separated, to serve several regions;
                              required unless SKINTOKENS_ACCESS=open
    SKINTOKENS_ACCESS         relay (default) or open: no relay, every request
                              served directly, free and without sign-in
    SKINTOKENS_RELAY_MAX_SKEW_SEC  How far a signature's time may be from this
                              server's clock (300)
    SKINTOKENS_ALLOWED_IPS    Addresses / CIDR ranges that may connect (unset: any)

Unless access is open, only MotionCrossOL's relay gets in: every request must
carry its signature (src/server/relay_gate.py), and ``SKINTOKENS_ALLOWED_IPS``
can also limit the addresses that may connect. In open access the server has
no authentication and accepts WebSocket connections from any origin: expose it
only on a trusted network or behind an authenticating proxy.
"""

import argparse
import json
import os
import asyncio
import logging
import math
import time
import traceback
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Optional

from src.server.logs import (LOG_DATE_FORMAT, RequestTrace, bind_trace, configure_logging,
                             save_request_dump, unbind_trace)

configure_logging()
logger = logging.getLogger("skintokens.serve")

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.errors import GenerationError, InputError
from src.rig_package.glb_io.limits import InputLimitConfigError, InputLimits
from src.server import config, relay_gate
from src.server.interruptions import InterruptionLimiter
from src.server.config import GenParams, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, SUPPORTED_EXT
from src.server.pool import WorkerPool
from src.server.worker import GenerationCancelled

WORKER_SPEC = "src.server.pipeline:SERVICE"  # the GPU stage
CPU_WORKER_SPEC = "src.server.stages:SERVICE"  # the CPU stages
RIG_RESULT_CHUNK_BYTES = 256 * 1024


def new_request_id() -> str:
    """A per-request id for logs, failure dumps and client responses.

    The local ``HHMMSS`` prefix (same clock as the dump date directories) makes a
    request's time of day visible at a glance, and the 64-bit random suffix
    (16 hex chars) keeps the birthday-collision odds negligible even over
    millions of requests, so two concurrent requests never share a dump dir."""
    return f"{time.strftime('%H%M%S', time.localtime())}-{uuid.uuid4().hex[:16]}"


# --------------------------------------------------------------------------- #
# Global state
# --------------------------------------------------------------------------- #
class ServerState:
    pool: Optional[WorkerPool] = None  # GPU workers: inference
    cpu_pool: Optional[WorkerPool] = None  # CPU workers: parsing and export
    ready: bool = False
    loaded_at: float = 0.0
    active_jobs: int = 0
    # Requests whose upload has arrived: running or waiting for a worker.
    # Capped by ``_admission_limit``. A request still uploading is not
    # counted: it holds no slot.
    admitted: int = 0
    # Requests receiving their upload (capped by config.MAX_UPLOADING), and
    # connections that have not sent their header (MAX_PENDING_CONNECTIONS).
    uploading: int = 0
    pending: int = 0
    # Who may connect (src/server/relay_gate.py), read at startup.
    relay: Optional[relay_gate.RelayConfig] = None

    @property
    def working(self) -> bool:
        return self.active_jobs > 0


state = ServerState()


class CancellationToken:
    """A request's cancellation flag, on the event loop."""

    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.reason = "generation cancelled"

    @property
    def cancelled(self) -> bool:
        return self.event.is_set()

    def cancel(self, reason: str) -> None:
        if not self.event.is_set():
            self.reason = reason
            self.event.set()

    async def wait(self) -> None:
        await self.event.wait()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise GenerationCancelled(self.reason)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def _parse_text_message(text) -> dict:
    """A client's JSON text message as a dict, bounded in size before parsing
    (the gateway's event loop parses it, so it must stay cheap)."""
    if not isinstance(text, str):
        raise InputError("expected a JSON text message")
    if len(text) > config.MAX_TEXT_MESSAGE_BYTES or len(text.encode("utf-8")) > config.MAX_TEXT_MESSAGE_BYTES:
        raise InputError(f"JSON message too large (max {config.MAX_TEXT_MESSAGE_BYTES} bytes)")
    try:
        message = json.loads(text)
    except (ValueError, RecursionError):
        raise InputError("invalid JSON message") from None
    if not isinstance(message, dict):
        raise InputError("expected a JSON object")
    return message


def _request_filename(req: dict) -> str:
    filename = req.pop("filename", None)
    if filename is None:  # omitted or null
        return "input.glb"
    if not isinstance(filename, str) or len(filename) > config.MAX_FILENAME_CHARS:
        raise InputError(f"filename must be a string of at most {config.MAX_FILENAME_CHARS} characters")
    return filename


def _request_params(req: dict) -> GenParams:
    """The request's generation parameters. A null one takes its default, like
    an omitted one; unknown fields are ignored."""
    if req.get("batch_size") is not None:
        raise InputError("batch_size is controlled by the server")
    try:
        return GenParams(**{k: v for k, v in req.items()
                            if k in GenParams.model_fields and v is not None})
    except ValidationError as exc:
        raise InputError(str(exc)) from None


def _unsupported_output_message(output: str) -> str:
    supported = ", ".join(f'"{f}"' for f in config.OUTPUT_FORMATS)
    message = f'output "{output}" is not supported by this server; supported: {supported}'
    if output == "glb":
        message += ' (send "output": "rig" and add the rig to the upload on the client)'
    return message


def visible_gpu_count() -> int:
    """The number of GPUs the pool spreads across.

    ``torch.cuda.device_count()`` honours ``CUDA_VISIBLE_DEVICES`` and never
    creates a CUDA context, so the gateway (which loads no model) can call it.
    Returns 1 when no CUDA is visible, so a single-GPU / CPU host still starts
    one worker per GPU.
    """
    try:
        import torch
        count = torch.cuda.device_count()
    except Exception:
        count = 0
    return max(1, int(count))


def _gpu_workers() -> int:
    return config.WORKERS_PER_GPU * visible_gpu_count()


def _admission_limit() -> int:
    gpu_workers = _gpu_workers()
    return gpu_workers + config.cpu_workers(gpu_workers) + config.MAX_QUEUE


def _client_error_message(exc: BaseException, request_id: str) -> str:
    """What a client is told about a failure: the message of an invalid request
    or input (:class:`InputError`) or of a failed generation
    (:class:`GenerationError`), else only the error type; details of internal
    errors stay in the server log."""
    if isinstance(exc, InputLimitConfigError):
        return f"input limits are unavailable; request {request_id}"
    if isinstance(exc, InputError):
        return str(exc)
    if isinstance(exc, GenerationError):
        return f"{exc}; request {request_id}"
    return f"internal error ({type(exc).__name__}); request {request_id}"


def _validate_upload(file_data: bytes, filename: str) -> str:
    """The upload's (supported) suffix; the client's filename is used for nothing else."""
    suffix = Path(str(filename)).suffix.lower()
    if suffix not in SUPPORTED_EXT:
        raise InputError(f"Unsupported file format: {suffix}. Supported: {SUPPORTED_EXT}")
    if len(file_data) > MAX_UPLOAD_BYTES:
        raise InputError(f"Uploaded file is too large: {len(file_data)} bytes "
                         f"(max {MAX_UPLOAD_MB} MB)")
    return suffix


async def _generate(
    file_data: bytes,
    filename: str,
    params: GenParams,
    request_id: str,
    progress_callback=None,
    cancellation: Optional[CancellationToken] = None,
    queue_callback=None,
    priority: int = 0,
    on_worker_start=None,
    upload_encoding: Optional[str] = None,
):
    """Run one generation: ``prepare`` on a CPU worker, ``infer`` on a GPU
    worker, ``export`` on a CPU worker, each on the next free one.

    ``progress_callback(percent, stage, elapsed)`` is called on the event loop
    for each progress event of the stages, ``elapsed`` counted from when the
    first stage started. ``queue_callback`` (async) is invoked once per second
    with ``(phase, waited_sec, queue_ahead)`` while the request waits for a
    worker, ``phase`` being the stage it waits for. *priority* is the request's
    rank in every stage's queue (higher first).

    The stages hand their data on as packed bytes the gateway only forwards.

    Returns:
        List of (payload_bytes, meta_dict) tuples, with the selected skeleton's
        quality information in the metadata.
    """
    cancellation = cancellation or CancellationToken()
    suffix = _validate_upload(file_data, filename)
    cancellation.raise_if_cancelled()
    if state.pool is None or state.cpu_pool is None:
        raise RuntimeError("model still loading")

    # Every stage samples under seeds derived from this one.
    job = {**params.with_seed().model_dump(), "request_id": request_id}
    logger.debug("[%s] submitted queued=%s filename=%r", request_id,
                 state.cpu_pool.would_queue(), filename)
    wait_started = time.monotonic()
    started: Optional[float] = None

    async def on_start():
        nonlocal started
        started = time.monotonic()
        if on_worker_start is not None:
            on_worker_start()
        logger.debug("[%s] CPU worker acquired after %.2fs", request_id,
                     started - wait_started)

    def on_progress(event: dict):
        if progress_callback is not None:
            progress_callback(event["progress"], event["step"],
                              round(time.monotonic() - (started or wait_started), 2))

    stage_options = dict(
        on_progress=on_progress,
        queue_callback=queue_callback,
        cancelled=cancellation.event,
        cancel_reason=lambda: cancellation.reason,
        priority=priority,
    )
    state.active_jobs += 1
    try:
        prepared = await state.cpu_pool.submit(
            {**job, "stage": "prepare", "suffix": suffix, "upload_encoding": upload_encoding}, file_data,
            on_start=on_start, queue_phase="prepare", **stage_options)
        del file_data
        predictions = await state.pool.submit(
            job, prepared["infer"], queue_phase="infer", **stage_options)
        # A request near its end goes ahead of new requests' parsing.
        outputs = await state.cpu_pool.submit(
            {**job, "stage": "export"}, (prepared["export"], predictions),
            queue_phase="export", urgent=True, **stage_options)
    except GenerationCancelled:
        raise GenerationCancelled(cancellation.reason) from None
    finally:
        state.active_jobs -= 1
    return outputs


async def _watch_ws_cancellation(ws: WebSocket, cancellation: CancellationToken,
                                 request_id: str) -> bool:
    """Return True for an explicit cancel message, False for a disconnect."""
    try:
        while True:
            try:
                message = _parse_text_message(await ws.receive_text())
            except (ValueError, KeyError):  # KeyError: a binary frame
                logger.debug("[%s] ignoring invalid WebSocket message", request_id)
                continue
            message_type = message.get("type", message.get("action", ""))
            if str(message_type).lower() in {"cancel", "interrupt"}:
                logger.debug("[%s] explicit cancellation requested", request_id)
                cancellation.cancel("client requested cancellation")
                return True
            logger.debug("[%s] ignoring WebSocket message type=%r", request_id, message_type)
    except WebSocketDisconnect:
        logger.debug("[%s] WebSocket disconnected; cancelling generation", request_id)
        cancellation.cancel("WebSocket client disconnected")
        return False
    except RuntimeError:
        cancellation.cancel("WebSocket client disconnected")
        return False


class _WsOutbox:
    """Sends a connection's JSON messages in order from one task, so progress
    reported by callbacks never blocks (or reorders around) anything else."""

    def __init__(self, ws: WebSocket, cancellation: CancellationToken) -> None:
        self.ws = ws
        self.cancellation = cancellation
        self.queue: asyncio.Queue = asyncio.Queue()
        self.task = asyncio.create_task(self._pump())

    def post(self, message: dict) -> None:
        self.queue.put_nowait(message)

    async def _pump(self) -> None:
        while True:
            message = await self.queue.get()
            try:
                await self.ws.send_json(message)
            except Exception:
                self.cancellation.cancel("WebSocket client disconnected")
            finally:
                self.queue.task_done()

    async def flush(self) -> None:
        await self.queue.join()

    async def close(self) -> None:
        self.task.cancel()
        with suppress(asyncio.CancelledError):
            await self.task


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #
def _cpu_threads() -> int:
    gpu_workers = _gpu_workers()
    return config.worker_cpu_threads(gpu_workers + config.cpu_workers(gpu_workers))


def _worker_options() -> dict:
    return {"model_ckpt": config.MODEL_CKPT, "hf_path": config.HF_PATH,
            "cpu_threads": _cpu_threads(), "batch_slots": config.BATCH_SLOTS}


def _load_relay_config() -> None:
    """Read who may connect from the environment; an invalid setting, or no
    secret outside open access, fails startup."""
    state.relay = relay_gate.RelayConfig.from_env("SKINTOKENS")
    if state.relay.secrets is None:
        logger.info("Open access (SKINTOKENS_ACCESS=open): clients connect directly, nothing is billed")
    else:
        logger.info("Relay access: only requests MotionCrossOL's relay signed are served (%d key%s)",
                    len(state.relay.secrets), "" if len(state.relay.secrets) == 1 else "s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Before the pools, so a bad access setting fails before any model loads.
    _load_relay_config()
    async with _pools():
        yield


@asynccontextmanager
async def _pools():
    """The worker pools, for as long as the server serves."""
    gpus = visible_gpu_count()
    total = config.WORKERS_PER_GPU * gpus
    cpu_total = config.cpu_workers(total)
    logger.info("Starting %d GPU worker process%s (%d per GPU across %d GPU%s) "
                "and %d CPU worker process%s",
                total, "" if total == 1 else "es",
                config.WORKERS_PER_GPU, gpus, "" if gpus == 1 else "s",
                cpu_total, "" if cpu_total == 1 else "es")
    pool = WorkerPool(WORKER_SPEC, config.WORKERS_PER_GPU, visible_gpus=gpus,
                      options=_worker_options(), label="gpu-worker")
    await pool.start()  # closes its workers itself if it fails
    try:
        # The CPU workers build the model's input transform from the config a
        # GPU worker reported (they load no model).
        cpu_pool = WorkerPool(CPU_WORKER_SPEC, cpu_total, cuda=False, label="cpu-worker",
                              options={"predict_transform": pool.info["predict_transform"],
                                       "candidate_count": pool.info["candidate_count"],
                                       "cpu_threads": _cpu_threads()})
        await cpu_pool.start()
    except BaseException:
        await pool.close()
        raise
    state.pool = pool
    state.cpu_pool = cpu_pool
    state.ready = True
    state.loaded_at = time.time()
    logger.info("Pipeline ready: %d GPU worker%s, %d CPU worker%s (%s)",
                total, "" if total == 1 else "s", cpu_total, "" if cpu_total == 1 else "s",
                {k: v for k, v in pool.info.items() if k != "predict_transform"})
    try:
        yield
    finally:
        state.ready = False
        state.pool = None
        state.cpu_pool = None
        # Stopped together: each pool lets its running jobs finish first.
        await asyncio.gather(pool.close(), cpu_pool.close())


app = FastAPI(title="TokenRig Inference Server", version="1.0",
              lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)
# Outermost: only what MotionCrossOL's relay signed gets through; in open
# access clients connect directly (development and self-hosting).
app.add_middleware(
    relay_gate.RelayGate,
    secrets=lambda: state.relay.secrets if state.relay is not None else None,
    max_skew_sec=lambda: state.relay.max_skew_sec if state.relay is not None else 300,
    allowed_ips=config.ALLOWED_IPS,
)


def _output_formats():
    info = getattr(state.cpu_pool, "info", {})
    return info.get("output_formats", [*config.OUTPUT_FORMATS, "skeleton"])


@app.get("/health")
async def health():
    if not state.ready or state.pool is None or state.cpu_pool is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    pool = state.pool.status()
    cpu_pool = state.cpu_pool.status()
    max_admitted = _admission_limit()
    return {
        "status": "busy" if state.admitted >= max_admitted else "ok",
        "working": state.working,
        "active_jobs": state.active_jobs,
        "admitted": state.admitted,
        "max_admitted": max_admitted,
        "workers": pool["workers"],
        "candidate_count": config.candidate_count(config.BATCH_SLOTS),
        "cpu_workers": cpu_pool["workers"],
        "pool": pool,
        "cpu_pool": cpu_pool,
        "queue_depth": pool["queued"] + cpu_pool["queued"],
        "output_formats": _output_formats(),
    }


@app.get("/limits")
async def limits(response: Response) -> dict[str, int]:
    """Report the limits clients need before submitting a generation request."""
    try:
        geometry = InputLimits.from_env()
    except InputLimitConfigError as exc:
        logger.error("Invalid input limit configuration: %s", exc)
        raise HTTPException(status_code=500, detail="input limits are unavailable") from exc
    response.headers["Cache-Control"] = "max-age=300"
    return {
        "MAX_UPLOAD_MB": MAX_UPLOAD_MB,
        "GZIP_UPLOAD_MIN_BYTES": 64 * 1024,
        "INPUT_MAX_NODES": geometry.max_nodes,
        "INPUT_MAX_VERTICES": geometry.max_vertices,
        "INPUT_MAX_FACES": geometry.max_faces,
        "INPUT_MAX_MESH_INSTANCES": geometry.max_mesh_instances,
        "INPUT_MAX_PRIMITIVES": geometry.max_primitives,
        "MAX_NUM_SAMPLES": config.MAX_NUM_SAMPLES,
        "HEADER_TIMEOUT_SEC": config.HEADER_TIMEOUT_SEC,
        "UPLOAD_TIMEOUT_SEC": config.UPLOAD_TIMEOUT_SEC,
        "MAX_QUEUE": config.MAX_QUEUE,
    }


# Errors caused by the request itself (bad parameters or upload, a client that
# went away): logged as warnings; anything else as an error.
_CLIENT_ERRORS = (InputError, WebSocketDisconnect)


# What a client is told when the server's own per-user limits refuse it.
_ACCOUNT_MESSAGES = {
    "too_many_interruptions": "Too many cancelled, disconnected or failed requests; try again shortly",
    "too_many_requests": "Too many of your requests are running at once",
}
interruption_rate = InterruptionLimiter(config.INTERRUPTION_LIMIT, config.INTERRUPTION_WINDOW_SEC)
# Requests accepted per user (uploading, queued or running), by user key.
user_admitted: dict[str, int] = {}
# Requests receiving their upload, by uploader: the relayed user, else the
# client address.
uploading_by: dict[str, int] = {}


def _client_host(client) -> str:
    """The client's address without its port (``unknown`` without one); a
    string is an address the relay reported."""
    if isinstance(client, str):
        return client or "unknown"
    host = getattr(client, "host", None)
    if host is None and isinstance(client, tuple) and client:
        host = client[0]
    return str(host) if host else "unknown"


def _ws_client(ws: WebSocket):
    """Who the client is: the address MotionCrossOL's relay reports for it
    (src/server/relay_gate.py), else the connection's own."""
    return relay_gate.relay_identity(ws).get("client_ip") or ws.client


def _is_benign_ws_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, WebSocketDisconnect):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return (
            "cannot call" in msg and "send" in msg and "close" in msg
        ) or "response already completed" in msg
    return False


class _RequestRecord:
    """One request's details: the source of its single summary log line and,
    when the server fails on it, of its dump (``dump/<date>/<request_id>/``: upload as
    received, header frame, traceback (with the client address) and trace). Create it
    in the request's handler task so the trace also collects the DEBUG lines of tasks it
    starts.
    """

    def __init__(self, request_id: str, client, relay: Optional[dict] = None) -> None:
        self.request_id = request_id
        self.client = client
        self.client_addr = self._client_address(client)
        self.started = time.monotonic()
        self.status = "started"
        self.error: Optional[str] = None
        self.server_error = False
        self.traceback: Optional[str] = None
        self.raw_header: Optional[str] = None
        self.header_valid = False
        self.filename: Optional[str] = None
        self.params: Optional[dict] = None
        self.upload: Optional[bytes] = None  # kept for a dump; released on success
        self.upload_bytes: Optional[int] = None
        self.samples: Optional[int] = None
        self.output_bytes: Optional[int] = None
        # What the relay said about the request (src/server/relay_gate.py),
        # all absent in open access: the user, the queue priority, and the
        # site's charge and credits, which only the log uses. The site settles
        # the charge itself once it has passed the result on.
        relay = relay or {}
        self.relayed = bool(relay)
        self.user: Optional[str] = relay.get("user")
        self.priority: int = relay.get("priority", 0)
        self.charge_id: Optional[str] = relay.get("charge")
        self.credits: Optional[int] = relay.get("credits")
        self.operation: Optional[str] = None
        # Overrides the level the status gives the summary line.
        self.level: Optional[int] = None
        # Whether a worker has started the request's job.
        self.worker_started = False
        # Whether the worker rejected the request's own input.
        self.input_error = False
        # The user key whose admitted-request count this request holds.
        self.user_slot: Optional[str] = None
        self.trace = RequestTrace()
        self._trace_token = bind_trace(self.trace)

    def fail(self, exc: BaseException) -> None:
        if self.status == "done":
            return  # The result was sent: ending the connection cannot undo that.
        if isinstance(exc, (asyncio.CancelledError, GenerationCancelled)):
            status = "cancelled"
        elif _is_benign_ws_disconnect(exc):
            status = "disconnected"
        else:
            status = "error"
        self.status = status
        self.input_error = isinstance(exc, InputError)
        self.error = f"{type(exc).__name__}: {exc}"
        self.server_error = status == "error" and not isinstance(exc, _CLIENT_ERRORS)
        # Formatted now, so the record does not keep the failed frames alive.
        self.traceback = "".join(traceback.format_exception(exc)) if self.server_error else None

    def worker_started_now(self) -> None:
        self.worker_started = True

    def limit_key(self) -> Optional[str]:
        """Whom the per-user limits count against: the relayed user, if any."""
        return f"user:{self.user}" if self.user is not None else None

    def reject(self, message: str, level: Optional[int] = None) -> None:
        """A request refused with an error frame (busy, loading, malformed,
        timed out, over a per-user limit): a ``rejected`` line, a warning
        unless *level* says otherwise, never a dump."""
        self.status = "rejected"
        self.error = message
        self.level = level

    def delivered(self, samples: int, output_bytes: int) -> None:
        """The result frame was sent. The relay charges for it once it has
        passed it on."""
        self.samples = samples
        self.output_bytes = output_bytes
        self.status = "done"

    @staticmethod
    def _client_address(client) -> str:
        """The client's ``ip:port`` (``-`` when no address is known)."""
        if client is None:
            return "-"
        if hasattr(client, "host"):  # Starlette Address
            return f"{client.host}:{client.port}"
        if isinstance(client, tuple) and len(client) == 2:
            return f"{client[0]}:{client[1]}"
        return str(client)

    def dump_files(self) -> dict[str, bytes]:
        files: dict[str, bytes] = {}
        if self.upload is not None:
            suffix = Path(str(self.filename or "")).suffix.lower()
            name = "input" + (suffix if suffix in SUPPORTED_EXT else ".bin")
            if (self.params or {}).get("upload_encoding") == "gzip":
                name += ".gz"
            files[name] = self.upload
        if self.raw_header is not None:
            files["params.json" if self.header_valid else "params.txt"] = self.raw_header.encode("utf-8")
        body = self.traceback or self.error or ""
        files["traceback.txt"] = f"client={self.client_addr}\n\n{body}".encode("utf-8")
        files["trace.log"] = self.trace.text().encode("utf-8")
        return files

    def log_line(self, elapsed: float) -> tuple[int, str]:
        parts = [f"[{self.request_id}]", "generate", f"status={self.status}",
                 f"elapsed={elapsed:.2f}s", f"client={self.client_addr}"]
        if self.filename is not None:
            parts.append(f"filename={self.filename!r}")
        if self.upload_bytes is not None:
            parts.append(f"bytes={self.upload_bytes}")
        if self.params is not None:
            parts.append("params=" + json.dumps(self.params, ensure_ascii=False,
                                                separators=(",", ":"), default=str))
        if self.samples is not None:
            parts.append(f"samples={self.samples}")
        if self.output_bytes is not None:
            parts.append(f"output_bytes={self.output_bytes}")
        if not self.relayed:
            parts.append("access=open")
        else:
            if self.operation is not None:
                parts.append(f"op={self.operation}")
            if self.charge_id is not None:
                parts += [f"charge={self.charge_id}", f"credits={self.credits}"]
            parts.append(f"priority={self.priority}")
            if self.user is not None:
                parts.append(f"user={self.user}")
        if self.error:
            parts.append("error=" + json.dumps(self.error, ensure_ascii=False))
        if self.dump_error:
            parts.append("dump_error=" + json.dumps(self.dump_error, ensure_ascii=False))
        if self.level is not None:
            level = self.level
        elif self.status == "done":
            level = logging.INFO
        elif self.status == "error" and self.server_error:
            level = logging.ERROR
        else:
            level = logging.WARNING
        return level, " ".join(parts)

    dump_error: Optional[str] = None

    def save(self) -> None:
        """Write the dump of a failed request, then the single summary line."""
        unbind_trace(self._trace_token)
        # An abnormal interruption: the job started, then the client cancelled
        # or left, or the worker rejected its input, before the result was
        # delivered.
        if self.user_slot is not None:
            user_admitted[self.user_slot] -= 1
            if not user_admitted[self.user_slot]:
                del user_admitted[self.user_slot]
            self.user_slot = None
        if self.user is not None and self.worker_started and (
                self.status in ("cancelled", "disconnected")
                or (self.status == "error" and self.input_error)):
            interruption_rate.record(self.limit_key())
        if self.status == "started":
            self.status = "incomplete"
        elapsed = time.monotonic() - self.started
        if self.status == "error" and self.server_error:  # unhandled server-side failures only
            try:
                save_request_dump(self.request_id, self.dump_files())
            except Exception as exc:  # The dump never fails the request.
                self.dump_error = f"failed to save request dump: {exc}"
        self.upload = self.raw_header = None
        logger.log(*self.log_line(elapsed))


@app.websocket("/ws/generate")
async def ws_generate(ws: WebSocket):
    """
    WebSocket protocol:
    With upload_encoding="gzip" send one gzip member. Both the wire and
    decoded file must fit MAX_UPLOAD_MB. Decompression runs on the CPU pool.

      client -> {"filename": "model.glb", "output": "rig"|"glb", ...params}
      client -> <binary: file data>
      client -> {"type": "cancel"}
      server -> {"stage": "queued"|"processing"|"done"|"cancelled"|"error", ...}
      server -> {"stage": "done", "format": "skeleton"|"rig"|"glb", "num_samples": 1,
                 "payload_sizes": [N], "payload_size": N, "seed": ..., "quality": {...}}
      server -> <binary: skeleton JSON, rig payload or GLB>

    With accept_result_chunks=true a large rig result is sent as
    payload_chunks consecutive binary messages after the same done header.

    ``output`` defaults to ``"rig"``; formats outside ``config.OUTPUT_FORMATS``
    (``"glb"`` unless SKINTOKENS_ENABLE_GLB_OUTPUT=1) are refused before the upload.

    Behind MotionCrossOL's relay, which has reserved the request's cost and
    signed the handshake, the request queues at the relayed priority, and the
    per-user limits may refuse it with an ``error`` that adds ``"code"``. An
    error that a retry may help adds ``"busy": true``.
    """
    request_id = new_request_id()
    record = _RequestRecord(request_id, _ws_client(ws), relay_gate.relay_identity(ws))
    cancellation = None
    generation_task = None
    receiver_task = None
    outbox = None

    await ws.accept()
    logger.debug("[%s] WebSocket connected client=%s", request_id, record.client_addr)

    async def reject(message: str, *, code: Optional[str] = None, busy: bool = False,
                     level: Optional[int] = None) -> None:
        record.reject(message, level)
        error = {"stage": "error", "message": message}
        if code is not None:
            error["code"] = code
        if busy:
            error["busy"] = True
        await ws.send_json(error)
        await ws.close()

    admitted = False
    upload_slot: Optional[str] = None

    def end_upload() -> None:
        nonlocal upload_slot
        if upload_slot is None:
            return
        state.uploading -= 1
        uploading_by[upload_slot] -= 1
        if not uploading_by[upload_slot]:
            del uploading_by[upload_slot]
        upload_slot = None

    try:
        if state.pending >= config.MAX_PENDING_CONNECTIONS:
            await reject("server busy: too many connections; retry later", busy=True)
            return
        state.pending += 1
        try:
            header = await asyncio.wait_for(ws.receive_text(), config.HEADER_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            await reject(f"no request header within {config.HEADER_TIMEOUT_SEC}s")
            return
        except KeyError:  # a binary frame
            await reject("expected a JSON request header before the file")
            return
        finally:
            state.pending -= 1
        record.raw_header = header
        req = _parse_text_message(header)
        record.header_valid = True
        # The relay passes the header on without the client's access token. A
        # client that connects directly may still send one in "auth": it is
        # taken out here, unread, so that no log or dump keeps it.
        if "auth" in req:
            req.pop("auth")
            record.raw_header = None  # Dropped even if re-serializing fails.
            record.raw_header = json.dumps(req)
        logger.debug("[%s] WebSocket generation request received", request_id)

        if not state.ready or state.pool is None or state.cpu_pool is None:
            await reject("model still loading")
            return

        filename = _request_filename(req)
        record.filename = filename
        if req.get("use_skeleton"):
            await reject("use_skeleton is no longer supported; inputs are meshes and "
                         "the skeleton is always generated")
            return
        # Validated before the upload is received, so a bad request costs no upload.
        # Unknown fields (e.g. the sampling knobs older clients still send) are
        # ignored. A request without a seed gets one here, so it can be reported
        # with the result and the run reproduced.
        upload_encoding = req.get("upload_encoding")
        if upload_encoding not in (None, "gzip"):
            await reject('upload_encoding must be "gzip" or omitted')
            return
        params = _request_params(req).with_seed()
        record.params = params.model_dump()
        if upload_encoding:
            record.params["upload_encoding"] = upload_encoding
        if params.output not in config.OUTPUT_FORMATS:
            await reject(_unsupported_output_message(params.output))
            return
        if not params.skeleton_only and params.output not in _output_formats():
            await reject("procedural skinning is unavailable; request skeleton_only=true")
            return

        # Every admitted request holds its upload in this process until a
        # worker takes it, so their number is capped. Room is checked here,
        # but a slot is taken only once the upload has arrived: a slow upload
        # holds none.
        if state.admitted >= _admission_limit():
            await reject(f"server busy: {state.admitted} requests running or queued; retry later",
                         busy=True)
            return

        # The per-user guards, for a relayed user: the site has reserved the
        # cost; these keep one user from holding GPU time. A refusal ends the
        # request, and the relay releases its charge.
        record.operation = "rig"
        user_key = record.limit_key()
        if user_key is not None:
            wait = interruption_rate.retry_after(user_key)
            if wait > 0:
                await reject(f"{_ACCOUNT_MESSAGES['too_many_interruptions']} (in {math.ceil(wait)}s)",
                             code="too_many_interruptions")
                return
            if user_admitted.get(user_key, 0) >= config.USER_MAX_ADMITTED:
                await reject(_ACCOUNT_MESSAGES["too_many_requests"], code="too_many_requests")
                return
            user_admitted[user_key] = user_admitted.get(user_key, 0) + 1
            record.user_slot = user_key

        # Uploads are capped apart from the queue, in all and per uploader.
        uploader = user_key or f"addr:{_client_host(_ws_client(ws))}"
        if state.uploading >= config.MAX_UPLOADING:
            await reject("server busy: too many uploads in progress; retry later", busy=True)
            return
        if uploading_by.get(uploader, 0) >= config.USER_MAX_UPLOADING:
            if user_key is not None:
                await reject(_ACCOUNT_MESSAGES["too_many_requests"], code="too_many_requests")
            else:
                await reject("server busy: too many uploads from this client; retry later", busy=True)
            return
        state.uploading += 1
        uploading_by[uploader] = uploading_by.get(uploader, 0) + 1
        upload_slot = uploader

        try:
            file_data = await asyncio.wait_for(ws.receive_bytes(), config.UPLOAD_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            await reject(f"file not received within {config.UPLOAD_TIMEOUT_SEC}s")
            return
        except KeyError:  # a text frame
            await reject("invalid file: expected a binary message")
            return
        end_upload()
        if state.admitted >= _admission_limit():
            await reject(f"server busy: {state.admitted} requests running or queued; retry later",
                         busy=True)
            return
        state.admitted += 1
        admitted = True

        record.upload = file_data
        record.upload_bytes = len(file_data)
        logger.debug("[%s] file decoded bytes=%d filename=%r params=%s",
                    request_id, len(file_data), filename, params.model_dump())

        cancellation = CancellationToken()
        outbox = _WsOutbox(ws, cancellation)

        def send_progress(percent, stage, elapsed):
            record.trace.event(f"progress={percent}% stage={stage} elapsed={elapsed}s")
            outbox.post({"stage": "processing", "step": stage, "progress": percent,
                         "elapsed_sec": elapsed, "request_id": request_id})

        async def send_queue(phase, waited_sec, queue_ahead):
            outbox.post({"stage": "queued", "phase": phase, "queued": True,
                         "waited_sec": waited_sec, "queue_ahead": queue_ahead,
                         "request_id": request_id})

        # Whether this request is to wait for a worker: to parse it, or for
        # the GPU it will need next.
        queued = state.cpu_pool.would_queue() or state.pool.would_queue()
        logger.debug("[%s] queued=%s", request_id, queued)
        outbox.post({"stage": "queued", "queued": queued, "request_id": request_id})
        outbox.post({"stage": "processing", "progress": 0, "request_id": request_id})

        t0 = time.time()
        generation_task = asyncio.create_task(_generate(
            file_data, filename, params, request_id, send_progress,
            cancellation=cancellation, queue_callback=send_queue,
            priority=record.priority,
            on_worker_start=record.worker_started_now, upload_encoding=upload_encoding,
        ))
        del file_data
        receiver_task = asyncio.create_task(
            _watch_ws_cancellation(ws, cancellation, request_id))
        done, _ = await asyncio.wait((generation_task, receiver_task),
                                     return_when=asyncio.FIRST_COMPLETED)

        explicit_cancel = False
        if receiver_task in done:
            explicit_cancel = receiver_task.result()

        if cancellation.cancelled:
            try:
                await generation_task
            except GenerationCancelled:
                pass
            if explicit_cancel:
                await outbox.flush()
                await ws.send_json({"stage": "cancelled", "message": cancellation.reason,
                                    "request_id": request_id})
                await ws.close()
            record.status = "cancelled"
            record.error = cancellation.reason
            return

        receiver_task.cancel()
        with suppress(asyncio.CancelledError):
            await receiver_task

        results = await generation_task  # list of (payload, meta) tuples
        await outbox.flush()

        # Chunk boundaries are independent of sample boundaries.
        payloads = [payload for payload, _meta in results]
        frame = b"".join(payloads)
        done_message = {
            "stage": "done",
            "num_samples": len(payloads),
            "seed": params.seed,
            "elapsed_sec": round(time.time() - t0, 2),
            "progress": 100,
            "request_id": request_id,
            "format": "skeleton" if params.skeleton_only else params.output,
            "payload_size": len(frame),
            "payload_sizes": [len(payload) for payload in payloads],
        }
        if len(results) == 1 and "quality" in results[0][1]:
            done_message["quality"] = results[0][1]["quality"]
        chunk = RIG_RESULT_CHUNK_BYTES
        if params.output == "rig" and req.get("accept_result_chunks") is True and len(frame) > chunk:
            done_message["payload_chunks"] = (len(frame) + chunk - 1) // chunk
            await ws.send_json(done_message)
            for offset in range(0, len(frame), chunk):
                await ws.send_bytes(frame[offset:offset + chunk])
        else:
            await ws.send_json(done_message)
            await ws.send_bytes(frame)
        # Recorded before the close: the client closes as soon as it has the
        # frame, and a failing close does not undo a delivered result.
        record.delivered(len(payloads), len(frame))
        with suppress(Exception):
            await ws.close()

    except asyncio.CancelledError as e:
        record.fail(e)
        raise
    except (WebSocketDisconnect, GenerationCancelled) as e:
        record.fail(e)
    except Exception as e:
        record.fail(e)
        try:
            if outbox is not None:
                await outbox.flush()
            await ws.send_json({"stage": "error", "message": _client_error_message(e, request_id)})
            await ws.close()
        except Exception:
            pass
    finally:
        try:
            if receiver_task is not None and not receiver_task.done():
                receiver_task.cancel()
                with suppress(asyncio.CancelledError):
                    await receiver_task
            if generation_task is not None and not generation_task.done():
                if cancellation is not None:
                    cancellation.cancel("WebSocket handler stopped")
                with suppress(asyncio.CancelledError, GenerationCancelled, Exception):
                    await asyncio.shield(generation_task)
            if outbox is not None:
                await outbox.close()
        finally:
            end_upload()
            # After the generation ended: a cancelled job keeps its user's
            # concurrency slot until its worker has really stopped it.
            if admitted:
                state.admitted -= 1
            record.save()


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="SkinTokens / TokenRig inference server")
    parser.add_argument("--host", default=os.environ.get("SKINTOKENS_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("SKINTOKENS_PORT", "8087")))
    parser.add_argument("--model-ckpt", default=config.MODEL_CKPT)
    parser.add_argument("--hf-path", default=config.HF_PATH)
    parser.add_argument("--workers", type=int, default=config.WORKERS_PER_GPU,
                        help="GPU worker processes per GPU; SKINTOKENS_WORKERS")
    parser.add_argument("--batch-slots", type=int, default=config.BATCH_SLOTS,
                        choices=(0, 1, 2, 3, 4),
                        help="candidates per request (0: one candidate via "
                             "transformers); SKINTOKENS_BATCH_SLOTS")
    parser.add_argument("--cpu-workers", type=int, default=config.CPU_WORKERS,
                        help="CPU worker processes for parsing and export "
                             "(0 = twice the GPU workers); SKINTOKENS_CPU_WORKERS")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.cpu_workers < 0:
        parser.error("--cpu-workers must not be negative")
    config.MODEL_CKPT = args.model_ckpt
    config.HF_PATH = args.hf_path
    config.WORKERS_PER_GPU = args.workers
    config.CPU_WORKERS = args.cpu_workers
    config.BATCH_SLOTS = args.batch_slots

    import uvicorn

    class RequestNoiseFilter(logging.Filter):
        """Drops uvicorn's per-connection lines: each request logs one summary."""

        def filter(self, record: logging.LogRecord) -> bool:
            message = record.getMessage()
            # /health of any method: the docker healthcheck's GET, and the OPTIONS
            # preflights a cross-origin client (CORS) or proxy sends before it.
            return not ('/health ' in message
                        or message.startswith("WebSocket /ws/")
                        or message in ("connection open", "connection closed"))

    for name in ("uvicorn.access", "uvicorn.error"):
        logging.getLogger(name).addFilter(RequestNoiseFilter())

    log_config = uvicorn.config.LOGGING_CONFIG.copy()
    log_config["formatters"] = {
        name: {**formatter, "fmt": f"%(asctime)s.%(msecs)03d {formatter['fmt']}",
               "datefmt": LOG_DATE_FORMAT}
        for name, formatter in uvicorn.config.LOGGING_CONFIG["formatters"].items()
    }
    # One gateway process (uvicorn workers=1): the model workers are the pools'.
    # No per-message deflate: uploads and rigged GLBs are mostly float data that
    # barely compresses, and zlib-ing tens of MB (on the event loop, stalling
    # every other connection) cost ~2s per request on a 24 MB upload.
    uvicorn.run(app, host=args.host, port=args.port, workers=1,
                ws_ping_timeout=config.env_int("SKINTOKENS_WS_PING_TIMEOUT_SEC", 300, 1, 3600),
                ws_max_size=MAX_UPLOAD_BYTES + 64 * 1024, ws_per_message_deflate=False,
                log_config=log_config)


if __name__ == "__main__":
    main()
