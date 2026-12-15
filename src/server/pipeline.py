"""One GPU worker serves one request at a time.

All candidate prompts are prefilled together. The CUDA decoder removes
finished rows, while transformers pads them. Both paths return token IDs
for independent skeleton decoding, without invoking the skin VAE.
"""
from __future__ import annotations

import os

os.environ.setdefault("XFORMERS_IGNORE_FLASH_VERSION_CHECK", "1")
import sys

# expandable_segments (less fragmentation, so a lower reserved peak) needs the
# CUDA VMM APIs, so it is enabled on native Linux only: Windows (WDDM) ignores
# it, and under WSL2 (/dev/dxg, e.g. Docker Desktop) recent torch fails every
# allocation with "CUDA driver error: unknown error".
if sys.platform.startswith("linux") and not os.path.exists("/dev/dxg"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import logging
import threading
import time
from typing import Optional

import numpy as np
import torch

from src.server import config
from src.server.config import GenParams
from src.errors import GenerationError
from src.server.stages import Candidate, InferInput, ProgressReporter, pack, unpack
from src.server.worker import Cancellation, GenerationCancelled, ServiceSpec

logger = logging.getLogger("skintokens.serve")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEVICE = os.environ.get("SKINTOKENS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

from src.model.attention import LLM_ATTN_IMPL as _DEFAULT_ATTN_IMPL
from src.model import decode_attention

# The fast decode path's attention: SDPA for prefill, a length-aware kernel for
# the single-token decode steps over the static cache (src/model/decode_attention.py).
# Registered with transformers in load(), before any generation.
_FAST_ATTN_IMPL = decode_attention.DECODE_ATTN_IMPL

__all__ = ["GenerationCancelled", "load", "run_job", "SERVICE"]


class _State:
    model = None
    decoder = None
    candidate_count = config.candidate_count(config.BATCH_SLOTS)
    release_pending = False


state = _State()

# Built lazily so a transformers build without CompileConfig disables fast decode
# gracefully rather than failing at import time.
_fast_decode_compile_config = None


def _set_llm_attention(model, impl: str) -> None:
    """Switch only the LLM transformer's attention backend.

    The mesh encoder and VAE call ``flash_attn_func`` directly (not via config),
    so they are unaffected; only Qwen3's config-dispatched attention changes.
    Flash-attention mis-masks the pre-allocated static cache (it attends over the
    unfilled slots), so the fast path runs ``_FAST_ATTN_IMPL``. No-op if already set.
    """
    cfg = getattr(model.transformer, "config", None)
    if cfg is not None and getattr(cfg, "_attn_implementation", None) == impl:
        return
    for module in model.transformer.modules():
        mcfg = getattr(module, "config", None)
        if mcfg is not None and hasattr(mcfg, "_attn_implementation"):
            mcfg._attn_implementation = impl


def _get_fast_decode_compile_config():
    """Return a cached CompileConfig for the configured fast-decode backend."""
    global _fast_decode_compile_config
    if _fast_decode_compile_config is None:
        from transformers import CompileConfig
        if config.FAST_DECODE_BACKEND == "inductor":
            # Inductor fuses pointwise ops; "reduce-overhead" layers CUDA graphs on
            # top. Requires Triton. fullgraph stays False because data-dependent ops
            # in the attention path introduce graph breaks.
            _fast_decode_compile_config = CompileConfig(
                backend="inductor", mode="reduce-overhead", fullgraph=False
            )
        else:
            # Triton-free CUDA-graph capture (no fusion), with the weights and KV
            # cache as static inputs rather than copied into the graph each step
            # (src/model/cudagraph_backend.py). The backend rejects the ``mode``
            # argument, so it must be left unset.
            from src.model import cudagraph_backend
            _fast_decode_compile_config = CompileConfig(
                backend=cudagraph_backend.register(), mode=None, fullgraph=False
            )
    return _fast_decode_compile_config


def run_startup_stage(label: str, operation):
    """Run a startup operation with start/end logs and an elapsed heartbeat."""
    started_at = time.monotonic()
    finished = threading.Event()
    logger.info("Startup stage started: %s", label)

    def heartbeat() -> None:
        while not finished.wait(config.STARTUP_HEARTBEAT_SEC):
            logger.info("Startup stage in progress: %s elapsed=%.2fs",
                        label, time.monotonic() - started_at)

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        result = operation()
    except Exception:
        logger.exception("Startup stage failed: %s elapsed=%.2fs",
                         label, time.monotonic() - started_at)
        raise
    finally:
        finished.set()
        heartbeat_thread.join()
    logger.info("Startup stage completed: %s elapsed=%.2fs",
                label, time.monotonic() - started_at)
    return result


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _prewarm_fast_decode() -> None:
    """Trigger the fast-decode compile + CUDA-graph capture on a synthetic input.

    The transformer's prefill/decode graph shapes are independent of the input
    geometry (the mesh encoder emits a fixed number of condition tokens and the
    no-skeleton prompt is just ``[bos, cls]``), so a random point cloud warms the
    exact graphs real requests will replay. Must run on the thread that later
    serves requests (the worker's main thread) so the graph is captured there.
    Uses the real ``MAX_NEW_TOKENS`` so the static-cache shape matches, but stops
    after a handful of tokens (the graph is captured within the first few steps)
    and skips VAE decode via ``only_ids`` since the truncated sequence isn't a rig.
    """
    model = state.model
    if model is None:
        return
    try:
        compile_config = _get_fast_decode_compile_config()
    except Exception as exc:
        logger.warning("Fast decode prewarm skipped (CompileConfig unavailable): %s", exc)
        return

    from transformers import StoppingCriteria, StoppingCriteriaList

    class _StopAfter(StoppingCriteria):
        def __init__(self, k: int) -> None:
            self.k = k

        def __call__(self, input_ids, scores, **kwargs):
            done = bool(input_ids.shape[1] >= self.k)
            return torch.full(
                (input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device
            )

    _set_llm_attention(model, _FAST_ATTN_IMPL)
    device = model.device
    n_pts = 8192
    vertices = torch.rand(state.candidate_count, n_pts, 3, device=device) * 2.0 - 1.0
    normals = torch.nn.functional.normalize(torch.randn_like(vertices), dim=-1)
    batch = {
        "vertices": vertices.unsqueeze(0),
        "normals": normals.unsqueeze(0),
        "cls": ["prewarm"],
        "generate_kwargs": dict(
            max_new_tokens=config.MAX_NEW_TOKENS,
            use_cache=True,
            only_ids=True,
            cache_implementation="static",
            compile_config=compile_config,
            stopping_criteria=StoppingCriteriaList([_StopAfter(32)]),
        ),
    }
    # Two passes: the first pays the compile cost, the second confirms the graph
    # is captured and replayable on this thread.
    for _ in range(2):
        with torch.inference_mode():
            model.predict_step(batch, make_asset=False, skeleton_only=True, progress_callback=None)


def load(options: Optional[dict] = None) -> dict:
    """Load the model pipeline into this process (a worker's ``load``)."""
    from src.server.spec import get_model

    options = options or {}
    model_ckpt = options.get("model_ckpt") or config.MODEL_CKPT
    hf_path = options.get("hf_path") or config.HF_PATH
    threads = options.get("cpu_threads")
    if threads:
        torch.set_num_threads(int(threads))
    decode_attention.register()
    if config.DETERMINISTIC:
        from src.data.seeding import enable_deterministic_kernels
        enable_deterministic_kernels()
    logger.info("deterministic kernels: %s", config.DETERMINISTIC)
    # generate() checks for its end one step late instead of syncing every token.
    from src.model.grammar import enable_cuda_deferred_stop
    logger.info("deferred stop check on CUDA: %s", enable_cuda_deferred_stop())

    state.model = run_startup_stage(
        f"loading model from {model_ckpt}",
        lambda: get_model(model_ckpt, hf_path=hf_path, device=DEVICE, skeleton_only=True),
    )
    logger.info("Pipeline ready (fully resident in VRAM)")

    # Captured on this (the serving) thread, so the first real request doesn't
    # pay the one-time compile cost.
    slots = int(options.get("batch_slots", config.BATCH_SLOTS))
    state.candidate_count = config.candidate_count(slots)
    state.decoder = run_startup_stage("capturing the batched decoder",
                                      lambda: _build_decoder(slots))
    if state.decoder is None and config.FAST_DECODE and DEVICE.startswith("cuda"):
        run_startup_stage("prewarming fast decode", _prewarm_fast_decode)

    # Only CPU workers need to construct the input transform.
    info = {"model_ckpt": model_ckpt, "device": DEVICE, "candidate_count": state.candidate_count,
            "predict_transform": state.model.transform_config["predict_transform"]}
    if state.decoder is not None:
        info["kv_cache_mb"] = round(state.decoder.kv_cache_bytes() / 2**20)
    if torch.cuda.is_available() and DEVICE.startswith("cuda"):
        info["vram_reserved_mb"] = round(torch.cuda.memory_reserved() / 2**20)
    return info


def _build_decoder(slots: int):
    """Capture the custom CUDA decoder when available."""
    from src.model import grammar
    from src.model.batch_decode import BatchDecoder

    model = state.model
    if slots < 1:
        logger.info("custom decoder off (SKINTOKENS_BATCH_SLOTS=0)")
        return None
    if not (config.FAST_DECODE and DEVICE.startswith("cuda") and torch.cuda.is_available()):
        logger.info("custom decoder off: needs fast decode on CUDA")
        return None
    if not (grammar.gpu_grammar_enabled() and grammar.supports(model.tokenizer)):
        logger.info("custom decoder off: needs the GPU grammar")
        return None
    _set_llm_attention(model, _FAST_ATTN_IMPL)
    # The prompt's length does not depend on the geometry (the mesh encoder
    # emits a fixed number of condition tokens), so a random cloud sizes it.
    n_pts = 8192
    vertices = torch.rand(slots, n_pts, 3, device=model.device) * 2.0 - 1.0
    normals = torch.nn.functional.normalize(torch.randn_like(vertices), dim=-1)
    prompts = model.prepare_prompts(vertices, normals, cls="prewarm", skeleton_only=True)
    # "inductor" fuses the step's pointwise ops
    # (Triton needed), "cudagraphs" captures them as they are.
    compile_step = config.FAST_DECODE_BACKEND == "inductor" and decode_attention._has_triton()
    decoder = BatchDecoder(model, slots, config.MAX_NEW_TOKENS,
                           prompt_length=prompts[0]["inputs_embeds"].shape[0],
                           compile_step=compile_step)
    decoder.capture(fuse_skeleton=config.FUSE_SKELETON)
    _start_batch(decoder, prompts)
    for _ in range(16):
        decoder.step()
    decoder.reset()
    torch.cuda.synchronize()
    logger.info("custom decoder: %d slots, buckets %s, KV cache %.0f MiB, step %s",
                decoder.slots, decoder.buckets, decoder.kv_cache_bytes() / 2**20,
                "compiled (inductor)" if compile_step else "eager")
    return decoder


# --------------------------------------------------------------------------- #
# Stage
# --------------------------------------------------------------------------- #
def _start_batch(decoder, prompts):
    decoder.insert_batch(range(len(prompts)),
                         torch.stack([prompt["inputs_embeds"] for prompt in prompts]),
                         [prompt["start_tokens"] for prompt in prompts],
                         skeleton_only=True)


def _decode_batch(vertices, normals, cls, reporter):
    decoder = state.decoder
    prompts = state.model.prepare_prompts(vertices, normals, cls, skeleton_only=True)
    count = len(prompts)
    if count != state.candidate_count:
        raise RuntimeError("unexpected number of candidate prompts")
    ids = [None] * count
    steps = 0
    percent = 10
    try:
        reporter.cancellation.raise_if_cancelled()
        _start_batch(decoder, prompts)
        while decoder.active:
            reporter.cancellation.raise_if_cancelled()
            for row in decoder.step():
                ids[row.key] = np.concatenate((prompts[row.key]["start_tokens"],
                                               row.generated_ids.numpy()))
            steps += 1
            if steps % 16 == 0:
                done = count - decoder.active
                fraction = min(steps / min(config.MAX_NEW_TOKENS, 512), 1)
                value = 10 + int(63 * (done + decoder.active * fraction) / count)
                if value > percent:
                    percent = value
                    reporter.report(percent, f"model sampling ({done}/{count} candidates finished)")
    finally:
        decoder.reset()
    return ids


def _decode_transformers(vertices, normals, cls, reporter):
    """Generate IDs together so a malformed row cannot abort its siblings."""
    from transformers import StoppingCriteriaList

    def check_cancel(input_ids, scores, **kwargs):
        reporter.cancellation.raise_if_cancelled()
        return False

    kwargs = dict(max_new_tokens=config.MAX_NEW_TOKENS, use_cache=True,
                  stopping_criteria=StoppingCriteriaList([check_cancel]))
    if config.FAST_DECODE and DEVICE.startswith("cuda"):
        try:
            compile_config = _get_fast_decode_compile_config()
        except Exception:
            logger.warning("Fast decode unavailable, using dynamic cache", exc_info=True)
            _set_llm_attention(state.model, _DEFAULT_ATTN_IMPL)
        else:
            _set_llm_attention(state.model, _FAST_ATTN_IMPL)
            kwargs.update(cache_implementation="static", compile_config=compile_config)
    rows = state.model.generate(vertices, normals, cls=cls, skeleton_only=True,
                                only_ids=True, progress_callback=reporter.report, **kwargs)
    return [row.output_ids.cpu().numpy() for row in rows]


def _candidate(index, ids):
    """TokenizerPart emits a root first, then each parent before its children."""
    try:
        result = state.model.detokenize_skeleton(ids)
        if result is None:
            raise GenerationError("undecodable skeleton")
        joints = np.asarray(result.joints)
        parents = np.asarray(result.parents)
        n = len(parents)
        if (n < 2 or joints.shape != (n, 3) or not np.isfinite(joints).all()
                or not np.any(joints != joints[0]) or len(result.joint_names) != n):
            raise GenerationError("invalid skeleton joints")
        if (parents.shape != (n,) or parents.dtype.kind not in "iu" or parents[0] != -1
                or (parents[1:] < 0).any() or (parents[1:] >= np.arange(1, n)).any()):
            raise GenerationError("invalid skeleton hierarchy")
        return Candidate(index, joints, parents, result.joint_names)
    except (GenerationError, ValueError, TypeError, LookupError, AssertionError) as exc:
        return Candidate(index, error=str(exc) or type(exc).__name__)


def release_memory() -> None:
    """Hand cached memory back after a request (a worker's ``idle`` hook).

    Runs once the reply has been sent, so it costs the next request nothing
    unless that one is already waiting.
    """
    if not state.release_pending:
        return
    state.release_pending = False
    if config.EMPTY_CACHE_AFTER_INFERENCE and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def run_job(params: dict, payload: bytes, cancellation: Cancellation, progress=None) -> bytes:
    """Generate exactly one batch and return its candidates in seed order."""
    from src.data.seeding import seeded_rng

    request_id = params.get("request_id", "-")
    gen = GenParams(**params)
    if gen.seed is None:
        raise ValueError("the gateway sends every stage a seed")
    reporter = ProgressReporter(request_id, cancellation, progress)
    reporter.report(10, "running inference")
    data: InferInput = unpack(payload)
    if len(data.vertices) != state.candidate_count or data.vertices.shape != data.normals.shape:
        raise ValueError("unexpected point cloud batch")
    state.release_pending = True
    decode = _decode_batch if state.decoder is not None else _decode_transformers
    with seeded_rng(gen.seed), torch.inference_mode():
        ids = decode(torch.from_numpy(data.vertices).to(state.model.device),
                     torch.from_numpy(data.normals).to(state.model.device), data.cls, reporter)
    reporter.report(75, "decoding skeletons")
    if len(ids) != state.candidate_count:
        raise RuntimeError("unexpected number of candidate rows")
    candidates = []
    for i, tokens in enumerate(ids):
        cancellation.raise_if_cancelled()
        candidate = _candidate(i, tokens)
        if candidate.error is not None:
            logger.warning("[%s] candidate=%d failed: %s", request_id, i, candidate.error)
        candidates.append(candidate)
    reporter.report(85, "inference done")
    return pack(candidates)


SERVICE = ServiceSpec("skintokens", load, run_job, release_memory)
