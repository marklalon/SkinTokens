"""The CPU stages of a request, as the CPU worker processes run them.

A request runs in three stages on two pools of worker processes
(:mod:`src.server.pool`), so that while one request's rig is being sampled on
the GPU, the CPU stages of other requests run beside it:

1. ``prepare`` (here, a CPU worker): parse the upload, transform it and sample
   the point clouds the model is conditioned on.
2. ``infer`` (:mod:`src.server.pipeline`): generate skeleton candidates.
3. ``export`` (here): score, repair, optionally skin and export one rig.

What a stage hands to the next crosses the gateway as pickled bytes (see
:func:`pack`), which the gateway forwards without unpickling.

This module stays free of model imports (no ``src.model``, no CUDA): CPU
workers start with no GPU visible. Every stage runs under seeds derived from
the request's ``seed`` (:mod:`src.data.seeding`), so which process runs it
does not change the result.
"""
from __future__ import annotations

import dataclasses
import io
import logging
import pickle
import time
import zlib
from pathlib import Path
from typing import Any, Optional

from src.errors import GenerationError, InputError
from src.server import config
from src.server.config import GenParams
from src.server.worker import Cancellation, ServiceSpec

logger = logging.getLogger("skintokens.serve")

GROUP_PER_VERTEX = 4  # influences per vertex in the exported GLB


def pack(value: Any) -> bytes:
    """A stage's hand-off to the next stage, as the gateway forwards it."""
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def unpack(data: bytes) -> Any:
    """Only ever applied to :func:`pack` output of this server's own workers."""
    return pickle.loads(data)


class _State:
    transform = None
    candidate_count = config.candidate_count(config.BATCH_SLOTS)


state = _State()


@dataclasses.dataclass(frozen=True)
class Upload:
    """An uploaded file, kept in memory (never written to disk). ``name`` is
    chosen by the server (``input`` + the validated suffix); the client's
    filename is used for nothing."""
    data: bytes
    name: str


@dataclasses.dataclass
class InferInput:
    """Only the sampled point clouds cross the GPU worker boundary."""
    vertices: Any
    normals: Any
    cls: str


@dataclasses.dataclass
class Candidate:
    index: int
    joints: Any = None
    parents: Any = None
    joint_names: Any = None
    error: str | None = None


@dataclasses.dataclass
class Prediction:
    asset: Any
    skin: Any = None
    index: int = 0
    quality: dict | None = None
    chain_defect: bool = False
    binding_parts: tuple | None = None


def _predictions(candidates, mesh, cancellation, request_id, species=None):
    """Compare repaired candidates, retaining the same-batch export fallbacks."""
    from src.rig_package.skeleton.scoring import evaluate, finalize, rank, score_appendages
    from src.rig_package.skeleton.repair import finish_wings, repair
    from src.rig_package.skeleton import mounted, regions

    check = cancellation.raise_if_cancelled
    meta = getattr(mesh, "meta", None) or {}
    region = meta.get("region")
    layout = meta.get("mounted")
    assembled = {}
    if layout:
        full = [row for row in candidates if row.index == 0]
        for index, joints, parents, names, parts in mounted.assemble(layout, mesh, candidates, check):
            full.append(Candidate(index, joints, parents, names))
            assembled[index] = parts
        candidates = full
    if region:
        local = list(regions.donors(region, (c for c in candidates if c.index >= region.global_count)))
        candidates = [c for c in candidates if c.index < region.global_count]
    surface, ranked, excluded = rank(mesh, candidates, check, species=species)
    surface.region = region
    # Keep a fixed set of reference peers for every repair. Only the final
    # ranking depends on the repaired candidates and appendage evidence.
    # Mounted candidates have already been repaired on their own surfaces.
    # Keep the single connecting edge and the two local joint orders intact.
    repaired = []
    for original in ranked:
        if original.index in assembled:
            mount, rider = assembled[original.index]
            repaired.append((original, [*mount.edits, *rider.edits, "merge_rider"]))
        else:
            repaired.append(repair(surface, original, ranked, check))
    if region:
        for i, (original, edits) in enumerate(repaired.copy()):
            check()
            # Prune before branching into the base and grafted candidates.
            # delete_joints replaces the skeleton arrays on this copy.
            base = dataclasses.replace(original.asset)
            if regions.prune_overlap(region, base):
                edits = [*edits, "prune_overlapping_tail"]
                result = finalize(surface, evaluate(surface, original.index, base), ranked)
                repaired[i] = (result, edits)
            asset = regions.complete(region, base, local)
            if asset is not base:
                result = finalize(surface, evaluate(surface, original.index, asset), ranked)
                repaired.append((result, [*edits, "merge_regional_legs"]))
    check()
    score_appendages(surface, [result for result, _ in repaired])
    if region:
        for result, _ in repaired:
            result.parts["regional_legs"] = regions.coverage(region, result.asset)
            if result.parts["regional_legs"] < 4:
                result.warnings.append("incomplete_regional_coverage")
    repaired.sort(key=lambda pair: (pair[0].index not in assembled, pair[0].key))
    logger.debug("[%s] skeleton ranking=%s excluded=%s", request_id,
                 [(r.index, r.score, r.parts) for r, _ in repaired], excluded)
    for result, repairs in repaired:
        check()
        parts = assembled.get(result.index)
        asset = result.asset if parts else finish_wings(result.asset, surface, repairs)
        quality = result.quality(repairs)
        if parts:
            quality["regional_legs"] = len(layout.feet)
            quality["regional_wings"] = len(layout.tips)
        elif region:
            quality["regional_legs"] = result.parts["regional_legs"]
        logger.info("[%s] candidate=%d quality=%s", request_id, result.index, quality)
        yield Prediction(asset, index=result.index, quality=quality,
                         chain_defect=result.chain_defect > 0, binding_parts=parts), surface


def select_candidate(candidates: list[Candidate], mesh, *, species=None) -> Prediction:
    prediction, _ = next(_predictions(candidates, mesh, Cancellation(), "-", species))
    return prediction


def _load_input(source, limits):
    """Parse ``source`` (an :class:`Upload` or a file path) as a scene."""
    from src.rig_package.glb_io import load_scene
    if isinstance(source, Upload):
        return load_scene(source.data, limits=limits, name=source.name)
    return load_scene(source, limits=limits)


def prepare_inputs(source, params: GenParams, request_id: str,
                   cancellation: Cancellation, progress_callback=None):
    """Stage 1 (CPU): parse the input (an :class:`Upload`, or a file path) into
    a single model batch holding the configured number of point clouds, cloud
    ``i`` sampled under ``derive_seed(params.seed, i)``.

    Returns ``(InferInput, (scene, normalized mesh, body, static mask))`` on the CPU side,
    so export need not parse the file again.
    """
    from src.rig_package.glb_io import InputLimits

    cancellation.raise_if_cancelled()
    if progress_callback:
        progress_callback(5, "building dataset")

    scene = _load_input(source, InputLimits.from_env())
    path = source.name if isinstance(source, Upload) else str(source)
    return prepare_batch(scene, path, params.seed, state.transform, state.candidate_count,
                         cancellation, request_id)


def prepare_batch(scene, path, seed, transform, count, cancellation, request_id,
                  *, regional_only=False):
    """Shared by the server and the offline CLI's regional skeleton pass."""
    from src.data.seeding import sample_point_clouds, seeded_rng
    from src.rig_package.skeleton.regions import body_view
    from src.rig_package.skeleton import mounted
    from src.rig_package.info.asset import Asset
    from src.rig_package.parser.glb import GlbParser
    from .geometry import character_scene

    body, static = character_scene(scene, cancellation.raise_if_cancelled)
    # The model only sees normals at its sampled points (the export copies
    # the file's own). When the transform moves the vertices, normals are
    # not loaded and the sampler computes them at its points only.
    asset = GlbParser.asset_from_scene(body, include_normals=not transform.rebuilds_normals)
    # The class the model is conditioned on (the dataset key the dataloader
    # path used to derive it from).
    asset.cls = "articulation"
    asset.path = path
    cancellation.raise_if_cancelled()

    with seeded_rng(seed):
        transform.apply(asset=asset, sample=False)
    cancellation.raise_if_cancelled()

    # Keep the normalized geometry on CPU for alignment with the input scene.
    mesh = Asset.from_data(vertices=asset.vertices, faces=asset.faces,
                           cls=asset.cls, path=asset.path)
    layout = mounted.detect(asset) if count >= 3 else None
    view = body_view(mesh, (count + 1) // 2) if count >= 2 and not layout else None
    if regional_only and not (view or layout):
        return None
    mesh.meta = {}
    views = [(asset, count)]
    if layout:
        mesh.meta["mounted"] = layout
        (lower, _, _), (upper, _, _) = layout.views(mesh)
        views = [(asset, 1), (lower, 1), (upper, count - 2)]
    elif view:
        region, proxy = view
        mesh.meta["region"] = region
        views = [(asset, region.global_count), (proxy, count - region.global_count)]
    batches = []
    start = 0
    for source, size in views:
        cancellation.raise_if_cancelled()
        batches.append(sample_point_clouds(source, transform.sampler, seed, size,
                                          start_index=start, export_meta=mesh.meta if start == 0 else None))
        start += size
    vertices, normals = batches[0]
    if len(batches) > 1:
        import torch
        vertices, normals = (torch.cat(group) for group in zip(*batches))
        logger.info("[%s] regional inference views=%s", request_id, [n for _, n in views])
    infer_input = InferInput(vertices=vertices.numpy(), normals=normals.numpy(),
                             cls=asset.cls)
    return infer_input, (scene, mesh, body, static)


def finish_skin(asset, request_id: str, sample_idx: int, device: Optional[str] = None):
    """Collapse the predicted skeleton's near-parent joints and interpolate
    the skin, still at the sampled points, onto the mesh vertices.

    Returns a ``SparseSkin`` (each vertex's ``GROUP_PER_VERTEX`` heaviest
    influences), or ``None`` when the asset carries a dense skin already.
    ``device`` is a CUDA device to interpolate on, else CPU threads.
    """
    from src.rig_package.glb_io import SparseSkin
    from src.rig_package.skin_interp import interpolate_top_k

    # Merging a collapsed joint's skin into its ancestor commutes with the
    # (linear) interpolation onto the mesh, so with the skin still at the
    # sampled points, it is merged there, on far fewer rows.
    collapsed_joints = asset.collapse_near_parent_joints()
    if collapsed_joints:
        logger.debug("[%s] sample=%d collapsed near-parent skeleton joints: %s",
                     request_id, sample_idx, ", ".join(collapsed_joints))
    sampled_skin = (asset.sampled_vertex_groups or {}).get("skin")
    if asset.skin is not None or sampled_skin is None:
        return None
    ids, weights = interpolate_top_k(
        asset.vertices, asset.sampled_vertices, sampled_skin,
        top_k=GROUP_PER_VERTEX, device=device)
    return SparseSkin(ids, weights)


def _report_sample_progress(progress_callback, sample_count: int, sample_idx: int,
                            phase: str) -> None:
    """Map a per-sample export phase to a percentage in the 85–99 band."""
    if not progress_callback:
        return
    sample_progress_start = 85
    sample_progress_span = 14
    base = sample_progress_start + (sample_progress_span * sample_idx) // sample_count
    done = sample_progress_start + (sample_progress_span * (sample_idx + 1)) // sample_count
    mid = base + max(1, (done - base) // 2)
    sample_label = f"sample {sample_idx + 1}/{sample_count}"
    if phase == "start":
        if sample_idx > 0:
            return
        step = f"exporting {sample_label}"
        percent = base
    elif phase == "exported":
        step = f"exported {sample_label}"
        percent = min(mid, done - 1)
    elif phase == "complete":
        step = f"finished {sample_label}"
        percent = done
    else:
        raise ValueError(f"unknown sample progress phase: {phase}")
    progress_callback(percent, step)


def export_samples(preds: list, params: GenParams, request_id: str,
                   cancellation: Cancellation, progress_callback,
                   tmp_output_dir: Optional[Path] = None, scene=None,
                   source=None, body=None, static=None, auto_ground=None) -> list[bytes]:
    """Stage 3 (CPU): export each predicted asset in the ``params.output``
    format, a rig payload or a GLB (sample ``i`` under
    ``derive_seed(params.seed, i)``: the rig transfer subsamples points).
    Both come from the same :class:`SkinnedRig`, so the GLB a client rebuilds
    from a rig payload is the GLB this would have returned.

    Each of ``preds`` has an ``asset`` and, optionally, a ``skin`` (a
    :class:`Prediction` with skin already on the mesh vertices). For offline
    callers with sampled weights, the skin is finished here on CPU threads
    (:func:`finish_skin`).

    ``scene`` is the input already parsed by :func:`prepare_inputs`; without it
    ``source`` (an :class:`Upload` or a path, else the asset's own path) is
    parsed once here. ``tmp_output_dir`` is unused (results are built in memory)
    and kept for callers.
    """
    from src.data.seeding import derive_seed, seeded_rng
    from src.rig_package.glb_io import InputLimits, encode_rig_payload, write_skinned_glb
    from src.rig_package.parser.glb import skeleton_json, transfer_rig

    sample_count = max(len(preds), 1)
    outputs: list[bytes] = []
    if scene is None and preds:
        scene = _load_input(source or preds[0].asset.path, InputLimits.from_env())
    if body is None:
        body = scene

    for sample_idx, pred in enumerate(preds):
        cancellation.raise_if_cancelled()
        _report_sample_progress(progress_callback, sample_count, sample_idx, "start")

        candidate_index = getattr(pred, "index", sample_idx)
        asset = pred.asset
        assert asset is not None
        if params.skeleton_only:
            with seeded_rng(derive_seed(params.seed, candidate_index)):
                outputs.append(skeleton_json(asset, body, bool(auto_ground), ground_scene=scene))
            _report_sample_progress(progress_callback, sample_count, sample_idx, "exported")
            continue
        skin = getattr(pred, "skin", None)
        if skin is None:
            skin = finish_skin(asset, request_id, sample_idx)

        with seeded_rng(derive_seed(params.seed, candidate_index)):
            rig = transfer_rig(
                source_asset=asset,
                scene=body,
                skin=skin,
                group_per_vertex=GROUP_PER_VERTEX,
                # Shift the whole scene so its bottom sits at Z=0.
                auto_ground=auto_ground is not False,
            )
        if static is not None:
            from .geometry import restore_static
            rig = restore_static(rig, scene, static, auto_ground=auto_ground is not False)
        if params.output == "rig":
            outputs.append(encode_rig_payload(scene, rig))
        else:
            out = io.BytesIO()  # the GLB is built in memory
            write_skinned_glb(scene, out, rig)
            outputs.append(out.getvalue())
        del rig
        cancellation.raise_if_cancelled()
        _report_sample_progress(progress_callback, sample_count, sample_idx, "exported")

    return outputs


class ProgressReporter:
    """Per-stage progress/timing; checks for cancellation at every report."""

    LOG_SKIPPED_PREFIXES = ("model sampling", "decoding joints")

    def __init__(self, request_id: str, cancellation: Cancellation, send=None):
        self.request_id = request_id
        self.cancellation = cancellation
        self.send = send
        self.started_at = time.monotonic()
        self.last_logged_at = self.started_at

    def report(self, percent: int, stage: str) -> None:
        self.cancellation.raise_if_cancelled()
        now = time.monotonic()
        elapsed = round(now - self.started_at, 2)
        if not stage.startswith(self.LOG_SKIPPED_PREFIXES):
            logger.debug("[%s] progress=%d%% stage=%s elapsed=%.2fs delta=%.2fs",
                        self.request_id, percent, stage, elapsed, now - self.last_logged_at)
            self.last_logged_at = now
        if self.send is not None:
            # elapsed_sec is this stage's; the gateway reports the request's own.
            self.send({"progress": percent, "step": stage, "elapsed_sec": elapsed})
        self.cancellation.raise_if_cancelled()


# Stage functions the CPU worker calls; tests replace them.
STAGES = {"prepare": prepare_inputs, "export": export_samples}


# --------------------------------------------------------------------------- #
# CPU worker service
# --------------------------------------------------------------------------- #
def load(options: Optional[dict] = None) -> dict:
    """Set up a CPU worker (its ``load``): the model's input transform, from
    the config a GPU worker reported, and no model."""
    import torch
    from src.data.transform import Transform
    from src.rig_package.skeleton.geometry import distance_kernel
    from src.rig_package.skinning.kernels import kernels

    options = options or {}
    threads = options.get("cpu_threads")
    if threads:
        torch.set_num_threads(int(threads))
    state.candidate_count = options.get("candidate_count", config.candidate_count(config.BATCH_SLOTS))
    state.transform = Transform.parse(**options["predict_transform"])
    distance_kernel()
    kernels()
    return {"stages": sorted(STAGES), "output_formats": [*config.OUTPUT_FORMATS, "skeleton"]}


def _decode_gzip(data: bytes) -> bytes:
    """Limit expansion during inflate and require one complete, CRC-checked member."""
    decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    try:
        raw = decoder.decompress(data, config.MAX_UPLOAD_BYTES + 1)
    except zlib.error:
        raise InputError("Invalid gzip upload") from None
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise InputError("Decompressed upload exceeds the file size limit")
    if not decoder.eof or decoder.unused_data:
        raise InputError("Expected one complete gzip upload")
    return raw


def run_job(params: dict, payload: Any, cancellation: Cancellation, progress=None):
    """One CPU stage of a request (a CPU worker's ``run``).

    *params* holds the :class:`GenParams` fields plus ``stage``,
    ``request_id`` and, for ``prepare``, ``suffix`` (the upload's validated
    file extension).

    ``prepare``: *payload* is the upload; returns ``{"infer": bytes,
    "export": bytes}``, the packed hand-offs to the GPU and export stages.
    ``export``: *payload* is ``(export hand-off, packed predictions)``;
    returns one (payload, metadata) pair in a list.
    """
    params = dict(params)
    stage = params.pop("stage")
    request_id = params.pop("request_id", "-")
    suffix = params.pop("suffix", None)
    upload_encoding = params.pop("upload_encoding", None)
    gen = GenParams(**params)
    if gen.seed is None:
        raise ValueError("the gateway sends every stage a seed")
    reporter = ProgressReporter(request_id, cancellation, progress)

    if stage == "prepare":
        # Parsed straight from memory. The client's filename is used for
        # nothing: only its (validated) suffix, which tells GLB from glTF.
        if upload_encoding == "gzip":
            payload = _decode_gzip(payload)
        source = Upload(payload, f"input{suffix}")
        del payload
        infer_input, context = STAGES["prepare"](source, gen, request_id, cancellation,
                                                 reporter.report)
        return {"infer": pack(infer_input), "export": pack(context)}
    if stage == "export":
        context, preds_data = payload
        del payload
        return [export_best(unpack(context), unpack(preds_data), gen, reporter)]
    raise ValueError(f"unknown CPU stage {stage!r}")


def export_best(context, candidates, gen, reporter, *, auto_ground=None):
    """Try same-batch fallbacks. A local crop alone is never exportable."""
    reporter.report(85, "scoring skeletons")
    if gen.skeleton_only:
        return _export_candidates(context, candidates, gen, reporter, auto_ground, None)
    from src.rig_package import skinning
    with skinning.shared_topology():
        return _export_candidates(context, candidates, gen, reporter, auto_ground, skinning)


def _export_candidates(context, candidates, gen, reporter, auto_ground, skinning):
    request_id, cancellation = reporter.request_id, reporter.cancellation
    scene, mesh, body, static = context
    fallback = None
    for prediction, surface in _predictions(candidates, mesh, cancellation, request_id, gen.species):
        complete = (prediction.binding_parts is not None
                    or prediction.quality.get("regional_legs") == 4) and not prediction.chain_defect
        if fallback and not complete:
            break
        try:
            if static is not None:
                prediction.quality["static_vertices"] = int(static.sum())
            if not gen.skeleton_only:
                import numpy as np

                if not fallback:
                    reporter.report(85, "computing skin weights")
                ends = np.cumsum([part.vertex_count for part in body.instances])
                if prediction.binding_parts:
                    prediction.skin, stats = skinning.bind_mounted(
                        prediction.asset, mesh.meta["mounted"].rider, prediction.binding_parts,
                        ends, cancellation.raise_if_cancelled)
                else:
                    prediction.skin, stats = skinning.bind(
                        prediction.asset, surface, ends, cancellation.raise_if_cancelled)
                skinning.quality.attach(prediction.quality, stats)
                logger.info("[%s] candidate=%d skin=%s", request_id, prediction.index, stats)
                if fallback and stats["stretch_p99"] >= fallback[1]["quality"]["skin"]["stretch_p99"]:
                    continue
            output, = STAGES["export"]([prediction], gen, request_id, cancellation,
                                       None if fallback else reporter.report,
                                       scene=scene, body=body, static=static,
                                       auto_ground=auto_ground)
        except GenerationError as exc:
            logger.warning("[%s] candidate=%d export failed: %s", request_id, prediction.index, exc)
            continue
        fallback = output, {"quality": prediction.quality}
        # For severe stretch, compare the other complete rig already decoded
        # in this batch. Never trade a missing leg for a lower stretch score.
        if gen.skeleton_only or not complete or stats["stretch_p99"] <= 1.5:
            break
    if fallback:
        reporter.report(100, "complete")
        return fallback
    if gen.skeleton_only:
        raise GenerationError("no exportable skeleton candidates")
    raise GenerationError("no candidate produced an exportable skinned rig")


SERVICE = ServiceSpec("skintokens-cpu", load, run_job)
