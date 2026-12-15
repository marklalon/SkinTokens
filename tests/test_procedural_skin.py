"""CPU skinning, including the upload and export contracts. No checkpoint needed."""
import io
import json

import numpy as np
import pytest

from src.errors import GenerationError, InputError
from src.rig_package import skinning
from src.rig_package.glb_io import Builder, InputLimits, build_glb, decode_rig_payload, load_scene
from src.rig_package.info.asset import Asset
from src.rig_package.parser.glb import GlbParser
from src.rig_package.skeleton.geometry import Surface
from src.rig_package.skinning import diffusion, quality
from src.rig_package.skinning.mesh import build_mesh
from src.server import stages
from src.server.stages import Candidate, pack
from src.server.worker import Cancellation, GenerationCancelled


def check():
    pass


def strip(n=12, joints=3):
    x, y = np.meshgrid(np.linspace(-1, 1, n), [-.06, .06])
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(2 * n)))
    i = np.arange(n - 1)
    faces = np.stack([i, i + 1, i + n, i + n, i + 1, i + n + 1], axis=1).reshape(-1, 3)
    heads = np.column_stack((np.linspace(-.9, .8, joints), np.zeros(joints), np.full(joints, .06)))
    return Asset.from_data(vertices=points.astype(np.float32), faces=faces, joints=heads,
                           parents=np.arange(joints) - 1, joint_names=[str(i) for i in range(joints)])


def upload(mode=4):
    b = Builder()
    quad = np.array([[-1, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    prim = {"attributes": {"POSITION": b.accessor(quad, "VEC3", bounds=True)}, "mode": mode}
    if mode == 4:
        prim["indices"] = b.accessor(np.array([0, 1, 2, 0, 2, 3]), "SCALAR", component=5125)
    b.data.update(meshes=[{"primitives": [prim]}], nodes=[{"mesh": 0}, {"mesh": 0,
                  "translation": [0, 0, 1]}], scenes=[{"nodes": [0, 1]}])
    out = io.BytesIO()
    b.write(out)
    return out.getvalue()


def context(scene, count=1):
    mesh = GlbParser.asset_from_scene(scene, include_normals=False)
    a = strip()
    candidates = [Candidate(i, a.joints, a.parents, a.joint_names) for i in range(count)]
    return pack((scene, mesh)), pack(candidates)


def export(data, **params):
    (payload, meta), = stages.run_job(dict(stage="export", seed=42, **params), data, Cancellation())
    json.dumps(meta, allow_nan=False)
    return payload, meta["quality"]


@pytest.mark.parametrize("mode", [4, 5, 6])
@pytest.mark.parametrize("key,limit,kind", [
    ("SKINTOKENS_INPUT_MAX_VERTICES", 8, "vertex"),
    ("SKINTOKENS_INPUT_MAX_FACES", 4, "triangle"),
])
def test_instance_totals_at_limit_and_one_over(monkeypatch, key, limit, kind, mode):
    source = upload(mode)
    monkeypatch.setenv(key, str(limit))
    scene = load_scene(source, limits=InputLimits.from_env())
    data = context(scene)
    payload, info = export(data)
    glb, again = export(data, output="glb")
    assert info == again and "skin" in info
    assert glb == build_glb(source, payload)
    rig = decode_rig_payload(payload).rig
    assert rig.weights.shape == (8, 4) and rig.weights.dtype == np.uint16
    assert (rig.weights.sum(1) == 65535).all()
    assert rig.ids.max() < len(rig.parents)
    assert load_scene(glb).vertex_count == 8

    monkeypatch.setenv(key, str(limit - 1))
    with pytest.raises(InputError, match=f"{kind} count exceeds the limit: {limit} > {limit - 1}"):
        stages.run_job(dict(seed=42, stage="prepare", suffix=".glb"), source, Cancellation())


def test_only_opposite_boundary_edges_within_one_instance_weld():
    asset = strip(2)
    # Explode a quad into two triangles, a lone point contact, and a zero-area face.
    points = asset.vertices[asset.faces].reshape(-1, 3)
    asset.vertices = np.vstack([points, points[0], points[0] - [1, 0, 0], points[0] - [0, 1, 0]])
    asset.faces = np.vstack([np.arange(9).reshape(3, 3), [0, 0, 1]])
    mesh = build_mesh(asset, [9], check)
    assert len(mesh.faces) == 3 and len(mesh.vertices) == 7
    nodes = mesh.original_to_node
    assert nodes[1] == nodes[4] and nodes[2] == nodes[3] and nodes[0] != nodes[6]
    np.testing.assert_allclose(mesh.vertices[nodes], asset.vertices)
    assert len(build_mesh(asset, [3, 9], check).vertices) == 9
    skin, _ = skinning.bind(asset, Surface(asset), [9], check)
    np.testing.assert_array_equal(skin.weights[[1, 2]], skin.weights[[4, 3]])
    np.testing.assert_array_equal(skin.ids[[1, 2]], skin.ids[[4, 3]])
    skin.weights[1] = 0
    with pytest.raises(GenerationError):
        quality.validate(skin, mesh, asset.J)


@pytest.mark.parametrize("proxy", [False, True])
def test_parent_segments_leaf_extension_and_batched_top_four(monkeypatch, proxy):
    asset = strip(100, 18)
    if proxy:
        monkeypatch.setattr(diffusion, "_FACTOR_BYTES", 100_000)
    skin, stats = skinning.bind(asset, Surface(asset), [asset.N], check)
    assert stats["proxy_components"] == int(proxy)
    assert stats["fallback_ratio"] == 0
    assert skin.ids[0, 0] == 0 and skin.ids[99, 0] == 17
    assert np.all(np.diff(skin.weights, axis=1) <= 0)
    assert np.all(skin.weights >= 0) and np.isfinite(skin.weights).all()
    np.testing.assert_allclose(skin.weights.sum(1), 1, atol=1e-6)
    assert (skin.weights[:, 1] > .1).any()
    assert (skin.ids < asset.J).all() and (skin.ids >= 0).all()
    assert stats["tested_branches"] > 0 and stats["stretch_p99"] >= 1


def test_no_source_component_interpolates_body_and_far_vertex_binds_locally(monkeypatch):
    asset = strip()
    # An unheated triangle over the middle of the body and an unused far vertex.
    n = asset.N
    asset.vertices = np.vstack([asset.vertices, [[-.06, 0, -.01], [-.05, 0, -.01],
                                                [-.05, .01, -.01], [1, 0, -.6]]])
    asset.faces = np.vstack([asset.faces, [n, n + 1, n + 2]])
    source = skinning.sources

    def unheated(*args):
        owners, distance, heat, reach = source(*args)
        heat[n:] = 0
        return owners, distance, heat, reach

    monkeypatch.setattr(skinning, "sources", unheated)
    skin, stats = skinning.bind(asset, Surface(asset), None, check)
    assert stats["fallback_ratio"] == 4 / asset.N
    assert skin.weights[n, 1] > 0
    np.testing.assert_allclose(skin.weights[n], skin.weights[n + 1])
    assert skin.ids[-1, 0] == 2 and skin.weights[-1, 0] == 1


def test_failed_factorization_is_visible_and_never_silently_binds_to_root(monkeypatch):
    def singular(*args, **kwargs):
        raise RuntimeError("singular matrix")

    monkeypatch.setattr(diffusion, "splu", singular)
    asset = strip()
    skin, stats = skinning.bind(asset, Surface(asset), None, check)
    assert stats["failed_blocks"] == 1 and stats["fallback_ratio"] == 1
    assert set(skin.ids[:, 0]) == {0, 1, 2}
    info = dict(score=85, confidence="high", warnings=[])
    quality.attach(info, stats)
    assert info["confidence"] == "low" and "review_skin" in info["warnings"]


def test_cancellation_between_joint_groups(monkeypatch):
    asset = strip(100, 18)
    cancellation = Cancellation()
    retain = diffusion._retain
    groups = []

    def cancel_after_group(*args):
        retain(*args)
        groups.append(args[2])
        cancellation.cancel()

    monkeypatch.setattr(diffusion, "_retain", cancel_after_group)
    with pytest.raises(GenerationCancelled):
        skinning.bind(asset, Surface(asset), None, cancellation.raise_if_cancelled)
    assert len(groups) == 1


def test_diffusion_matches_dense_reference_with_unheated_vertices():
    asset = strip(6)
    mesh = build_mesh(asset, None, check)
    owners = np.arange(asset.N) % 3
    heat = np.linspace(0, 1, asset.N)
    heat[::2] = 0
    skin, _, proxies, failed = diffusion.diffuse(mesh, owners, heat, check)
    assert proxies == failed == 0
    graph = diffusion.adjacency(mesh, check).toarray().astype(float)
    reference = np.linalg.solve(np.diag(graph.sum(1) + heat) - graph,
                                heat[:, None] * np.eye(3)[owners])
    dense = np.zeros_like(reference)
    np.add.at(dense, (np.arange(asset.N)[:, None], skin.ids), skin.weights)
    np.testing.assert_allclose(dense, reference, atol=1e-6)


def test_independent_branches_use_parent_pivots_and_outward_leaf_tips():
    tri = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    centers = np.array([[-.5, 0, 0], [-1, 0, 0], [.5, 0, 0], [1, 0, 0]])
    joints = np.array([[0, 0, .01], [-.2, 0, .01], [-.9, 0, .01],
                       [.2, 0, .01], [.9, 0, .01]])
    asset = Asset.from_data(vertices=(centers[:, None] + tri).reshape(-1, 3),
                            faces=np.arange(12).reshape(-1, 3), joints=joints,
                            parents=np.array([-1, 0, 1, 0, 3]), joint_names=list("abcde"))
    skin, stats = skinning.bind(asset, Surface(asset), None, check)
    np.testing.assert_array_equal(skin.ids[:, 0], np.repeat([1, 2, 3, 4], 3))
    assert stats["tested_branches"] == 2
    assert stats["cross_branch"] == stats["cross_component"] == stats["stretched_area"] == 0


def test_json_skips_skin_and_only_generation_errors_try_next_candidate(monkeypatch):
    data = context(load_scene(upload()), count=2)
    bind = skinning.bind
    calls = []

    def fail_once(*args):
        calls.append(1)
        if len(calls) == 1:
            raise GenerationError("invalid skin")
        return bind(*args)

    monkeypatch.setattr(skinning, "bind", fail_once)
    monkeypatch.setattr(stages, "finish_skin", lambda *a: pytest.fail("offline model skin"))
    payload, info = export(data, skeleton_only=True)
    assert json.loads(payload)["parents"] == [-1, 0, 1] and "skin" not in info and not calls
    payload, info = export(data)
    assert len(calls) == 2 and "skin" in info and decode_rig_payload(payload).vertex_count == 8

    def cancelled(*args):
        raise GenerationCancelled()

    monkeypatch.setattr(skinning, "bind", cancelled)
    with pytest.raises(GenerationCancelled):
        export(data)
