"""CPU skinning, including the upload and export contracts. No checkpoint needed."""
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.errors import GenerationError, InputError
from src.rig_package import skinning
from src.rig_package.glb_io import Builder, InputLimits, build_glb, decode_rig_payload, load_scene
from src.rig_package.info.asset import Asset
from src.rig_package.parser.glb import GlbParser
from src.rig_package.skeleton.geometry import Surface
from src.rig_package.skinning import binding, diffusion, quality
from src.rig_package.skinning.mesh import Components, build_mesh, match_layers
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
    return pack((scene, mesh, scene, None)), pack(candidates)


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


def test_single_shared_edge_welds_only_within_one_instance():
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
def test_continuous_cut_between_instances_has_identical_skin(monkeypatch, proxy):
    # Split a strip along its length. Each instance also has UV splits.
    asset = strip(40, 8)
    bottom = asset.vertices[asset.faces].reshape(-1, 3)
    top = bottom.copy()
    top[:, 1] += .12
    asset.vertices = np.vstack([bottom, top])
    asset.faces = np.arange(asset.N).reshape(-1, 3)
    ends = [len(bottom), asset.N]
    mesh = build_mesh(asset, ends, check)
    assert len(mesh.vertices) == 120
    if proxy:
        monkeypatch.setattr(diffusion, "_FACTOR_BYTES", 50_000)
    skin, stats = skinning.bind(asset, Surface(asset), ends, check)
    assert stats["proxy_components"] == int(proxy)
    _, first, pos = np.unique(asset.vertices, axis=0, return_index=True, return_inverse=True)
    np.testing.assert_array_equal(skin.ids, skin.ids[first[pos]])
    np.testing.assert_array_equal(skin.weights, skin.weights[first[pos]])


def test_cut_does_not_join_a_point_contact_or_back_to_back_copy():
    asset = strip(4)
    top = asset.vertices.copy()
    top[:, 1] += .12
    contact = np.array([top[1], top[1] + [0, 0, 1], top[1] + [.5, 0, 1]])
    asset.vertices = np.vstack([asset.vertices, top, contact])
    asset.faces = np.vstack([asset.faces, asset.faces + 8, [16, 17, 18]])
    nodes = build_mesh(asset, [8, 16, 19], check).original_to_node
    assert nodes[5] == nodes[9] and nodes[16] != nodes[9]
    asset.vertices = np.vstack([top, top])
    asset.faces = np.vstack([asset.faces[:6], asset.faces[:6, ::-1] + 8])
    assert len(build_mesh(asset, [8, 16], check).vertices) == 16


@pytest.mark.parametrize("ends", [None, [32], [16, 32], [24, 32], [8, 16, 24, 32]])
def test_material_cut_continues_through_four_face_junction(ends):
    # The middle line is shared by all four sheets, regardless of which
    # pairs the first pass through the per-material UV seams can see.
    asset = strip(4)
    seam = asset.vertices[:4]
    faces = asset.faces
    offsets = [[0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]]
    asset.vertices = np.vstack([np.vstack([seam, seam + delta]) for delta in offsets])
    asset.faces = np.vstack([faces, faces[:, ::-1] + 8, faces + 16, faces[:, ::-1] + 24])
    nodes = build_mesh(asset, ends, check).original_to_node.reshape(4, 8)
    assert np.all(nodes[:, :4] == nodes[0, :4])
    assert len(np.unique(nodes[:, 4:])) == 16


@pytest.mark.parametrize("ends", [None, [32], [16, 32], [24, 32], [8, 16, 24, 32]])
def test_folded_sheet_on_continuous_surface_survives_material_merge(ends):
    asset = strip(4)
    seam, faces = asset.vertices[:4], asset.faces
    offsets = [[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, .02, .5]]
    asset.vertices = np.vstack([np.vstack([seam, seam + delta]) for delta in offsets])
    asset.faces = np.vstack([faces, faces[:, ::-1] + 8, faces + 16, faces[:, ::-1] + 24])
    mesh = build_mesh(asset, ends, check)
    nodes = mesh.original_to_node.reshape(4, 8)
    assert np.all(nodes[:, :4] == nodes[0, :4])
    assert len(mesh.vertices) == 20


@pytest.mark.parametrize("shift,ends", [(0, [16, 24, 32]), (8, [8, 24, 32]), (16, [8, 16, 32])])
def test_ambiguous_four_face_contact_is_independent_of_instance_order(shift, ends):
    asset = strip(4)
    seam, faces = asset.vertices[:4], asset.faces
    offsets = [[0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]]
    vertices = np.vstack([np.vstack([seam, seam + delta]) for delta in offsets])
    asset.vertices = np.roll(vertices, shift, axis=0)
    faces = np.vstack([faces, faces + 8, faces[:, ::-1] + 16, faces[:, ::-1] + 24])
    asset.faces = (faces + shift) % 32
    assert len(build_mesh(asset, ends, check).vertices) == 32


@pytest.mark.parametrize("ends", [None, [10], [5, 10]])
def test_sharp_closed_rim_survives_material_merge(ends):
    asset = strip(4)
    rim = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
    asset.vertices = np.array([*rim, [0, 0, 0], *rim, [0, 0, .55]], np.float32)
    i = np.arange(4)
    faces = np.column_stack([i, (i + 1) % 4, np.full(4, 4)])
    asset.faces = np.vstack([faces, faces[:, ::-1] + 5])
    nodes = build_mesh(asset, ends, check).original_to_node
    np.testing.assert_array_equal(nodes[:4], nodes[5:9])
    assert nodes[4] != nodes[9]


@pytest.mark.parametrize("wall", [False, True])
def test_grazing_self_hit_rechecks_visibility_without_ignoring_other_faces(monkeypatch, wall):
    # The first ray runs along a triangle starting at vertex 1. A wall
    # can block it further along the path even if the first hit is spurious.
    x = .3 if wall else 1.2
    asset = Asset.from_data(vertices=np.array([[0, 1, 0], [0, 0, 0], [1, -1, 0],
                                               [x, -1, -1], [x, 1, -1], [x, 0, 1]]),
                            faces=np.array([[0, 0, 0], [0, 1, 2], [3, 4, 5]]),
                            joints=np.array([[.5, 0, 0], [1., 0, 0]]),
                            parents=np.array([-1, 0]), joint_names=["a", "b"])
    mesh = build_mesh(asset, None, check)
    surface = Surface(asset)
    cast = surface.cast_faces

    def grazing(points, directions):
        if len(points) == 2:
            # The other near-parallel hit belongs to an unrelated face.
            return np.full(2, .1), np.zeros(2), np.array([1, 2])
        assert len(points) == 1 and abs(points[0, 2]) > 0
        return cast(points, directions)

    monkeypatch.setattr(surface, "cast_faces", grazing)
    blocked = binding._blocked_sources(mesh, surface, 1, np.array([[1., 0, 0]] * 2), np.full(2, .5))
    np.testing.assert_array_equal(blocked, [wall, True])


def double_wall(gap=.004, connected=True):
    asset = strip(100)
    n = asset.N
    asset.vertices = np.vstack([asset.vertices, asset.vertices - [0, 0, gap]])
    # Include a degenerate face to exercise remapping from BVH to solver.
    asset.faces = np.vstack([[0, 0, 0], asset.faces, asset.faces[:, ::-1] + n])
    if connected:
        asset.faces = np.vstack([asset.faces, [0, 100, n], [n, 100, n + 100]])
    return asset


def test_thin_shell_diffuses_across_wall_even_far_from_rim():
    asset = double_wall()
    surface = Surface(asset)
    assert surface.thin_shell
    n = asset.N // 2
    mesh = build_mesh(asset, None, check)
    _, _, heat, _ = skinning.sources(asset, mesh, surface, check)
    assert not heat[n:].any()  # upper wall occludes every lower heat source
    skin, stats = skinning.bind(asset, surface, None, check)
    dense = np.zeros((asset.N, asset.J))
    np.add.at(dense, (np.arange(asset.N)[:, None], skin.ids), skin.weights)
    assert stats["fallback_ratio"] == 0
    assert dense[0, 0] > .9 and dense[99, 2] > .9
    np.testing.assert_allclose(dense[:n], dense[n:], atol=.05)


def test_wall_links_skip_disconnected_parts_and_thick_geometry():
    assert not Surface(double_wall(gap=.04)).thin_shell
    asset = double_wall(connected=False)
    surface = Surface(asset)
    assert surface.thin_shell
    mesh = build_mesh(asset, None, check)
    n = asset.N // 2
    graph = diffusion.adjacency(mesh, check)
    labels = np.repeat([0, 1], n)
    coupled = diffusion.couple_walls(mesh, graph, labels, surface, check)
    assert (coupled != graph).nnz == 0


@pytest.mark.parametrize("connected,gap", [(True, .035), (False, .035), (True, .12)])
def test_local_wall_recovery_requires_widespread_same_component_occlusion(connected, gap):
    asset = double_wall(gap=gap, connected=connected)
    surface = Surface(asset)
    assert not surface.thin_shell
    mesh = build_mesh(asset, None, check)
    graph = diffusion.adjacency(mesh, check)
    parts = Components(mesh, graph)
    n = asset.N // 2
    heat = np.ones(2 * n)
    heat[-5:] = 0
    assert diffusion.couple_walls(mesh, graph, parts.labels, surface, check,
                                  components=parts, heat=heat) is graph
    heat[n:] = 0
    coupled = diffusion.couple_walls(mesh, graph, parts.labels, surface, check,
                                     components=parts, heat=heat)
    if connected and gap == .035:
        assert parts.hollow.all()
        assert coupled[:n, n:].nnz > n // 2
        skin, _ = skinning.bind(asset, surface, None, check)
        assert skin.ids[-1, 0] == skin.ids[n - 1, 0] == 2
        assert skin.weights[-1, 0] == pytest.approx(skin.weights[n - 1, 0], abs=.05)
    else:
        assert not parts.hollow.any()
        assert coupled is graph


def test_split_fans_weld_only_along_an_existing_surface_path():
    # Three copies of the origin. The first two fans are connected away
    # from the pinched corner. The third is a separate touching triangle.
    asset = SimpleNamespace(vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0],
                                               [0, 2, 0], [-1, 1, 0], [0, 0, 0],
                                               [0, 0, 0], [0, 0, 1], [-1, 0, 1]]),
                            faces=np.array([[0, 1, 2], [2, 3, 4], [3, 4, 5], [6, 7, 8]]))
    nodes = build_mesh(asset, None, check).original_to_node
    assert nodes[0] == nodes[5] != nodes[6]


def test_cutoff_relaxation_preserves_projected_subtree_cap():
    parents = np.array([-1, 0, 0, 0, 2, 3])
    joints = np.array([[0, 0, 0], [0, 0, .3], [.2, 0, 0], [-.2, 0, 0],
                       [.2, 0, .2], [-.2, 0, .2]])
    limits = binding.BranchLimits(joints, parents, np.array([0, 0, 2, 3, 2, 3]),
                                  np.ones(3, bool), 0, 0., 1.)
    points = np.array([[.02, 0, .1], [.2, 0, .1], [.2, 0, .11]])
    values = np.array([[.5, .2, .2, 0, .1, 0], [.01, .01, .6, 0, .38, 0],
                       [.01, .01, .6, 0, .38, 0]])
    skin = diffusion._empty_skin(3)
    rows = np.arange(3)
    remaining = diffusion._solve_branches(lambda g: values[:, g], np.arange(6), points,
                                         rows, skin, limits, check)
    diffusion._retain(skin, rows, remaining, values[:, remaining], check)
    graph = diffusion.csr_matrix(np.ones((3, 3)) - np.eye(3))
    ids = skin.ids.copy()
    assert skin.weights[0, 2:].sum() == pytest.approx(.1)
    diffusion._smooth_cutoff(skin, graph, limits, points, check)
    np.testing.assert_array_equal(skin.ids, ids)
    np.testing.assert_allclose(skin.weights.sum(1), 1., atol=1e-6)
    assert skin.weights[0, 2:].sum() == pytest.approx(.1)
    assert skin.weights[0, 0] > .85  # Excess returns to the fork, not joint 1.


def test_cutoff_relaxation_returns_each_branch_to_its_own_fork_or_retained_trunk():
    graph = diffusion.csr_matrix([[0., 1.], [1., 0.]])
    limits = SimpleNamespace(eligible=np.ones(2, bool), branch=np.array([0, 0, 2, 3, 0]),
                             parents=np.array([-1, 0, 0, 1, 0]),
                             caps=lambda root, points, rows, check: .1 if root == 2 else .2)
    for trunk in (1, 4):
        skin = diffusion.SparseSkin(np.array([[trunk, 0, 3, 2], [2, 3, 0, trunk]]),
                                    np.array([[.4, .3, .2, .1], [.6, .4, 0., 0.]]))
        diffusion._smooth_cutoff(skin, graph, limits, None, check)
        np.testing.assert_allclose(skin.weights[0, 2:], [.2, .1])
        # Joint 0 receives branch 2. When joint 1 is absent, branch 3
        # returns to the strongest remaining trunk influence (joint 4).
        assert skin.weights[0, 1] > .49
        np.testing.assert_allclose(skin.weights.sum(1), 1.)


def test_cutoff_relaxation_keeps_rejected_branches_out_and_preserves_strong_tips():
    graph = diffusion.csr_matrix([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    skin = diffusion.SparseSkin(np.array([[0, 1, 2, 3], [0, 1, 2, 4], [4, 1, 2, 0]]),
                                np.array([[.6, .2, .1, .1], [.6, .2, .1, .1], [.94, .02, .02, .02]]))
    limits = SimpleNamespace(eligible=np.ones(3, bool), branch=np.arange(5),
                             parents=np.zeros(5, int), caps=lambda root, points, rows, check: 1.)
    ids = skin.ids.copy()
    diffusion._smooth_cutoff(skin, graph, limits, None, check)
    np.testing.assert_array_equal(skin.ids, ids)
    np.testing.assert_allclose(skin.weights.sum(1), 1.)
    np.testing.assert_allclose(skin.weights[2], [.94, .02, .02, .02])
    assert skin.weights[0, 3] < .01


@pytest.mark.parametrize("scale", [.1, 10.])
def test_repeated_body_layers_recover_central_chain_and_limit_paired_legs(scale):
    asset = strip(35, joints=13)
    n = asset.N
    # Only Y is a mirror plane. End vertices project beyond the inner
    # layer so a few extremities see heat even on the outermost surface.
    asset.vertices[:, 0] += .15 * (1 - asset.vertices[:, 0] ** 2)
    asset.vertices[:, 1] *= 2
    asset.vertices = np.vstack([asset.vertices * [1 + .003 * i, 1, 1] - [0, 0, .004 * i]
                                for i in range(4)])
    asset.faces = np.vstack([np.roll(asset.faces, i, axis=1) + n * i for i in range(4)])
    asset.joints[:5] = [[x, 0, .08] for x in np.linspace(-.75, .75, 5)]
    asset.joints[5:] = [[x * side, y, .08] for side in (-1, 1) for y in (-.12, .12)
                        for x in (.75, .99)]
    asset.parents[:] = [-1, 0, 1, 2, 3, 0, 5, 0, 7, 4, 9, 4, 11]
    asset.transform(np.diag([scale, scale, scale, 1.]))
    surface = Surface(asset)
    surface.axis = None
    mesh = build_mesh(asset, None, check)
    owners, _, heat, _ = skinning.sources(asset, mesh, surface, check)
    assert not surface.thin_shell and (heat[:n] > 0).mean() > .9
    assert not heat[n:][np.isin(owners[n:], [1, 2, 3])].any()
    skin, stats = skinning.bind(asset, surface, None, check)
    dense = np.zeros((asset.N, asset.J))
    np.add.at(dense, (np.arange(asset.N)[:, None], skin.ids), skin.weights)
    assert stats["fallback_ratio"] == 0
    assert (dense.reshape(4, n, -1)[:, :, 1:4].max(1) > .5).all()
    for root in (5, 7, 9, 11):
        influence = dense[:, root:root + 2].sum(1)
        side = asset.vertices[:, 1] * asset.joints[root, 1]
        assert not influence[side < 0].any()
        assert influence[side > 0].max() > .8


@pytest.mark.parametrize("case", ["copy", "opposite", "partial", "distant", "independent", "other_bone"])
def test_layer_recovery_requires_matching_faces_and_local_heat(case):
    asset = strip(40)
    n = asset.N
    outer = asset.vertices.copy()
    outer[:, 2] -= .03 if case == "distant" else .005
    if case == "partial":
        outer[outer[:, 0] > 0, 2] -= .03
    # Keep identical geometry while permuting the vertex and face order.
    faces = asset.faces[::-1, ::-1] if case == "opposite" else asset.faces[::-1]
    asset.faces = np.vstack([2 * n - 1 - faces, asset.faces])
    asset.vertices = np.vstack([asset.vertices, outer[::-1]])
    mesh = build_mesh(asset, None, check)
    components = Components(mesh, diffusion.adjacency(mesh, check))
    components.independent[1] = case == "independent"
    owners = np.zeros(2 * n, int)
    owners[n:] = int(case == "other_bone")
    owners[-1] = 1
    heat = np.r_[np.ones(n), np.zeros(n)]
    heat[1] = 0
    heat[n] = 1
    rows = match_layers(mesh, components, owners, heat, 2., check)
    if case == "copy":
        # No replacement of visible, differently owned or doubly hidden rows.
        np.testing.assert_array_equal(rows, np.arange(n + 1, 2 * n - 2))
    else:
        assert rows is None and not len(components.body_layers)


@pytest.mark.parametrize("scale", [.1, 1., 10.])
def test_variable_wall_thickness_shares_the_local_solution(scale):
    asset = double_wall()
    n = asset.N // 2
    # The wall widens from 0.3% to 0.8% of the extent along the strip.
    asset.vertices[n:, 2] = -.011 - .005 * asset.vertices[n:, 0]
    asset.transform(np.diag([scale, scale, scale, 1.]))
    surface = Surface(asset)
    assert surface.thin_shell
    skin, _ = skinning.bind(asset, surface, None, check)
    dense = np.zeros((asset.N, asset.J))
    np.add.at(dense, (np.arange(asset.N)[:, None], skin.ids), skin.weights)
    np.testing.assert_allclose(dense[:n], dense[n:], atol=.05)
    assert dense[n, 0] > .9 and dense[-1, 2] > .9


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_wall_spill_fades_only_paired_branches_and_preserves_strong_binding(axis):
    joints = np.zeros((5, 3))
    joints[:, axis] = [2, 2.2, 1.8, 2.3, 1.7]
    parents = np.array([-1, 0, 0, 1, 2])
    surface = SimpleNamespace(thin_shell=True, axis=axis, center=np.full(3, 2.), scale=2.)
    points = np.full((5, 3), 2.)
    points[:, axis] += [-.1, 0, .1, .3, -.1]
    skin = diffusion.SparseSkin(np.tile([0, 1, 3, 2], (5, 1)),
                                np.tile([.6, .2, .2, 0.], (5, 1)))
    skin.weights[-1] = [0, .6, .4, 0]
    binding.limit_wall_spill(skin, points, joints, parents, surface, check)
    branch = (skin.weights * np.isin(skin.ids, [1, 3])).sum(1)
    assert branch[0] == branch[1] == 0
    assert 0 < branch[2] < branch[3] == pytest.approx(.4)
    assert branch[-1] == pytest.approx(1.)
    np.testing.assert_allclose(skin.weights.sum(1), 1)
    assert np.all(skin.ids[skin.weights > 0] >= 0)
    # A descendant crossing the symmetry plane breaks the pairing.
    joints[3, axis] = 1.9
    assert not binding._mirrored_branches(joints, parents, surface).any()


@pytest.mark.parametrize("axis, scale", [(0, .1), (1, 1.), (2, 10.)])
def test_branch_projection_is_local_to_occluded_components(axis, scale):
    # Two pairs on different forks, with interleaved joint indices.
    def transform(points):
        return np.roll(np.array(points, float), axis, axis=1) * scale + 2

    joints = transform([[0, -.5, 0], [0, .5, 0],
                        [.2, -.5, 0], [-.2, .5, 0], [-.2, -.5, 0], [.2, .5, 0],
                        [.2, -.5, -.2], [-.2, .5, -.2], [-.2, -.5, -.2], [.2, .5, -.2]])
    asset = SimpleNamespace(joints=joints, parents=np.array([-1, 0, 0, 1, 0, 1, 2, 3, 4, 5]))
    surface = SimpleNamespace(axis=axis, center=np.full(3, 2.), scale=scale, thin_shell=False)
    points = transform([[0, 0, -.4], [.2, -.5, -.1], [.2, .5, -.1], [.05, -.5, -.1],
                        [0, -.5, -.3], [.2, -.5, -.1]])
    ids = np.array([[2, 3, 4, 5], [2, 6, 4, 5], [5, 9, 3, 2], [2, 6, 0, 1],
                    [2, 6, 0, 1], [2, 6, 4, 5]])
    weights = np.array([[.25] * 4, [.4, .3, .1, .2], [.4, .3, .1, .2],
                        [.4, .2, .4, 0], [.6, .4, 0, 0], [.4, .3, .1, .2]])
    labels = np.array([0, 0, 0, 0, 0, 1])
    mesh = SimpleNamespace(vertices=points, faces=np.empty((0, 3), int), area=np.empty(0))
    graph = diffusion.csr_matrix((np.ones(4), (np.arange(4), np.arange(1, 5))), shape=(6, 6))
    components = Components(mesh, graph)
    np.testing.assert_array_equal(components.labels, labels)
    owners = ids[:, 0]
    heat = np.ones(len(points))
    gaps = np.array([False, False])
    assert binding.branch_limits(mesh, components, joints, asset.parents, surface,
                                 owners, heat, gaps, check) is None
    heat[0] = 0
    gaps[0] = True
    limits = binding.branch_limits(mesh, components, joints, asset.parents, surface,
                                    owners, heat, gaps, check)
    values = np.zeros((len(points), len(joints)))
    np.add.at(values, (np.arange(len(points))[:, None], ids), weights)
    skin = diffusion._empty_skin(len(points))
    remaining = diffusion._solve_branches(lambda group: values[:, group], np.arange(len(joints)),
                                         points, np.arange(len(points)), skin, limits, check)
    assert not len(remaining)
    dense = np.zeros_like(values)
    np.add.at(dense, (np.arange(len(points))[:, None], skin.ids), skin.weights)
    np.testing.assert_allclose(dense.sum(1), 1)
    np.testing.assert_allclose(dense[0, :2], [.5, .5])
    # No opposite-side or longitudinal spill in either direction.
    np.testing.assert_allclose(dense[1, 2:], [.4, 0, 0, 0, .3, 0, 0, 0])
    np.testing.assert_allclose(dense[2, 2:], [0, 0, 0, .4, 0, 0, 0, .3])
    assert 0 < dense[3, 2] < .4 and dense[3, 2] == pytest.approx(2 * dense[3, 6])
    np.testing.assert_allclose(dense[4, [2, 6]], [.6, .4])
    np.testing.assert_allclose(dense[5], values[5])


def test_branch_projection_keeps_trunk_below_cutoff_and_sums_entire_subtree():
    # Two long, interleaved branches. A ninth column requires a second solve.
    # The trunk and fork would both be lost to the first four limb weights.
    parents = np.r_[-1, 0, 0, 0, np.arange(2, 18)]
    joints = np.zeros((len(parents), 3))
    joints[2:, 0] = np.tile([.2, -.2], 9)
    joints[2:, 2] = np.repeat(np.arange(9), 2) * .1
    surface = SimpleNamespace(axis=0, center=np.zeros(3), scale=1.)
    branch = binding._mirrored_branches(joints, parents, surface)
    limits = binding.BranchLimits(joints, parents, branch, np.ones(1, bool), 0, 0., 1.)
    weights = np.array([[.02, .08, .15, .15, .14, .14] + [.32 / 14] * 14])
    rows = np.array([0])
    skin = diffusion._empty_skin(1)
    calls = []

    def solve(group):
        calls.extend(group)
        return weights[:, group]

    remaining = diffusion._solve_branches(solve, np.arange(len(parents)), np.zeros((1, 3)),
                                         rows, skin, limits, check)
    diffusion._retain(skin, rows, remaining, solve(remaining))
    assert sorted(calls) == list(range(len(parents)))
    np.testing.assert_array_equal(skin.ids[0, :2], [0, 1])
    np.testing.assert_allclose(skin.weights[0], [.92, .08, 0, 0])


@pytest.mark.parametrize("proxy", [False, True])
def test_unheated_bridge_between_mirrored_forks_recovers_trunk(monkeypatch, proxy):
    if proxy:
        monkeypatch.setattr(diffusion, "_FACTOR_BYTES", 60 * diffusion._BYTES_PER_ENTRY)
    # A continuous surface connecting four limbs. Only the ends see heat.
    asset = strip(11, joints=10)
    asset.vertices[:, 1] = np.sign(asset.vertices[:, 1]) * .2
    asset.joints[:] = [[-.8, 0, .4], [.8, 0, .4],
                       [-.8, -.2, .3], [-.8, .2, .3], [.8, -.2, .3], [.8, .2, .3],
                       [-.8, -.2, .1], [-.8, .2, .1], [.8, -.2, .1], [.8, .2, .1]]
    asset.parents[:] = [-1, 0, 0, 0, 1, 1, 2, 3, 4, 5]
    surface = Surface(asset)
    surface.axis = 1

    def shaded(asset, mesh, surface, check):
        owners, distance, heat, reach = binding.sources(asset, mesh, surface, check)
        heat[abs(mesh.vertices[:, 0]) < .7] = 0
        return owners, distance, heat, reach

    monkeypatch.setattr(skinning, "sources", shaded)
    skin, _ = skinning.bind(asset, surface, None, check)
    trunk = (skin.weights * (skin.ids < 2)).sum(1)
    np.testing.assert_allclose(trunk[[5, 16]], 1)
    assert (trunk[[1, 9, 12, 20]] < .1).all()
    assert ((trunk > .1) & (trunk < .9)).any()


@pytest.mark.parametrize("gap", [.004, .2])
def test_sheet_contact_recovers_hidden_core_and_blends_only_at_attachment(gap):
    asset = strip(21)
    n = asset.N
    # A long strip covers one segment on the body and extends beyond it.
    x, y = np.meshgrid(np.arange(-1, 7) * .1, [-.06, -.03])
    sheet = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, gap)))
    asset.vertices = np.vstack([asset.vertices, sheet])
    asset.faces = np.vstack([asset.faces, strip(8).faces + n])
    mesh = build_mesh(asset, None, check)
    x = mesh.vertices[:, 0]
    owners = ((x >= 0) & (x < .35)).astype(int)
    owners[n:][x[n:] >= .35] = 2
    heat = ((x < -.15) | (x > .45)).astype(float)
    heat[n:] = 0
    distance = np.full(asset.N, .06)
    parents = np.array([-1, 0, 1, 0])
    skin, components, _, _ = diffusion.diffuse(mesh, owners, heat, check, Surface(asset),
                                               parents, distance)
    assert components.independent[1]
    assert components.attachment[n] == (gap < .04)
    binding.transfer(mesh, skin, np.zeros(asset.N, bool), components, owners, distance, 2., check)
    influence = (skin.weights * np.isin(skin.ids, [1, 2])).sum(1)
    if gap < .04:
        assert influence[11] > .5
        np.testing.assert_allclose(influence[n:n + 5], influence[9:14], atol=.01)
    else:
        assert not influence[:n].any()
    assert influence[n + 7] > .99
    np.testing.assert_allclose(skin.weights.sum(1), 1, atol=1e-6)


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


def test_transfer_bounds_parallel_projection_and_preserves_tail(monkeypatch):
    monkeypatch.setenv("SKINTOKENS_CPU_WORKERS", "2")
    n = 4 * 4096 + 1
    vertices = np.zeros((3 + n, 3), np.float32)
    vertices[1, 0] = vertices[2, 1] = 1
    vertices[3:, :2] = .25
    vertices[4::2, 2] = 2  # Outside the projection bound, keep the local owner.
    mesh = SimpleNamespace(vertices=vertices, faces=np.array([[0, 1, 2]], np.int32),
                           area=np.array([.5], np.float32))
    missing = np.arange(len(vertices)) >= 3
    owners = missing.astype(np.int32)
    components = Components(mesh, diffusion.adjacency(mesh, check))
    skin = diffusion._empty_skin(len(vertices))
    skin.weights[:3, 0] = 1
    interpolate = binding._interpolate
    sizes = []

    def record(points, *args):
        sizes.append(len(points))
        return interpolate(points, *args)

    monkeypatch.setattr(binding, "_interpolate", record)
    binding.transfer(mesh, skin, missing, components, owners, np.ones(len(vertices)), 1., check)
    assert max(sizes) <= 4096 and sum(sizes) == n
    np.testing.assert_array_equal(skin.ids[3:, 0], np.arange(n) % 2)
    np.testing.assert_array_equal(skin.weights[:, 0], 1)


@pytest.mark.parametrize("scale,axis", [(1., 0), (17., 1), (.1, 2)])
def test_remote_unheated_pieces_follow_supported_chain_only_on_near_ties(scale, axis):
    # A bent limb and a connector owned by the fork. The panel straddles
    # two limb segments. Its inner corner and a tiny adjacent fitting are
    # marginally closer to the connector, despite being far from both.
    joints = np.array([[0, 0, 0], [1, 0, 0], [1, .25, 0], [1, 1, 0], [-1, 0, 0]])
    parents = np.array([-1, 0, 1, 2, 0])
    panel = np.array([[.9, .07, .6], [1.1, .07, .6], [.9, .45, .6], [1.1, .45, .6]])
    fitting = np.array([[.89, .06, .6], [.89, .055, .6], [.88, .06, .6]])
    # The last corner of a nearby sliver clearly belongs to the fork.
    sliver = np.array([[.9, .06, .59], [.9, .055, .59], [.5, .06, .59]])
    # On this copy only half the area supports the terminal chain.
    split = panel + [-.2, 0, .4]
    points = np.vstack([panel, fitting, sliver, fitting + [0, 0, .2], panel - [0, 0, .58], split])
    faces = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12],
                      [13, 14, 15], [15, 14, 16], [17, 18, 19], [19, 18, 20]])
    asset = Asset.from_data(vertices=np.roll(points, axis, axis=1) * scale, faces=faces,
                            joints=np.roll(joints, axis, axis=1) * scale, parents=parents,
                            joint_names=list(map(str, range(len(joints)))))
    mesh = build_mesh(asset, None, check)
    distance, ends = binding.nearest_bones(mesh.vertices, asset.joints, parents)
    owners = parents[ends]
    assert owners[:10].tolist() == [0, 1, 2, 2, 0, 0, 0, 0, 0, 0]
    assert owners[17:].tolist() == [0, 0, 2, 2]
    heat = np.zeros(asset.N)
    skin, components, _, _ = diffusion.diffuse(mesh, owners, heat, check)
    binding.transfer(mesh, skin, np.ones(asset.N, bool), components, owners,
                     distance, 2 * scale, check, asset, heat)
    assert skin.ids[:10, 0].tolist() == [1, 1, 2, 2, 1, 1, 1, 1, 1, 0]
    # No local limb support on the isolated copy. The second panel is
    # close enough to the skeleton for direct distance to be reliable.
    np.testing.assert_array_equal(skin.ids[10:, 0], owners[10:])
    np.testing.assert_array_equal(skin.weights[:, 0], 1)


@pytest.fixture
def octahedron():
    shell = .2 * np.vstack([np.eye(3), -np.eye(3)])
    faces = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2],
                      [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]])
    return shell, faces


@pytest.mark.parametrize("scale,axis,case", [(1., 0, "paired"), (.1, 1, "branched"),
                                             (10., 2, "offset"), (1., 2, "open")])
def test_articulated_shells_exclude_connector_but_keep_joint_blends(octahedron, scale, axis, case):
    # Two octahedral housings on a chain with a coincident helper pivot.
    joints = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, .6, 0], [-1, 0, 0]])
    parents = np.array([-1, 0, 1, 2, 0])
    if case == "branched":
        # A distal fork must not disable the upstream articulation.
        joints = np.vstack([joints, [.9, 1, 0], [1.1, 1, 0]])
        parents = np.r_[parents, 3, 3]
    shell, faces = octahedron
    second = faces.copy()
    if case == "open":
        # A duplicated triangle hides a hole from a face-count check.
        second[0] = second[1]
    cap = np.array([[1.1, -.05, 0], [1.15, -.05, 0], [1.1, -.1, 0]])
    # An inboard fitting and a continuous surface reaching back to the
    # fork should stay there even though they pass close to the pivot.
    bridge = np.array([[1.1, 0, .05], [1.1, .1, .05], [.1, 0, .05]])
    end = joints[3] + [0, .4, 0] if case == "offset" else joints[3]
    points = np.vstack([shell + joints[1], shell + end, cap, cap - [.25, 0, 0], bridge])
    asset = Asset.from_data(vertices=np.roll(points, axis, axis=1) * scale,
                            faces=np.vstack([faces, second + 6, np.arange(12, 21).reshape(-1, 3)]),
                            joints=np.roll(joints, axis, axis=1) * scale, parents=parents,
                            joint_names=list(map(str, range(len(joints)))))
    mesh = build_mesh(asset, None, check)
    owners = np.zeros(asset.N, int)
    owners[6:12] = [0, 2, 3, 0, 2, 3]
    heat = np.ones(asset.N)
    skin, _, _, _ = diffusion.diffuse(mesh, owners, heat, check, Surface(asset), parents,
                                      np.ones(asset.N) * scale, asset.joints)
    paired = case in ("paired", "branched")
    np.testing.assert_array_equal(skin.ids[:6, 0], 1 if paired else 0)
    np.testing.assert_array_equal(skin.ids[12:15, 0], 1 if paired else 0)
    np.testing.assert_array_equal(skin.ids[15:, 0], 0)
    if paired:
        np.testing.assert_array_equal(owners[6:12], [2, 2, 3, 2, 2, 3])
        assert (skin.weights[6:12, 1] > 0).all()
        assert np.isin(skin.ids[6:12, :2], [2, 3]).all()
    else:
        np.testing.assert_array_equal(owners[6:12], [0, 2, 3, 0, 2, 3])
    np.testing.assert_allclose(skin.weights.sum(1), 1)


def test_joint_shells_leave_sibling_connector_and_distant_blends_intact(octahedron):
    joints = np.array([[0, 0, 0], [1, 0, 0], [1, .6, 0], [2, .55, 0], [1, 1.5, 0]])
    parents = np.array([-1, 0, 1, 0, 2])
    shell, faces = octahedron
    # The connector to joint 3 passes between the housings on chain 1.
    fitting = [[1.1, .30, 0], [1.15, .315, 0], [1.1, .30, .05]]
    strip = [[1, .5, .05], [1, 1.5, .05], [1.05, 1.5, .05]]
    asset = Asset.from_data(vertices=np.vstack([shell + joints[1], shell + joints[2], fitting, strip]),
                            faces=np.vstack([faces, faces + 6, [12, 13, 14], [15, 16, 17]]),
                            joints=joints, parents=parents, joint_names=list("abcde"))
    mesh = build_mesh(asset, None, check)
    _, ends = binding.nearest_bones(mesh.vertices, joints, parents)
    np.testing.assert_array_equal(ends[12:15], 3)
    owners = parents[ends]
    owners[15:] = [0, 2, 2]
    heat = np.ones(asset.N)
    skin, _, _, _ = diffusion.diffuse(mesh, owners, heat, check, Surface(asset), parents,
                                      np.ones(asset.N), asset.joints)
    np.testing.assert_array_equal(skin.ids[:6, 0], 1)
    np.testing.assert_array_equal(skin.ids[12:15, 0], 0)
    np.testing.assert_array_equal(owners[15:], [0, 2, 2])
    assert (skin.weights[15:, 1] > 0).all()


@pytest.mark.parametrize("scale,axis", [(1., 0), (.1, 1), (12., 2)])
def test_detached_parts_inherit_contact_across_multiple_gaps(octahedron, scale, axis):
    # A short chain of separate fittings runs out from the second pivot.
    # Only the first one is in contact range of the pivot itself. Another
    # fitting sits against a solved part on the stationary side.
    shell, faces = octahedron
    joints = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, .6, 0], [-1, 0, 0]])
    parents = np.array([-1, 0, 1, 2, 0])
    patch = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]])
    offsets = [[.78, 0, 0], [.74, 0, 0], [1.22, .6, 0], [1.26, .6, 0],
               [1.30, .6, 0], [1.34, .6, 0], [1.60, .6, 0]]
    points = np.vstack([shell + joints[1], shell + joints[3], *(patch + v for v in offsets)])
    asset = Asset.from_data(vertices=np.roll(points, axis, axis=1) * scale,
                            faces=np.vstack([faces, faces + 6, np.arange(12, len(points)).reshape(-1, 3)]),
                            joints=np.roll(joints, axis, axis=1) * scale, parents=parents,
                            joint_names=list("abcde"))
    mesh = build_mesh(asset, None, check)
    owners = np.full(asset.N, 2)
    owners[12:15] = 0
    owners[23] = owners[27] = 4
    heat = np.zeros(asset.N)
    heat[:15] = heat[27] = 1
    skin, _, _, _ = diffusion.diffuse(mesh, owners, heat, check, Surface(asset), parents,
                                      np.ones(asset.N) * scale, asset.joints)
    pending = skin.weights.sum(1) == 0
    np.testing.assert_array_equal(skin.ids[:6, 0], 1)
    np.testing.assert_array_equal(skin.ids[12:18, 0], 0)
    np.testing.assert_array_equal(skin.ids[18:27, 0], 3)
    # A visible competing source is a veto, and an island across an air
    # gap is left for normal fallback even if its nearest bone agrees.
    np.testing.assert_array_equal(skin.ids[27:30, 0], 4)
    np.testing.assert_array_equal(skin.weights[:30].sum(1), 1)
    np.testing.assert_array_equal(pending, np.arange(asset.N) >= 30)


@pytest.mark.parametrize("case", ["foreign", "same", "mixed", "trace", "no_contact", "conflict"])
def test_detached_panel_rejects_disjoint_projection_only_with_consistent_contact(case):
    # A panel on the first chain extends beyond the solved surface. At its
    # free edge a different surface falls within projection range.
    joints = [[0, -.6, 0], [.5, 0, 0], [.5, .4, 0], [.5, .8, 0], [.1, 0, 0], [.1, .8, 0]]
    parents = np.array([-1, 0, 1, 2, 0, 4])
    panel = np.array([[.35, .2, .22], [.38, .2, .22], [.35, .7, .22], [.38, .7, .22]])
    base = panel.copy()
    base[2:, 1] = .3
    base[:, 2] -= .04 if case == "no_contact" else .005
    donor = np.array([[.2, .6, .15], [.26, .6, .15], [.2, .8, .15], [.26, .8, .15]])
    quad = np.array([[0, 1, 2], [2, 1, 3]])
    asset = Asset.from_data(vertices=np.vstack([panel, base, donor]),
                            faces=np.vstack([quad, quad + 4, quad + 8]),
                            joints=np.array(joints), parents=parents,
                            joint_names=list(map(str, range(len(joints)))))
    mesh = build_mesh(asset, None, check)
    distance, ends = binding.nearest_bones(mesh.vertices, asset.joints, parents)
    owners = parents[ends]
    assert owners[:4].tolist() == [1, 1, 2, 2]
    heat = np.ones(asset.N)
    heat[:4] = 0
    skin, components, _, _ = diffusion.diffuse(mesh, owners, heat, check)
    # Contact support may be split across two joints on one chain.
    skin.ids[4:8, :2] = [1, 2]
    skin.weights[4:8, :2] = [.6, .4]
    if case == "conflict":
        skin.ids[5, :2] = [4, 5]
    skin.ids[8:, :2] = {"same": [1, 2], "mixed": [4, 2], "trace": [0, 4]}.get(case, [4, 0])
    skin.weights[8:, :2] = [.999, .001] if case == "trace" else [.6, .4]
    binding.transfer(mesh, skin, heat == 0, components, owners, distance, 2., check, asset, heat)
    np.testing.assert_allclose(skin.weights.sum(1), 1)
    np.testing.assert_array_equal(skin.ids[:2, :2], skin.ids[4:6, :2])
    if case == "foreign":
        np.testing.assert_array_equal(skin.ids[2:4, 0], 2)
        np.testing.assert_array_equal(skin.weights[2:4, 0], 1)
    else:
        np.testing.assert_array_equal(skin.ids[2:4, :2], skin.ids[8:10, :2])
        np.testing.assert_allclose(skin.weights[2:4], skin.weights[8:10])


def test_fur_sheets_follow_body_gradient_despite_incidental_heat():
    asset = strip(21)
    n = asset.N
    # Three adjacent cards over a joint, plus one separate piece higher up.
    card = np.array([[-.15, 0, 0], [.15, 0, 0], [-.15, .02, 0], [.15, .02, 0]])
    offsets = np.array([[0, -.04, .001], [0, -.01, .001], [0, .02, .001], [0, 0, .09]])
    asset.vertices = np.vstack([asset.vertices, (card + offsets[:, None]).reshape(-1, 3)])
    asset.faces = np.vstack([asset.faces, *[i + np.array([[0, 1, 2], [1, 3, 2]])
                                             for i in range(n, asset.N, 4)]])
    mesh = build_mesh(asset, None, check)
    owners = (mesh.vertices[:, 0] > 0).astype(int)
    owners[n::4] = [0, 1, 0, 2]
    heat = np.ones(asset.N)
    heat[n:] = 0
    heat[n::4] = 1
    skin, components, _, _ = diffusion.diffuse(mesh, owners, heat, check)
    assert skin.ids[n::4, 0].tolist() == [0, 1, 0, 2]
    assert binding.transfer(mesh, skin, np.zeros(asset.N, bool), components, owners,
                            np.full(asset.N, .1), 2., check)
    influence = (skin.weights * (skin.ids == 1)).sum(1)
    sheets = influence[n:-4].reshape(3, 4)
    assert skin.ids.max() < asset.J
    assert np.ptp(sheets, axis=0).max() < .02
    assert np.all(sheets[:, 1] - sheets[:, 0] > .5)
    assert np.all(skin.ids[-4:, 0] == 2)


@pytest.mark.parametrize("case", ["hidden", "visible", "solid", "single", "detached"])
def test_card_layers_over_hidden_leaf_keep_root_and_bend_together(case):
    asset = strip(21)
    n = asset.N
    asset.joints[:] = [[-.4, 0, 0], [0, 0, 0], [0, 0, .12]]
    # Three sheets extend past the projection limit. Only their roots
    # touch the body, so a whole-card projection would lose the bend.
    z = np.repeat([.001, .09, .15, .24], 2)
    card = np.column_stack((np.tile([-.01, .01], 4), np.zeros(8), z))
    offsets = np.array([[0, -.01, 0], [0, 0, 0], [0, .01, 0]])
    if case == "detached":
        offsets[:, 2] += .02
    asset.vertices = np.vstack([asset.vertices, (card + offsets[:, None]).reshape(-1, 3)])
    triangles = np.array([[0, 1, 2], [1, 3, 2]])
    asset.faces = np.vstack([asset.faces, *[i + triangles for k in range(n, asset.N, 8)
                                             for i in range(k, k + 6, 2)]])
    mesh = build_mesh(asset, None, check)
    owners = np.zeros(asset.N, int)
    owners[n:] = ([1] * 4 + [2] * 4) * 3
    if case == "single":
        owners[n + 8:] = 1
    heat = np.ones(asset.N)
    heat[n:] = 0
    heat[n::8] = 1
    if case == "solid":
        owners[0] = 2
        heat[0] = 0
    if case == "visible":
        heat[-1] = 1
    skin, components, _, _ = diffusion.diffuse(mesh, owners, heat, check)
    assert components.cards.sum() == 3
    before = skin.weights.copy(), skin.ids.copy()
    binding.transfer(mesh, skin, np.zeros(asset.N, bool), components, owners,
                     np.full(asset.N, .03), 2., check, asset, heat)
    if case != "hidden":
        np.testing.assert_array_equal(skin.weights, before[0])
        np.testing.assert_array_equal(skin.ids, before[1])
        return
    np.testing.assert_allclose(skin.weights.sum(1), 1, atol=1e-6)
    assert np.all(skin.ids[n::8, 0] == 0)
    influence = (skin.weights * (skin.ids == 2)).sum(1)[n:].reshape(3, 4, 2)
    assert np.all(np.diff(influence, axis=1) > 0)
    assert np.max(np.ptp(influence, axis=0)) < .01
    assert np.all(influence[:, -1] > .99)


@pytest.mark.parametrize("occluded", [False, True])
def test_thick_fork_competes_only_for_visible_proximal_side_branch(occluded):
    heads = np.array([[-.6, 0, 0], [0, 0, 0], [0, .15, 0], [0, .15, -.6],
                      [.3, 0, 0], [.6, 0, 0]])
    links = np.array([-1, 0, 1, 2, 1, 4])
    # Broad trunk, narrow leg and a straight continuation past the fork.
    samples = np.repeat([[-.3, 0, .2], [0, .19, -.3], [.45, 0, .04]], 3, axis=0)
    surface = SimpleNamespace(points=samples, scale=2., thin_shell=False, scene=object(),
                              cast=lambda p, d: (np.full(len(p), .01 if occluded else np.inf), None))
    points = np.array([[-.12, .2, -.08], [0, .2, -.55], [.31, .18, 0]])
    distance, ends = binding.nearest_bones(points, heads, links)
    assert ends.tolist() == [3, 3, 5]
    binding._fork_sources(heads, links, surface, points, distance, ends, check)
    assert ends.tolist() == [3 if occluded else 1, 3, 5]
    if not occluded:
        assert distance[0] == pytest.approx(np.hypot(.2, .08))


@pytest.mark.parametrize("failure", [None, "factor", "second_group", "nonfinite"])
def test_cholmod_reuses_factor_and_restarts_failed_blocks(monkeypatch, failure):
    pytest.importorskip("cvxopt.cholmod")
    mesh = build_mesh(strip(24), None, check)
    owners = np.arange(len(mesh.vertices)) % 11
    heat = np.linspace(.1, 1., len(owners))
    reference, _, _, failed = diffusion.diffuse(mesh, owners, heat, check)
    assert not failed
    monkeypatch.setattr(diffusion, "_CHOLMOD_MIN_ROWS", 1)
    cholmod = diffusion.cholmod
    options = cholmod.options.copy()
    numeric, solve, lu = cholmod.numeric, cholmod.solve, diffusion.splu
    calls = []

    def factor(*args):
        calls.append("factor")
        if failure == "factor":
            raise ArithmeticError("singular")
        return numeric(*args)

    def group(f, rhs):
        calls.append("group")
        if calls.count("group") == 2:
            if failure == "second_group":
                raise RuntimeError("solve failed")
            if failure == "nonfinite":
                rhs[0] = np.nan
                return
        solve(f, rhs)

    def fallback(*args, **kwargs):
        calls.append("lu")
        return lu(*args, **kwargs)

    monkeypatch.setattr(cholmod, "numeric", factor)
    monkeypatch.setattr(cholmod, "solve", group)
    monkeypatch.setattr(diffusion, "splu", fallback)
    skin, _, _, failed = diffusion.diffuse(mesh, owners, heat, check)
    assert not failed and cholmod.options == options
    assert calls.count("factor") == 1
    assert calls.count("group") == (0 if failure == "factor" else 2)
    assert calls.count("lu") == int(failure is not None)
    np.testing.assert_array_equal(skin.ids, reference.ids)
    np.testing.assert_allclose(skin.weights, reference.weights, atol=1e-7)


def test_asymmetric_diffusion_uses_both_triangles(monkeypatch):
    graph = diffusion.csr_matrix([[0., 1.], [2., 0.]])
    monkeypatch.setattr(diffusion, "_CHOLMOD_MIN_ROWS", 1)
    monkeypatch.setattr(diffusion, "_cholmod_solver", lambda *_: pytest.fail("asymmetric system"))
    skin = diffusion.SparseSkin(np.zeros((2, 4), np.int32), np.zeros((2, 4), np.float32))
    rows = np.arange(2)
    assert diffusion._solve(np.zeros((2, 3)), graph, np.ones(2), rows, rows, skin, 32, check)
    np.testing.assert_allclose(skin.weights[:, :2], [[.75, .25], [.5, .5]])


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


def test_parallel_short_leaf_gets_local_influence_without_taking_lower_limb():
    heads = np.array([[-1., 0., 0.], [0, 0, 0], [1, 0, 0], [.35, .01, 0], [1.5, 0, 0]])
    parents = np.array([-1, 0, 1, 1, 2])
    points = np.array([[.25, -.1, 0], [.4, -.1, 0], [.9, -.1, 0], [1.3, -.1, 0]])
    _, ends = binding.nearest_bones(points, heads, parents)
    owners = parents[ends]
    assert owners.tolist() == [1, 1, 1, 2]
    skin = diffusion.SparseSkin(np.zeros((4, 4), int), np.zeros((4, 4), float))
    skin.ids[:, 0], skin.weights[:, 0] = owners, 1
    binding.share_overlapping_tips(skin, points, heads, parents, check)
    assert skin.ids[:, 0].tolist() == [3, 3, 1, 2]
    np.testing.assert_allclose(skin.weights.sum(1), 1)


def test_hidden_terminal_chain_needs_two_adjacent_sources_on_same_layer():
    asset = strip(20)
    n = asset.N
    asset.vertices = np.vstack([asset.vertices, asset.vertices * .8 + [0, 0, .02]])
    asset.faces = np.vstack([asset.faces, asset.faces + n])
    mesh = build_mesh(asset, None, check)
    components = Components(mesh, diffusion.adjacency(mesh, check))
    labels = components.labels
    owners = np.tile((mesh.vertices[:n, 0] > 0).astype(int) + 1, 2)
    heat = ((labels == 1) & (owners == 1)).astype(float)
    for supported in (False, True):
        if supported:
            heat[labels == 1] = 1
        binding.recover_sources(mesh, components, owners, heat, np.full(2 * n, .04),
                                np.array([-1, 0, 1, 0]), 2., check)
        assert np.all((heat[:n] > 0) == supported)


def test_long_sheet_surrounding_a_chain_is_not_pinned_to_one_corner():
    asset = strip(12)
    n = asset.N
    asset.vertices = np.vstack([asset.vertices, asset.vertices * .7 + [0, .4, 0]])
    asset.faces = np.vstack([asset.faces, asset.faces + n])
    mesh = build_mesh(asset, None, check)
    heat = np.ones(2 * n)
    heat[n + 1:] = 0
    owners = (mesh.vertices[:, 0] > 0).astype(int)
    skin, _, _, _ = diffusion.diffuse(mesh, owners, heat, check, Surface(asset),
                                      asset.parents, np.full(2 * n, .08))
    assert skin.ids[n, 0] == 0 and skin.ids[-1, 0] == 1


@pytest.mark.parametrize("offset", [0, 1])
def test_sheet_with_chain_support_keeps_its_solve_during_body_transfer(offset):
    asset = strip(21)
    n = asset.N
    card = np.array([[-.3, 0, 0], [.3, 0, 0], [-.3, .01, 0], [.3, .01, 0]])
    offsets = np.array([[0, -.04, .001], [0, -.01, .001], [0, .02, .001]])
    asset.vertices = np.vstack([asset.vertices, (card + offsets[:, None]).reshape(-1, 3)])
    asset.faces = np.vstack([asset.faces, *[i + np.array([[0, 1, 2], [1, 3, 2]])
                                             for i in range(n, asset.N, 4)]])
    mesh = build_mesh(asset, None, check)
    # Swap the indices of the two sibling branches. Two sheets span the
    # two segments of one branch, the last has only an incidental anchor.
    branch, body = 1 + offset, 2 - offset
    parents = np.array([-1, 0, 0, branch])
    owners = np.full(asset.N, body)
    owners[n:] = [branch, 3, branch, 3] * 2 + [branch] * 4
    heat = np.ones(asset.N)
    heat[n:] = 0
    heat[-1] = 1
    distance = np.full(asset.N, .03)
    skin, components, _, _ = diffusion.diffuse(mesh, owners, heat, check, Surface(asset),
                                               parents, distance)
    assert components.cards.sum() == 3 and components.independent.sum() == 2
    assert binding.transfer(mesh, skin, np.zeros(asset.N, bool), components, owners,
                            distance, 2., check)
    assert set(skin.ids[n:-4, 0]) == {branch, 3}
    assert np.all(skin.ids[-4:, 0] == body)
    np.testing.assert_allclose(skin.weights.sum(1), 1, atol=1e-6)


def test_separate_primitive_excluded_from_input_skeleton_and_both_glb_paths():
    from src.rig_package.glb_io import apply_rig
    from src.server.geometry import character_scene

    asset = strip()
    b = Builder()
    body = {"attributes": {"POSITION": b.accessor(asset.vertices, "VEC3", bounds=True)},
            "indices": b.accessor(asset.faces.ravel(), "SCALAR", component=5125)}
    verts = np.array([[1.4, 0, 0], [1.42, -.25, 0], [1.4, 1, 0]])
    prop = {"attributes": {"POSITION": b.accessor(verts, "VEC3", bounds=True)}}
    b.data.update(meshes=[{"primitives": [prop, body]}], nodes=[{"mesh": 0}],
                  scenes=[{"nodes": [0]}])
    out = io.BytesIO()
    b.write(out)
    scene = load_scene(out.getvalue())
    moving, static = character_scene(scene, check)
    assert moving.vertex_count == asset.N and scene.vertex_count == asset.N + 3
    assert np.flatnonzero(static).tolist() == [0, 1, 2]
    mesh = GlbParser.asset_from_scene(moving, include_normals=False)
    candidates = [Candidate(0, asset.joints, asset.parents, asset.joint_names)]
    data = pack((scene, mesh, moving, static)), pack(candidates)
    payload, info = export(data)
    rig = decode_rig_payload(payload).rig
    assert info["static_vertices"] == 3
    assert not rig.weights[:3].any() and np.all(rig.weights[3:].sum(1) == 65535)
    skeleton, _ = export(data, skeleton_only=True)
    np.testing.assert_allclose(rig.joints, json.loads(skeleton)["joints"])
    # The offline CLI aligns to the body but grounds both formats on the prop.
    np.testing.assert_allclose(rig.offset, [0, .25, 0])
    for ground in (True, False):
        reporter = stages.ProgressReporter("-", Cancellation())
        result, _ = stages.export_best((scene, mesh, moving, static), candidates,
                                       stages.GenParams(seed=42, skeleton_only=True),
                                       reporter, auto_ground=ground)
        expected = rig.joints + rig.offset if ground else rig.joints
        np.testing.assert_allclose(json.loads(result)["joints"], expected)
    assert rig.joints[:, 0].max() < 1.4
    glb, _ = export(data, output="glb")
    assert build_glb(scene, payload) == glb
    for binary in (glb, apply_rig(scene, payload, auto_ground=True)):
        restored = load_scene(binary)
        assert restored.vertex_count == scene.vertex_count
        fixed, = [i for i in restored.instances if i.skin is None]
        np.testing.assert_allclose(fixed.primitives[0].positions, verts + rig.offset)
        assert set(fixed.primitives[0].json["attributes"]) == {"POSITION"}
    # Moving the same part close to the body must preserve it in the input.
    scene.instances[0].primitives[0].positions[:, 0] -= .37
    assert character_scene(scene, check)[1] is None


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


def test_large_group_merge_preserves_ties_and_ignores_invalid_values():
    n = 2048
    rows = np.arange(n)[::-1]
    skin = diffusion.SparseSkin(np.zeros((n, 4), np.int32), np.zeros((n, 4), np.float32))
    values = np.tile([.5, .375, .25, .125, 0, 0, 0, 0, .125, 0, 0], (n, 1))
    values[::2, 9] = .5
    values[::3, 10] = np.nan
    for start in (0, 8):
        group = np.arange(start, min(start + 8, values.shape[1]))
        diffusion._retain(skin, rows, group, values[:, group])
    expected = np.argsort(-np.nan_to_num(values), axis=1, kind="stable")[:, :4]
    np.testing.assert_array_equal(skin.ids[rows], expected)
    np.testing.assert_array_equal(skin.weights[rows], np.take_along_axis(values, expected, axis=1))


def test_proxy_relaxation_matches_dense_sources_with_gaps(monkeypatch):
    asset = strip(40)
    mesh = build_mesh(asset, None, check)
    graph = diffusion.adjacency(mesh, check)
    owners = np.arange(asset.N) % 11 * 2
    heat = np.linspace(.1, 1, asset.N)
    heat[::4] = 0
    owners[::4] += 1  # inactive owners between the active joint IDs
    budget = 60
    monkeypatch.setattr(diffusion, "_FACTOR_BYTES", budget * diffusion._BYTES_PER_ENTRY)
    skin, _, proxies, failed = diffusion.diffuse(mesh, owners, heat, check)
    assert proxies == 1 and not failed
    coarse, assign, labels = diffusion._proxy(mesh.vertices, graph, budget, check)
    source = heat[:, None] * np.eye(owners.max() + 1)[owners]
    rhs = assign.T @ source
    matrix = np.diag(coarse.sum(1).A1 + rhs.sum(1)) - coarse.toarray()
    weights = np.linalg.solve(matrix, rhs).astype(np.float32)[labels]
    inverse = (1 / (graph.sum(1).A1 + heat)).astype(np.float32)
    for _ in range(5):
        update = (graph @ weights + source.astype(np.float32)) * inverse[:, None]
        weights += .75 * (update - weights)
    ids = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    np.testing.assert_array_equal(skin.ids, ids)
    np.testing.assert_allclose(skin.weights, np.take_along_axis(weights, ids, axis=1), atol=1e-6)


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
