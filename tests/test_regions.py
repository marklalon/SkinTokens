"""Regional inference and binding without a checkpoint or example files."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from src.errors import GenerationError
from src.rig_package.glb_io import SparseSkin
from src.rig_package.info.asset import Asset
from src.rig_package.skeleton import regions, validate
from src.rig_package.skinning.binding import isolate_supports
from src.server import stages
from src.server.stages import Candidate


def character(*, arms=True, pairs=(-.3, .3), tall=False):
    def box(center, size):
        return trimesh.creation.box(extents=size).apply_translation(center)

    pieces = [box([0, 0, .5], [.26, .8, .2])]
    for y in pairs:
        for s in (-1, 1):
            pieces.append(box([s * .1, y, .23], [.04, .04, .46]))
    if arms:
        pieces.append(box([0, -.3, .6], [1.8, .09, .08]))
    pieces.append(box([0, -.3, .72], [.15, .15, .56 if tall else .24]))
    shape = trimesh.util.concatenate(pieces)
    return Asset.from_data(vertices=np.asarray(shape.vertices, np.float32),
                           faces=np.asarray(shape.faces), cls="articulation")


def skeleton(index, *, arms=False, legs=True):
    points = [[0, .3, .5], [0, -.3, .5], [0, -.3, .6]]
    parents = [-1, 0, 1]
    for s in (-1, 1):
        if arms:
            points.append([s * .82, -.3, .6])
            parents.append(2)
        for y, anchor in [(.3, 0), (-.3, 1)]:
            if y < 0 and not legs:
                continue
            parents.extend([anchor, len(points), len(points) + 1])
            points.extend([[s * .1, y, h] for h in (.42, .23, .04)])
    return Candidate(index, np.array(points, np.float32), np.array(parents),
                     [f"j{i}" for i in range(len(points))])


def setup_rows():
    mesh = character()
    region, _ = regions.body_view(mesh, 1)
    mesh.meta = {"region": region}
    base = skeleton(0, arms=True, legs=False)
    local = skeleton(1)
    local.joints = (local.joints - region.origin) / region.scale
    return mesh, region, base, local


@pytest.mark.parametrize("kwargs", [dict(arms=False), dict(pairs=(0,)), dict(pairs=(-.3, 0, .3))])
def test_ordinary_meshes_keep_full_batch(kwargs):
    assert regions.body_view(character(**kwargs), 2) is None


def test_crop_tracks_scale_and_translation_and_preserves_original():
    mesh = character(tall=True)
    mesh.vertices = mesh.vertices * 2 + [3, 5, 1]
    original = mesh.vertices.copy()
    r, proxy = regions.body_view(mesh, 2)
    np.testing.assert_allclose(r.pairs, [[.2, 4.4], [.2, 5.6]], atol=1e-6)
    used = np.unique(proxy.faces)
    np.testing.assert_allclose(proxy.vertices[used] * r.scale + r.origin, original[used])
    assert abs(proxy.vertices[used]).max() == pytest.approx(1)
    assert original[used, 2].max() < original[:, 2].max()
    np.testing.assert_array_equal(mesh.vertices, original)


def test_only_missing_subtrees_are_registered_and_attached_once():
    mesh, r, base, local = setup_rows()
    pred = stages.select_candidate([local, base], mesh)
    assert pred.index == 0 and "merge_regional_legs" in pred.quality["repairs"]
    a = pred.asset
    validate(a.joints, a.parents, a.joint_names)
    assert a.J == len(base.joints) + 6 and regions.coverage(r, a) == 4
    np.testing.assert_allclose(a.joints[-6:], skeleton(1).joints[[6, 7, 8, 12, 13, 14]], atol=1e-6)
    assert a.parents[-6] == a.parents[-3] == 1
    assert regions.complete(r, a, list(regions.donors(r, [local]))) is a
    assert not any(name.startswith("regional") for name in base.joint_names)


@pytest.mark.parametrize("sides,hip", [((-1,), .42), ((-1, 1), .42), ((1,), .36)])
def test_partial_legs_above_low_section_are_not_duplicated(sides, hip):
    mesh, r, base, local = setup_rows()
    for side in sides:
        n = len(base.joints)
        # The existing knee stops above the lower quarter of the body.
        stub = [[side * .1, -.3, hip], [side * .1, -.3, .23]]
        base.joints = np.vstack((base.joints, np.array(stub, np.float32)))
        base.parents = np.r_[base.parents, 1, n]
        base.joint_names.extend([f"hip{side}", f"knee{side}"])

    pred = stages.select_candidate([base, local], mesh)
    a = pred.asset
    validate(a.joints, a.parents, a.joint_names)
    assert a.J == len(base.joints) + 3 * (2 - len(sides))
    assert pred.quality["regional_legs"] == 4 - len(sides)
    assert "incomplete_regional_coverage" in pred.quality["warnings"]
    for side in sides:
        assert (0, side) not in regions.branches(r, a.joints, a.parents)


def test_invalid_or_remote_donor_never_becomes_a_full_rig():
    mesh, r, base, local = setup_rows()
    with pytest.raises(GenerationError):
        stages.select_candidate([Candidate(0, error="failed"), local], mesh)
    local.joints[1, 2] += 2 / r.scale
    for donor in [local, Candidate(1, error="failed")]:
        result = stages.select_candidate([base, donor], mesh)
        assert result.index == 0 and result.asset.J == len(base.joints)
        assert "merge_regional_legs" not in result.quality["repairs"]


def test_disconnected_wing_and_connected_body_get_different_constraints():
    mesh, region, base, local = setup_rows()
    asset = stages.select_candidate([base, local], mesh).asset
    limb = regions.branches(region, asset.joints, asset.parents)[0, 1]
    points = np.array([[.1, -.3, .1], [.35, -.3, .45], [.1, -.3, .45], [.1, -.3, .45],
                       [.1, -.3, .45], [.1, -.3, .46]])
    components = SimpleNamespace(labels=np.array([0, 1, 1, 0, 2, 2]), size=np.array([2, 2, 2]),
                                 cards=np.array([False, True, True]), independent=np.zeros(3, bool))
    skin = SparseSkin(np.tile([limb[0], 1, 0, 0], (6, 1)),
                      np.tile([.8, .2, 0., 0.], (6, 1)))
    skin.weights[-1] = [.4, .6, 0., 0.]
    isolate_supports(skin, SimpleNamespace(vertices=points), components, asset, region, lambda: None)
    np.testing.assert_allclose(skin.weights.sum(1), 1)
    mass = (np.isin(skin.ids, limb) * skin.weights).sum(1)
    np.testing.assert_allclose(mass, [.8, 0, 0, .8, .6, .6])
    np.testing.assert_array_equal(skin.ids[1:3, 0], 1)


def test_only_coincident_terminal_centerline_paths_are_pruned():
    _, r, _, _ = setup_rows()
    for shift, expected in [(0., True), (.11, False)]:
        j = [[0, .3, .5], [0, .4, .5], [0, .4, .35], [0, .4, .2],
             [0, .4 + shift, .49], [0, .4 + shift, .34], [0, .4 + shift, .19]]
        asset = Asset.from_data(joints=np.array(j), parents=np.array([-1, 0, 1, 2, 0, 4, 5]),
                                joint_names=list("abcdefg"))
        assert regions.prune_overlap(r, asset) is expected
        assert asset.J == (4 if expected else 7)
        validate(asset.joints, asset.parents, asset.joint_names)


@pytest.mark.parametrize("missing", [False, True])
def test_selection_prunes_duplicate_tails_independently_of_leg_grafts(missing):
    mesh, _, _, local = setup_rows()
    full = skeleton(0, arms=True, legs=not missing)
    n = len(full.joints)
    tails = [[0, .4, h] for h in (.5, .35, .2, .49, .34, .19)]
    full.joints = np.vstack((full.joints, np.array(tails, np.float32)))
    full.parents = np.r_[full.parents, 0, n, n + 1, 0, n + 3, n + 4]
    full.joint_names.extend(f"tail{i}" for i in range(6))

    pred = stages.select_candidate([full, local], mesh)
    validate(pred.asset.joints, pred.asset.parents, pred.asset.joint_names)
    assert pred.quality["regional_legs"] == 4
    assert pred.quality["repairs"].count("prune_overlapping_tail") == 1
    assert ("merge_regional_legs" in pred.quality["repairs"]) == missing
    assert sum(name.startswith("tail") for name in pred.asset.joint_names) == 3
    assert len(full.joint_names) == n + 6


def test_short_donor_needs_low_section_to_extend_terminal():
    from dataclasses import replace

    _, r, base, local = setup_rows()
    local.joints[[8, 14], 2] = (r.floor + .2 * r.height - r.origin[2]) / r.scale
    a = Asset.from_data(joints=base.joints, parents=base.parents, joint_names=base.joint_names)
    without_feet = replace(r, feet=None)
    assert regions.complete(r, a, list(regions.donors(without_feet, [local]))) is a
    result = regions.complete(r, a, list(regions.donors(r, [local])))
    assert regions.coverage(r, result) == 4
    assert result.J == a.J + 8


@pytest.mark.parametrize("mounted_legs", [None, 2, 0])
def test_skin_stretch_fallback_only_compares_complete_predictions(monkeypatch, mounted_legs):
    from src.rig_package import skinning

    mesh, region, base, local = setup_rows()
    predictions = []
    for index, legs in enumerate([4, 4, 2]):
        parts = None
        if mounted_legs is not None and index < 2:
            legs, parts = mounted_legs, ("mount", "rider")
        q = dict(regional_legs=legs, warnings=[], confidence="medium")
        prediction = stages.Prediction(index, index=index, quality=q, binding_parts=parts)
        predictions.append((prediction, SimpleNamespace(region=region)))
    monkeypatch.setattr(stages, "_predictions", lambda *args: iter(predictions))
    calls = []

    def bind(index, *args):
        calls.append(index)
        return None, dict(stretched_area=.02, stretch_p99=[2., 1.6, 1.][index],
                          fallback_ratio=0, failed_blocks=0, cross_branch=0, cross_component=0)

    monkeypatch.setattr(skinning, "bind", bind)
    monkeypatch.setattr(skinning, "bind_mounted", bind)
    mesh.meta["mounted"] = SimpleNamespace(rider=None)
    monkeypatch.setitem(stages.STAGES, "export", lambda preds, *args, **kwargs: [bytes([preds[0].index])])
    reporter = stages.ProgressReporter("-", stages.Cancellation())
    context = (None, mesh, SimpleNamespace(instances=[]), None)
    out, _ = stages.export_best(context, [base, local], stages.GenParams(seed=0), reporter)
    assert out == bytes([1]) and calls == [0, 1]


@pytest.mark.parametrize("count,full", [(1, 1), (2, 1), (3, 2), (4, 2)])
def test_views_share_batch_budget_and_keep_per_row_seeds(monkeypatch, count, full):
    from src.data.sampler import SamplerMix
    from src.data.seeding import sample_point_clouds
    from src.data.transform import Transform
    from src.rig_package.parser.glb import GlbParser
    from src.rig_package.skeleton import geometry

    asset = character()
    transform = Transform(sampler=SamplerMix(512, 0))
    scene = SimpleNamespace(instances=[])
    monkeypatch.setattr(GlbParser, "asset_from_scene", lambda *args, **kwargs: asset)
    batch, context = stages.prepare_batch(scene, "input.glb", 78, transform, count,
                                          stages.Cancellation(), "-")
    assert batch.vertices.shape == batch.normals.shape == (count, 512, 3)
    for model, indices in [(asset, slice(0, full)), (regions.body_view(asset, full)[1], slice(full, count))]:
        v, n = sample_point_clouds(model, transform.sampler, 78, count)
        np.testing.assert_array_equal(batch.vertices[indices], v.numpy()[indices])
        np.testing.assert_array_equal(batch.normals[indices], n.numpy()[indices])
    mesh = stages.unpack(stages.pack(context))[1]
    # Export reuses the full mesh's evidence, even when the last cloud
    # sampled during prepare was from a regional crop.
    expected = geometry.Surface(asset)
    monkeypatch.setattr(geometry, "area_probes", lambda *args: pytest.fail("recomputed probes"))
    actual = geometry.Surface(mesh)
    np.testing.assert_array_equal(actual.points, expected.points)
    np.testing.assert_array_equal(actual.weights, expected.weights)
    assert actual.appendages.wing_fraction == expected.appendages.wing_fraction
    if count == 1:
        assert "region" not in mesh.meta
    else:
        assert mesh.meta["region"].global_count == full
