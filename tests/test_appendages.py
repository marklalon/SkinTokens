"""Synthetic geometry avoids relying on sample filenames or joint labels."""
import numpy as np
import torch
import trimesh

from src.data.sampler import SamplerMix
from src.data.seeding import sample_point_clouds, seeded_rng, derive_seed
from src.rig_package import skinning
from src.rig_package.appendages import sampling_regions
from src.rig_package.info.asset import Asset
from src.rig_package.skeleton import validate
from src.rig_package.skeleton.completion import _chain
from src.rig_package.skeleton.geometry import Surface
from src.rig_package.skeleton.repair import complete_prediction
from src.rig_package.skeleton.scoring import rank, score_appendages
from src.server.stages import Candidate, select_candidate


def mesh(parts):
    shape = trimesh.util.concatenate(parts)
    # Separate indices per triangle, as on a mesh with many UV seams.
    vertices = shape.triangles.reshape(-1, 3).astype(np.float32)
    return Asset.from_data(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3))


def wings(width=.3):
    return mesh([trimesh.creation.box([.23, .8, .9])] + [
        trimesh.creation.box([.8, width, .004]).apply_translation([sign * .6, 0, 0])
        for sign in [-1, 1]])


def test_wing_sampling_reproducible_budget_and_normal_alignment():
    asset = wings()
    sampler = SamplerMix(12000, 0)
    (mask, share), = sampling_regions(asset.vertices, asset.faces)
    assert .15 < share <= .3
    assert np.all(np.abs(asset.vertices[asset.faces[mask]].mean(1)[:, 0]) > .25)
    pts, normals = sample_point_clouds(asset, sampler, 73, 2)
    again, _ = sample_point_clouds(asset, sampler, 73, 1)
    assert pts.shape == normals.shape == (2, 12000, 3)
    assert torch.equal(pts[:1], again) and not torch.equal(pts[0], pts[1])
    for block in pts[0].chunk(4):
        assert .4 < (block[:, 0].abs() > .25).float().mean() < .6
    center = torch.zeros_like(pts)
    center[:, :, 0] = torch.where(pts[:, :, 0].abs() > .15, pts[:, :, 0].sign() * .6, 0.)
    assert torch.all(((pts - center) * normals).sum(-1) > 0)


def test_ordinary_mesh_preserves_original_sampling_and_dominant_wings_get_no_boost():
    body = mesh([trimesh.creation.box()])
    sampler = SamplerMix(500, 0)
    pts, normals = sample_point_clouds(body, sampler, 123, 1)
    with seeded_rng(derive_seed(123, 0)):
        original = sampler.sample(body)
    np.testing.assert_array_equal(pts[0].numpy(), original.sampled_vertices.astype('f'))
    np.testing.assert_array_equal(normals[0].numpy(), original.sampled_normals.astype('f'))
    broad = wings(1.)
    assert not sampling_regions(broad.vertices, broad.faces)


def scores(asset, tips):
    rows = [Candidate(i, np.array([[0, 0, 0], *points], np.float32),
                      np.array([-1] + [0] * len(points)), list(map(str, range(len(points) + 1))))
            for i, points in enumerate(tips)]
    surface, ranked, _ = rank(asset, rows, lambda: None)
    score_appendages(surface, ranked)
    return [r.parts for r in sorted(ranked, key=lambda r: r.index)]


def test_wing_matching_needs_distinct_supported_terminals_on_both_sides():
    tips = [[x, y, 0] for x in [-.8, .8] for y in [-.12, 0, .12]]
    values = scores(wings(), [tips, tips[:3], [tips[0], tips[3]] * 4,
                              [[x, y, .5] for x, y, _ in tips], tips + [[.65, 0, 0]]])
    full, missing, repeated, outside, uneven = [r["wings"] for r in values]
    assert full > uneven > repeated > missing == outside == 0


def test_thin_component_sampling_and_one_to_one_tip_matching():
    tips = [[x, y, -.36] for x in [-.065, .065] for y in [-.18, 0, .18]]
    asset = mesh([trimesh.creation.box([.2, .7, .16])] + [
        trimesh.creation.cylinder(.002, segment=[[x, y, -.08], [x, y, z]])
        for x, y, z in tips])
    (mask, share), = sampling_regions(asset.vertices, asset.faces)
    assert share == 1 / 6
    assert asset.vertices[asset.faces[mask], 2].max() <= -.079
    full, missing = scores(asset, [tips, tips[:-1] + [tips[0]]])
    assert full["legs"] == 1 and missing["legs"] == 5 / 6


def insect(asymmetric=False):
    parts = [trimesh.creation.box([.11, .46, .14])]
    for sign in (-1, 1):
        for y in (-.1, 0, .1):
            x = .11 if asymmetric and sign == 1 and y == 0 else sign * .04
            parts.append(trimesh.creation.cylinder(.004, segment=[[x, y, -.07], [x, y, -.37]]))
        # Two independent panels per side, each with two almost coincident layers.
        for y in (-.1, .1):
            for z in (.03, .034):
                parts.append(trimesh.creation.box([.94, .16, .001]).apply_translation([sign * .53, y, z]))
    return mesh(parts)


def crossed():
    points = [[0, 0, 0], [0, -.1, 0], [0, .1, 0], [0, .2, 0],
              [.04, 0, -.07], [.04, 0, -.33], [-.04, .1, -.36], [.73, -.1, .03]]
    return Candidate(0, np.array(points, np.float32), np.array([-1, 0, 0, 2, 0, 4, 5, 1]),
                     ["leg_0", "thorax", "body", "tail", "a", "b", "c", "d"])


def test_surface_samples_keep_thin_legs_and_panels_without_changing_clouds():
    asset = insect()
    sampler = SamplerMix(1024, 0)
    reference = sample_point_clouds(asset, sampler, 73, 2)
    expected = select_candidate([crossed()], asset)
    asset.meta = {}
    sampled = sample_point_clouds(asset, sampler, 73, 2, export_meta=asset.meta)
    assert all(torch.equal(a, b) for a, b in zip(sampled, reference))
    features = Surface(asset).appendages
    assert len(features.legs) == 6 and len(features.panels) == 4
    actual = select_candidate([crossed()], asset)
    assert actual.quality == expected.quality
    np.testing.assert_array_equal(actual.asset.joints, expected.asset.joints)
    np.testing.assert_array_equal(actual.asset.parents, expected.asset.parents)


def test_completes_independent_legs_and_panels_without_touching_the_body():
    asset, row = insect(), crossed()
    result = select_candidate([row], asset)
    rig = result.asset
    assert {"complete_legs", "complete_panels"} <= set(result.quality["repairs"])
    validate(rig.joints, rig.parents, rig.joint_names)
    assert len(set(rig.joint_names)) == rig.J
    np.testing.assert_array_equal(rig.joints[:4], row.joints[:4])
    np.testing.assert_array_equal(rig.parents[:4], row.parents[:4])
    ends = np.flatnonzero(np.bincount(rig.parents[1:], minlength=rig.J) == 0)
    feet = [i for i in ends if rig.joints[i, 2] < -.35]
    panels = [i for i in ends if abs(rig.joints[i, 0]) > .8]
    assert len(feet) == 6 and len(panels) == 4 and len(ends) == 11
    visited = set()
    for leaf in feet + panels:
        i = leaf
        while i >= 4:
            assert i not in visited
            visited.add(i)
            assert rig.joints[i, 0] * rig.joints[leaf, 0] > 0
            i = rig.parents[i]
        assert i in (0, 1, 2)
    assert len(visited) == rig.J - 4
    # Once centered, even the offline path should leave the weights alone.
    rig.skin = np.ones((rig.N, rig.J), np.float32) / rig.J
    again, edits = complete_prediction(rig, Surface(asset))
    assert not edits and again is rig


def test_completion_needs_paired_geometry_and_a_nearby_trunk():
    asymmetric = Surface(insect(asymmetric=True)).appendages
    assert len(asymmetric.tips) == 6 and not asymmetric.legs and not asymmetric.panels
    row = crossed()
    row.joints[:, 0] += .2
    result = select_candidate([row], insect())
    assert not any(name.startswith("complete_") for name in result.quality["repairs"])


def test_local_completion_preserves_supported_forks_and_custom_chains():
    mesh = insect()
    surface = Surface(mesh)
    rig = select_candidate([crossed()], mesh).asset
    ends = np.flatnonzero(np.bincount(rig.parents[1:], minlength=rig.J) == 0)
    wings = ends[abs(rig.joints[ends, 0]) > .8]
    legs = ends[rig.joints[ends, 2] < -.35]
    # A second supported rib on each wing and a toe on one foot.
    extra = np.r_[wings, legs[:1]]
    points = rig.joints[extra].copy()
    points[:4, 1] += .04
    points[4, 1] += .004
    row = Candidate(0, np.vstack((rig.joints, points)), np.r_[rig.parents, rig.parents[extra]],
                    rig.joint_names + ["rib0", "rib1", "rib2", "rib3", "toe"])
    _, (original,), _ = rank(mesh, [row], lambda: None)
    assert complete_prediction(original.asset, surface)[1] == []
    # Break just one of the other legs. All named fingers must survive.
    original.asset.joints[legs[-1], 2] += .06
    result, edits = complete_prediction(original.asset, surface)
    assert edits == ["complete_legs"]
    for name in row.joint_names[-5:] + [row.joint_names[legs[1]]]:
        a, b = original.asset.joint_names.index(name), result.joint_names.index(name)
        np.testing.assert_array_equal(result.joints[b], original.asset.joints[a])
        assert result.joint_names[result.parents[b]] == row.joint_names[row.parents[a]]


def test_adaptive_chains_keep_bends_and_split_long_spans():
    straight = np.linspace([0., 0, 0], [0., 0, -.12], 17)
    bent = straight.copy()
    bent[:, 0] = .03 * np.maximum(0, 1 - abs(np.arange(17) - 5) / 5)
    short = _chain(straight, 1., False)
    assert len(short) < len(_chain(straight * 3, 1., False))
    curved = _chain(bent, 1., False)
    assert len(curved) > len(short)
    assert np.any(np.all(curved == bent[5], axis=1))


def test_fluttering_panels_have_one_root_and_one_leaf_each():
    mesh = insect()
    full = select_candidate([crossed()], mesh).asset
    row = Candidate(0, full.joints, full.parents, full.joint_names)
    for species in ("Winged", "Quadruped,Fluttering", None):
        result = select_candidate([row], mesh, species=species)
        assert result.asset.J == full.J
    for species in ("Winged, Fluttering", "winged,fluttering"):
        result = select_candidate([row], mesh, species=species)
        rig = result.asset
        wings = [i for i, n in enumerate(rig.joint_names) if n.startswith("wing_")]
        assert len(wings) == 8
        assert sum(n.startswith("leg_") for n in rig.joint_names) == sum(
            n.startswith("leg_") for n in full.joint_names)
        for root, tip in np.reshape(wings, (4, 2)):
            assert rig.parents[root] < 4 and rig.parents[tip] == root
            assert (rig.parents == root).sum() == 1 and not (rig.parents == tip).any()
            span = 1 - abs(rig.joints[root, 0])
            assert .3 < np.linalg.norm(rig.joints[tip] - rig.joints[root]) / span < .5
        assert "incomplete_wing_coverage" not in result.quality["warnings"]
        assert complete_prediction(rig, Surface(mesh, species=species))[1] == []


def test_fluttering_limits_decoded_fans_even_without_panel_guides():
    asset = wings()
    points = [[0, 0, 0], [.14, 0, 0], [.36, 0, 0], [.8, -.12, 0], [.9, 0, 0],
              [.8, .12, 0], [-.14, 0, 0], [-.36, 0, 0], [-.9, 0, 0],
              [.06, 0, -.1], [.12, 0, -.2], [.16, 0, -.4]]
    row = Candidate(0, np.array(points, np.float32), np.array([-1, 0, 1, 2, 2, 2, 0, 6, 7, 0, 9, 10]),
                    [f"unknown_{i}" for i in range(len(points))])
    surface, (old,), _ = rank(asset, [row], lambda: None, species="Winged,Fluttering")
    assert not surface.appendages.panels
    rig, edits = complete_prediction(old.asset, surface)
    assert edits == ["limit_fluttering", "place_wing_helpers"]
    assert rig.parents.tolist() == [-1, 0, 1, 0, 3, 0, 5, 6]
    np.testing.assert_array_equal(rig.joints[[0, 1, 3, 5, 6, 7]], row.joints[[0, 1, 6, 9, 10, 11]])
    np.testing.assert_allclose(rig.joints[[2, 4], 0], [.484, -.484], atol=.005)
    assert complete_prediction(rig, surface)[1] == []
    skin, _ = skinning.bind(rig, surface, None, lambda: None)
    assert not np.isin(skin.ids[skin.weights > 0], [2, 4]).any()


def test_fore_and_hind_wings_use_disjoint_weights_across_layers_and_seams():
    mesh = insect()
    for species in ("Winged, Fluttering", None):
        surface = Surface(mesh, species=species)
        rig = select_candidate([crossed()], mesh, species=species).asset
        # The panel assignment also works before the joints have semantic names.
        rig.joint_names = [f"unknown_{i}" for i in range(rig.J)]
        skin, _ = skinning.bind(rig, surface, None, lambda: None)
        used = set()
        for side in (-1, 1):
            for front in (-1, 1):
                x, y, z = mesh.vertices.T
                rows = (x * side > .055) & (y * front > 0) & (z > .02) & (z < .04)
                assert z[rows].min() < .031 and z[rows].max() > .033
                active = set(skin.ids[rows][skin.weights[rows] > 0])
                assert active and used.isdisjoint(active)
                used.update(active)
                for i in active:
                    assert rig.joints[i, 0] * side > 0 and rig.joints[i, 1] * front > 0
                if species:
                    root, = active
                    tip, = np.flatnonzero(rig.parents == root)
                    assert tip not in skin.ids[skin.weights > 0]
                    assert (skin.weights[rows, 0] == 1).all()
                else:
                    assert len(active) > 1


def test_fluttering_prunes_floating_tips_before_tracing_an_antenna():
    mesh = insect()
    species = "Winged, Fluttering"
    rig = select_candidate([crossed()], mesh, species=species).asset
    extra = [[.04, -.15, .04], [.08, -.2, .05], [.13, -.25, .07],
             [.72, -.12, .45], [.73, .11, -.33]]
    row = Candidate(0, np.vstack((rig.joints, extra)),
                    np.r_[rig.parents, 1, rig.J, rig.J + 1, rig.J + 2, rig.J + 2],
                    rig.joint_names + ["a", "b", "c", "bad1", "bad2"])
    surface, (source,), _ = rank(mesh, [row], lambda: None, species=species)
    result, edits = complete_prediction(source.asset, surface)
    assert "limit_fluttering" in edits
    assert result.joint_names[-3:] == ["a", "b", "c"]
    np.testing.assert_array_equal(result.joints, source.asset.joints[:-2])
    np.testing.assert_array_equal(result.parents, row.parents[:-2])


def test_offline_replacement_invalidates_only_the_new_rigs_weights():
    asset, row = insect(), crossed()
    surface, (old,), _ = rank(asset, [row], lambda: None)
    old.asset.skin = np.ones((asset.N, old.asset.J), np.float32) / old.asset.J
    new, edits = complete_prediction(old.asset, surface)
    assert edits and new.skin is None
    assert old.asset.skin.shape[1] == old.asset.J == len(row.parents)
    np.testing.assert_array_equal(old.asset.parents, row.parents)


def test_fan_requires_a_verified_plane_and_preserves_real_branches():
    asset = wings()
    points = [[0, 0, 0], [.14, 0, 0], [.36, 0, 0], [.8, -.12, 0], [.9, 0, 0],
              [.8, .12, 0], [-.14, 0, 0], [-.36, 0, 0], [-.9, 0, 0]]
    row = Candidate(0, np.array(points, np.float32), np.array([-1, 0, 1, 2, 2, 2, 0, 6, 7]),
                    list(map(str, range(len(points)))))
    surface, (old,), _ = rank(asset, [row], lambda: None)
    surface.axis = None
    assert complete_prediction(old.asset, surface)[1] == []
    surface.axis = 0
    rig, edits = complete_prediction(old.asset, surface)
    assert edits == ["mirror_fan"]
    np.testing.assert_array_equal(rig.joints[:9], row.joints)
    assert rig.joint_names[:9] == row.joint_names
    np.testing.assert_allclose(rig.joints[-2:], row.joints[[3, 5]] * [-1, 1, 1])
    assert rig.parents[-2:].tolist() == [7, 7]
    one_side = old.asset
    one_side.delete_joints([6, 7, 8])
    mirrored, edits = complete_prediction(one_side, surface)
    assert edits == ["mirror_fan"]
    assert mirrored.parents[-5:].tolist() == [0, 6, 7, 7, 7]
    np.testing.assert_allclose(mirrored.joints[-5:], row.joints[1:6] * [-1, 1, 1])
    _, (old,), _ = rank(asset, [row], lambda: None)
    old.asset.joints[-1, 2] = -.25
    assert complete_prediction(old.asset, surface)[1] == []
    # A donor with a branch folding back onto the sheet is unsafe even
    # though its endpoints and the entire branch lie on the wing.
    _, (old,), _ = rank(asset, [row], lambda: None)
    old.asset.joints[2, 0] = .86
    assert complete_prediction(old.asset, surface)[1] == []
