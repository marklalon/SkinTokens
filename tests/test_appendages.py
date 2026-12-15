"""Synthetic geometry avoids relying on sample filenames or joint labels."""
import numpy as np
import torch
import trimesh

from src.data.sampler import SamplerMix
from src.data.seeding import sample_point_clouds, seeded_rng, derive_seed
from src.rig_package.appendages import sampling_regions
from src.rig_package.info.asset import Asset
from src.rig_package.skeleton.scoring import rank, score_appendages
from src.server.stages import Candidate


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
