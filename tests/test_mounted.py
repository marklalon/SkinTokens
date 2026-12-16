"""Regional generation for a seated rider, without a model checkpoint."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from src.errors import GenerationError
from src.rig_package import skinning
from src.rig_package.info.asset import Asset
from src.rig_package.skeleton import mounted, validate
from src.server import stages
from src.server.stages import Candidate


def character(*, pairs=(.32, -.32), wings=False, toe_height=0, split=0):
    def box(center, size):
        return trimesh.creation.box(extents=size).apply_translation(center)

    mount = [box([0, 0, .47], [.32, .94, .26])]
    for x in (-.1, .1):
        for y in pairs:
            if split:
                # The toe boxes share only their outer top corners with the leg.
                mount.extend(box([x, y + dy, split / 2], [.06, .04, split])
                             for dy in (-.06, .06))
                mount.append(box([x, y, (.4 + split) / 2], [.06, .16, .4 - split]))
            else:
                mount.append(box([x, y, .2], [.06, .06, .4]))
    if toe_height:
        # Detached pieces lie on the ground in front of the feet.
        mount.extend(box([x, min(pairs) - .12, toe_height / 2], [.06, .04, toe_height])
                     for x in (-.1, .1))
    if len(pairs) == 1:
        # A long tail and a raised head close to the rider's maximum height.
        mount.extend([box([0, .65, .44], [.09, .5, .08]),
                      box([0, -.44, .66], [.12, .12, .52])])
    if wings:
        # The wing tips are higher than the rider. No standing feet are needed.
        for sign in (-1, 1):
            wing = box([0, 0, 0], [1.2, .24, .04])
            wing.apply_transform(trimesh.transformations.rotation_matrix(-sign * .6, [0, 1, 0]))
            mount.append(wing.apply_translation([sign * .56, 0, .84]))
    boots = [box([x, 0, .42], [.08, .09, .36]) for x in (-.18, .18)]
    # Interleave the two groups in upload order. The boots overlap the body.
    parts = [trimesh.util.concatenate([box([0, 0, .79], [.32, .22, .42]), *boots]),
             trimesh.util.concatenate(mount),
             box([0, .11, .66], [.34, .04, .38]), box([0, .49, .43], [.05, .14, .05])]
    shape = trimesh.util.concatenate(parts)
    return Asset.from_data(vertices=np.array(shape.vertices, np.float32),
                           faces=np.asarray(shape.faces), cls="articulation",
                           vertex_bias=np.cumsum([len(p.vertices) for p in parts]),
                           face_bias=np.cumsum([len(p.faces) for p in parts]))


def rows(mesh, layout, *, anchors=(0, 2), wings=False):
    points = [[0, .32, .46], [0, 0, .46], [0, -.32, .46]]
    parents = [-1, 0, 1]
    for anchor in anchors:
        for side in (-1, 1):
            parents.extend([anchor, len(points), len(points) + 1])
            points.extend([[side * .1, points[anchor][1], z] for z in (.4, .22, .04)])
    if wings:
        for side in (-1, 1):
            parents.extend([1, len(points), len(points) + 1])
            points.extend([[side * x, 0, z] for x, z in ((.12, .55), (.56, .84), (1., 1.14))])
    upper = [[0, 0, .6], [0, 0, .75], [0, 0, .94],
             [.16, 0, .54], [.18, 0, .26], [-.16, 0, .54], [-.18, 0, .26]]
    lower_view, upper_view = layout.views(mesh)

    def candidate(index, coords, links, view=None):
        joints = np.array(coords, np.float32)
        if view:
            _, origin, scale = view
            joints = (joints - origin) / scale
        return Candidate(index, joints, np.array(links), [f"j{i}" for i in range(len(links))])

    return (candidate(0, points, parents), candidate(1, points, parents, lower_view),
            candidate(2, upper, [-1, 0, 1, 0, 3, 0, 5], upper_view))


@pytest.mark.parametrize("pairs, anchors, wings", [
    pytest.param((.32, -.32), (0, 2), False, id="quadruped"),
    pytest.param((0,), (1,), False, id="biped-dinosaur"),
    pytest.param((), (), True, id="flying-pterosaur"),
    pytest.param((0,), (1,), True, id="standing-pterosaur"),
])
def test_mounted_join_and_skin_preserve_both_frames_and_instance_order(pairs, anchors, wings):
    mesh = character(pairs=pairs, wings=wings)
    layout = mounted.detect(mesh)
    mesh.meta = {"mounted": layout}
    np.testing.assert_array_equal(layout.rider[mesh.vertex_bias - 1], [True, False, True, False])
    full, mount, rider = rows(mesh, layout, anchors=anchors, wings=wings)
    pred = stages.select_candidate([rider, full, mount], mesh)
    assert pred.quality["regional_legs"] == 2 * len(pairs)
    assert pred.quality["regional_wings"] == 2 * wings
    assert "merge_rider" in pred.quality["repairs"]
    asset = pred.asset
    validate(asset.joints, asset.parents, asset.joint_names)
    split = len(mount.joints)
    assert asset.J == split + len(rider.joints)
    assert asset.parents[split] == 1
    np.testing.assert_allclose(asset.joints[split], [0, 0, .6], atol=1e-6)
    np.testing.assert_array_equal(asset.parents[split + 1:], split + rider.parents[1:])
    assert rider.parents[0] == -1
    skin, stats = skinning.bind_mounted(asset, layout.rider, pred.binding_parts,
                                        mesh.vertex_bias, lambda: None)
    assert stats["failed_blocks"] == 0
    np.testing.assert_allclose(skin.weights.sum(1), 1, atol=1e-6)
    assert np.all((skin.weights == 0) | ((skin.ids >= split) == layout.rider[:, None]))


@pytest.mark.parametrize("failure", ["mount", "rider", "far", "missing_leg"])
def test_bad_local_prediction_can_only_fall_back_to_full(failure):
    mesh = character()
    layout = mounted.detect(mesh)
    mesh.meta = {"mounted": layout}
    full, mount, rider = rows(mesh, layout)
    if failure == "far":
        rider.joints[:, 2] += 1
    elif failure == "missing_leg":
        mount.joints[-3:, 2] += 1
    elif failure == "mount":
        mount.error = "failed"
    else:
        rider.error = "failed"
    pred = stages.select_candidate([full, mount, rider], mesh)
    assert pred.index == 0 and pred.binding_parts is None
    with pytest.raises(GenerationError):
        stages.select_candidate([mount, rider], mesh)


@pytest.mark.parametrize("pairs", [(0,), (-.32, .32)])
@pytest.mark.parametrize("split", [.02, .12, .26])
def test_each_leg_counts_once_even_when_its_toes_join_high_up(pairs, split):
    layout = mounted.detect(character(pairs=pairs, split=split))
    np.testing.assert_allclose(layout.feet, mounted.detect(character(pairs=pairs)).feet, atol=1e-6)


@pytest.mark.parametrize("pairs", [(0,), (-.32, .32)])
@pytest.mark.parametrize("toe_height", [.04, .06, .22])
def test_detached_ground_pieces_do_not_count_as_legs(pairs, toe_height):
    layout = mounted.detect(character(pairs=pairs, toe_height=toe_height))
    np.testing.assert_allclose(layout.feet, mounted.detect(character(pairs=pairs)).feet)


@pytest.mark.parametrize("floor", [.21, 0., -.6])
def test_leg_length_and_slope_do_not_depend_on_the_riders_height(floor):
    mesh = character()
    v = mesh.vertices
    soles = v[:, 2] == 0
    v[soles, 2] = floor
    v[soles, 1] += .08
    layout = mounted.detect(mesh)
    np.testing.assert_allclose(layout.feet[:, 1], [-.24, -.24, .4, .4], atol=1e-6)
    np.testing.assert_allclose(layout.feet[:, 2], floor)


def test_ground_contact_and_a_mirrored_partner_are_both_required():
    mesh = character()
    v = mesh.vertices
    v[(v[:, 0] < 0) & (v[:, 2] == 0), 2] = .15
    assert mounted.detect(mesh) is None
    mesh = character()
    v = mesh.vertices
    v[(v[:, 0] < 0) & (v[:, 2] == 0), 1] += .15
    assert mounted.detect(mesh) is None
    mesh = character()
    v = mesh.vertices
    v[np.isclose(v[:, 2], .4), 2] = .15
    assert mounted.detect(mesh) is None


def test_legs_can_end_flush_with_the_belly():
    mesh = character()
    mesh.vertices[mesh.vertices[:, 2] == .4, 2] = .34
    mesh.vertices = mesh.vertices * 3 + np.array([0, 0, -2], np.float32)
    assert len(mounted.detect(mesh).feet) == 4


def test_mounted_detection_requires_separate_straddling_body_and_support():
    mesh = character()
    mesh.vertices = mesh.vertices * 3 + [4, -3, 1]
    assert mounted.detect(mesh) is not None
    mesh.vertex_bias = np.array([mesh.N])
    assert mounted.detect(mesh) is None
    mesh = character()
    mesh.vertices[:mesh.vertex_bias[0], 2] += .5
    assert mounted.detect(mesh) is None
    mesh = character()
    mesh.vertices[mesh.vertices[:, 1] < 0, 2] += .15
    assert mounted.detect(mesh) is None
    assert mounted.detect(character(pairs=())) is None


@pytest.mark.parametrize("wings", [False, True])
def test_missing_bilateral_branch_rejects_the_composite(wings):
    mesh = character(pairs=(0,), wings=wings)
    layout = mounted.detect(mesh)
    mesh.meta = {"mounted": layout}
    full, mount, rider = rows(mesh, layout, anchors=(1,), wings=wings)
    # Withdraw one leg or one wing while keeping the other pair intact.
    mount.joints[-3:] = mount.joints[1]
    pred = stages.select_candidate([full, mount, rider], mesh)
    assert pred.index == 0 and pred.binding_parts is None


def test_nearest_midline_decoration_cannot_become_the_seat():
    mesh = character()
    layout = mounted.detect(mesh)
    mesh.meta = {"mounted": layout}
    full, mount, rider = rows(mesh, layout)
    _, origin, scale = next(layout.views(mesh))
    mount.joints = np.vstack((mount.joints, ([0, 0, .58] - origin) / scale))
    mount.parents = np.append(mount.parents, 1)
    mount.joint_names.append("decoration")
    pred = stages.select_candidate([full, mount, rider], mesh)
    assert pred.binding_parts and pred.asset.parents[pred.binding_parts[0].asset.J] == 1


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_mounted_sampling_keeps_a_full_fallback_and_batch_budget(monkeypatch, count):
    from src.data.sampler import SamplerMix
    from src.data.seeding import sample_point_clouds
    from src.data.transform import Transform
    from src.rig_package.parser.glb import GlbParser

    asset = character()
    transform = Transform(sampler=SamplerMix(512, 0))
    monkeypatch.setattr(GlbParser, "asset_from_scene", lambda *a, **kw: asset)
    prepared = stages.prepare_batch(SimpleNamespace(instances=[]), "test.glb", 9, transform,
                                    count, stages.Cancellation(), "-", regional_only=True)
    if count < 3:
        assert prepared is None
        return
    batch, context = prepared
    mesh = stages.unpack(stages.pack(context))[1]
    assert batch.vertices.shape == batch.normals.shape == (count, 512, 3)
    (base, _, _), (rider, _, _) = mesh.meta["mounted"].views(mesh)
    for model, start, n in [(asset, 0, 1), (base, 1, 1), (rider, 2, count - 2)]:
        v, normals = sample_point_clouds(model, transform.sampler, 9, n, start_index=start)
        np.testing.assert_array_equal(batch.vertices[start:start + n], v.numpy())
        np.testing.assert_array_equal(batch.normals[start:start + n], normals.numpy())
