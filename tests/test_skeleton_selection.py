"""Fixed CPU candidates. No checkpoint, GPU, or example files required."""
import json

import numpy as np
import pytest
import trimesh

from src.errors import GenerationError
from src.rig_package.info.asset import Asset
from src.rig_package.skeleton import repair as repair_module
from src.rig_package.skeleton.geometry import nearest_bones
from src.rig_package.skeleton.repair import repair
from src.rig_package.skeleton.scoring import rank
from src.server import stages
from src.server.stages import Candidate, pack
from src.server.worker import Cancellation, GenerationCancelled


def candidate(index, points, parents):
    return Candidate(index, np.array(points, np.float32), np.array(parents),
                     [f"joint{i}" for i in range(len(points))])


def mesh_of(shape):
    return Asset.from_data(vertices=np.asarray(shape.vertices, np.float32),
                           faces=np.asarray(shape.faces), path="test.glb")


@pytest.fixture
def trunk():
    return mesh_of(trimesh.creation.box(extents=[2, .25, .25]))


def ranking(mesh, *rows):
    return rank(mesh, rows, Cancellation().raise_if_cancelled)


def test_octopus_coverage_beats_equal_tip_count_and_missing_arm():
    angles = np.arange(8) * np.pi / 4
    tips = np.stack([np.cos(angles), np.sin(angles), np.zeros(8)], axis=1)
    mesh = mesh_of(trimesh.util.concatenate([
        trimesh.creation.cylinder(radius=.05, segment=[tip * .1, tip]) for tip in tips]))
    # Three candidates report eight leaves. Only one visits all eight arms.
    rows = []
    for i, arms in enumerate([range(7), [0, 1, 2, 3, 4, 5, 6, 0], range(8),
                              [0, 1, 2, 3, 4, 5, 7, 0]]):
        points = np.vstack([np.zeros(3), tips[list(arms)] * .96])
        if i in (1, 3):
            points[-1] *= .95
        rows.append(candidate(i, points, [-1] + [0] * len(arms)))
    _, ranked, _ = ranking(mesh, *reversed(rows))
    best = ranked[0]
    assert best.index == 2
    assert all(best.parts["coverage"] > r.parts["coverage"] for r in ranked[1:])
    result = stages.select_candidate(rows, mesh)
    assert result.index == 2 and result.asset.J == 9
    np.testing.assert_array_equal(result.asset.parents, rows[2].parents)


def test_wolf_repeated_branches_do_not_inflate_coverage_or_volume(trunk):
    points = [[-.9, 0, 0], [0, 0, 0], [.9, 0, 0]]
    simple = candidate(0, points, [-1, 0, 1])
    repeated = candidate(3, points + [points[-1]] * 36, [-1, 0, 1] + [1] * 36)
    _, (winner, other), _ = ranking(trunk, repeated, simple)
    assert winner.index == 0
    assert other.redundant >= 36 and other.parts["topology"] < winner.parts["topology"]
    for part in ("coverage", "volume"):
        assert other.parts[part] == pytest.approx(winner.parts[part])


def test_trex_merges_shared_starts_and_repeated_chain_keeps_both_branches(trunk):
    # The three copies of the shared start are a leaf and two forks.
    # The positive branch has a duplicated chain and a coincident leaf.
    points = [[-.9, 0, 0], [0, 0, 0], [0, 0, 0], [.5, .05, 0], [.9, .09, 0],
              [0, 0, 0], [.5, -.05, 0], [.9, -.09, 0], [.5, .05, 0], [.9, .09, 0],
              [.9, .09, 0]]
    row = candidate(0, points, [-1, 0, 0, 2, 3, 0, 5, 6, 5, 8, 3])
    surface, ranked, _ = ranking(trunk, row)
    before = ranked[0]
    after, edits = repair(surface, before, ranked, lambda: None)
    assert "merge" in edits and after.score > before.score
    assert after.asset.parents.tolist() == [-1, 0, 1, 2, 1, 4]
    assert after.asset.joint_names == ["joint0", "joint1", "joint3", "joint4", "joint6", "joint7"]
    assert before.asset.J == 11
    np.testing.assert_array_equal(before.asset.joints, row.joints)
    np.testing.assert_array_equal(before.asset.parents, row.parents)


def test_collapses_zero_link_but_keeps_short_finger(trunk):
    row = candidate(0, [[-.9, 0, 0], [-.9, 0, 0], [.89, 0, 0], [.9, 0, 0]], [-1, 0, 1, 2])
    result = stages.select_candidate([row], trunk)
    assert result.asset.joint_names == ["joint0", "joint2", "joint3"]
    assert result.asset.parents.tolist() == [-1, 0, 1]
    assert "collapse" in result.quality["repairs"]


def test_collapse_and_newly_exposed_duplicates_are_one_edit(trunk):
    row = candidate(1, [[-.9, 0, 0], [0, 0, 0], [0, 0, 0], [.9, 0, 0], [.9, 0, 0]],
                    [-1, 0, 1, 2, 1])
    result = stages.select_candidate([row], trunk)
    assert result.asset.parents.tolist() == [-1, 0, 1]
    assert result.quality["repairs"][:2] == ["collapse", "merge"]


@pytest.mark.parametrize("defect", ["nan", "cycle", "lost_tip", "no_gain", "failed_edit"])
def test_rejected_edit_rolls_back_both_topology_and_coordinates(monkeypatch, trunk, defect):
    row = candidate(0, [[-.9, 0, 0], [0, 0, 0], [.9, 0, 0]], [-1, 0, 1])
    surface, ranked, _ = ranking(trunk, row)

    def bad_edit(asset, surface):
        if defect == "nan":
            asset.joints[1] = np.nan
        elif defect == "cycle":
            asset.parents[1] = 2
        elif defect == "lost_tip":
            asset.delete_joints([2])
        elif defect == "failed_edit":
            asset.delete_joints([2])
            raise GenerationError("unusable edit")
        else:
            asset.joints[:] = asset.joints[::-1].copy()

    monkeypatch.setattr(repair_module, "_EDITS", [bad_edit])
    selected, edits = repair(surface, ranked[0], ranked, lambda: None)
    assert selected is ranked[0] and not edits
    np.testing.assert_array_equal(selected.asset.parents, [-1, 0, 1])
    np.testing.assert_allclose(selected.asset.joints[:, 0], [-.9, 0, .9])
    assert selected.asset.joint_names == ["joint0", "joint1", "joint2"]


def test_missing_evidence_and_invalid_rows(trunk):
    mesh = Asset.from_data(vertices=trunk.vertices, faces=trunk.faces[:1])
    points = [[-.9, 0, 0], [.9, 0, 0]]
    good = candidate(2, points, [-1, 0])
    bad = [candidate(0, points, [-1, -1]), Candidate(1, error="missing EOS"),
           candidate(3, [[0, 0, 0], [1e-6, 0, 0]], [-1, 0]),
           candidate(4, [[0, 0, 0], [np.inf, 0, 0]], [-1, 0])]
    _, (only,), excluded = ranking(mesh, good, *bad)
    assert set(excluded) == {0, 1, 3, 4} and only.index == 2
    assert only.parts["consensus"] is None and only.parts["volume"] is None
    assert "uncertain_volume" in only.warnings
    assert 0 <= only.score <= 100
    with pytest.raises(GenerationError, match="no valid"):
        ranking(mesh, *bad)


def test_low_confidence_still_delivered(trunk):
    row = candidate(0, [[0, 2, 0], [1, 2, 0]], [-1, 0])
    prediction = stages.select_candidate([row], trunk)
    assert prediction.quality["confidence"] == "low"
    assert "incomplete_limb_coverage" in prediction.quality["warnings"]
    json.dumps(prediction.quality, allow_nan=False)


def test_reliable_sections_guide_bounded_centering_and_extension(trunk):
    row = candidate(0, [[-.9, 0, 0], [0, .06, 0], [.7, 0, 0]], [-1, 0, 1])
    surface, (initial,), _ = ranking(trunk, row)
    assert surface.volume_confidence > .5
    asset = initial.asset
    repair_module._center(asset, surface)
    assert 0 < .06 - asset.joints[1, 1] <= .008 * surface.scale + 1e-6
    repair_module._extend(asset, surface)
    assert 0 < asset.joints[-1, 0] - .7 <= .008 * surface.scale + 1e-6
    np.testing.assert_array_equal(asset.joints[0], row.joints[0])


def test_same_batch_fallback_and_error_isolation(monkeypatch, trunk):
    rows = [candidate(i, [[-.9, 0, 0], [.9, 0, 0]], [-1, 0]) for i in (3, 1)]
    payload = pack((None, trunk, None, None)), pack(rows)
    params = dict(stage="export", seed=42, skeleton_only=True)
    seen = []

    def export(preds, *args, **kwargs):
        seen.append(preds[0].index)
        if len(seen) == 1:
            raise GenerationError("unusable skeleton")
        return [b"one"]

    monkeypatch.setitem(stages.STAGES, "export", export)
    (data, meta), = stages.run_job(params, payload, Cancellation())
    assert data == b"one" and 0 <= meta["quality"]["score"] <= 100
    assert seen == [1, 3]

    def fail(*args, **kwargs):
        raise RuntimeError("worker failure")

    monkeypatch.setitem(stages.STAGES, "export", fail)
    with pytest.raises(RuntimeError, match="worker failure"):
        stages.run_job(params, payload, Cancellation())


def test_repair_all_before_selection_keeps_repaired_fallback(trunk):
    short = candidate(0, [[-.7, 0, 0], [0, 0, 0], [.7, 0, 0]], [-1, 0, 1])
    full = candidate(1, [[-.9, 0, 0], [0, 0, 0]] + [[.9, 0, 0]] * 8, [-1, 0] + [1] * 8)
    assert ranking(trunk, short, full)[1][0].index == 0
    for rows in ([short, full], [full, short]):
        predictions = list(stages._predictions(rows, trunk, Cancellation(), "-"))
        winner, fallback = [pred for pred, _ in predictions]
        assert winner.index == 1 and winner.asset.J == 3
        assert "merge" in winner.quality["repairs"]
        assert fallback.index == 0
        assert winner.quality["score"] > fallback.quality["score"]
    assert len(full.joints) == 10


def test_mirrored_chain_becomes_siblings_and_keeps_descendants(trunk):
    # Coordinates relative to a central head, with arbitrary model-generated names.
    row = candidate(0, [[.004, .08, 0], [.004, 0, 0], [.043, -.023, .047],
                        [-.035, -.023, .047], [-.06, -.04, .08]], [-1, 0, 1, 2, 3])
    result = stages.select_candidate([row], trunk)
    assert result.asset.parents.tolist() == [-1, 0, 1, 1, 3]
    assert "split_mirrored_links" in result.quality["repairs"]
    assert row.parents.tolist() == [-1, 0, 1, 2, 3]


def test_redundant_cross_link_tip_merges_into_existing_sibling(trunk):
    row = candidate(0, [[0, 0, 0], [.04, 0, .05], [-.04, 0, .05], [-.04, 0, .05]],
                    [-1, 0, 0, 1])
    result = stages.select_candidate([row], trunk)
    assert result.asset.parents.tolist() == [-1, 0, 0]
    assert result.asset.joint_names == row.joint_names[:3]
    assert "prune_duplicate_tips" in result.quality["repairs"]


def test_crossing_chain_requires_mirror_and_midline_evidence(trunk):
    row = candidate(0, [[0, 0, 0], [.04, 0, .05], [-.04, .05, .05]], [-1, 0, 1])
    surface, (result,), _ = ranking(trunk, row)
    assert not repair_module.split_mirrored_links(result.asset, surface)
    result.asset.joints[2, 1] = 0
    surface.axis = None
    assert not repair_module.split_mirrored_links(result.asset, surface)
    surface.axis = 0
    result.asset.joints[0, 0] = .03
    assert not repair_module.split_mirrored_links(result.asset, surface)
    np.testing.assert_array_equal(result.asset.parents, [-1, 0, 1])


def test_scoring_and_repair_honor_cancellation(trunk):
    row = candidate(0, [[-.9, 0, 0], [.9, 0, 0]], [-1, 0])
    surface, ranked, _ = ranking(trunk, row)
    cancel = Cancellation()
    cancel.cancel()
    with pytest.raises(GenerationCancelled):
        rank(trunk, [row], cancel.raise_if_cancelled)
    with pytest.raises(GenerationCancelled):
        repair(surface, ranked[0], ranked, cancel.raise_if_cancelled)


def test_distance_to_segment_interior_and_endpoints_with_zero_edge():
    points = np.array([[-2, 0, 0], [0, .5, 0], [1.2, 0, 0]])
    joints = np.array([[-1, 0, 0], [-1, 0, 0], [1, 0, 0]])
    distances, _ = nearest_bones(points, joints, np.array([-1, 0, 1]))
    np.testing.assert_allclose(distances, [1, .5, .2])


def test_nearest_bones_preserves_first_tie_across_point_blocks():
    rng = np.random.default_rng(42)
    points = rng.normal(size=(4097, 3))
    joints = rng.normal(size=(19, 3))
    joints[2] = joints[1]  # two identical edges from the root
    parents = np.r_[-1, np.zeros(18, dtype=int)]
    points[::500] = joints[1]
    distances, ends = nearest_bones(points, joints, parents)
    delta = joints[1:] - joints[0]
    t = ((points - joints[0]) @ delta.T / (delta * delta).sum(1)).clip(0, 1)
    closest = joints[0] + t[:, :, None] * delta
    reference = np.linalg.norm(points[:, None] - closest, axis=2)
    np.testing.assert_array_equal(ends, reference.argmin(1) + 1)
    np.testing.assert_allclose(distances, reference.min(1), atol=1e-7)
