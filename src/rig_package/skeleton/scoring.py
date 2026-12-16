"""Deterministic skeleton ranking. Scores and thresholds are initial heuristics."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from src.errors import GenerationError
from ..info.asset import Asset
from . import validate
from .chains import central_detours, exterior_depth
from .geometry import Surface, distinct_tips, nearest_bones, norm, unit


WEIGHTS = dict(coverage=30, volume=20, topology=20, chain=15, symmetry=10, consensus=5)


def _match(joints, directions, other, other_directions, scale):
    """Match both position and incoming direction, allowing different joint counts."""
    d = cdist(joints, other) / (.045 * scale)
    d += .35 * cdist(directions, other_directions)
    return float(1 - np.minimum(d.min(axis=1), 1).mean())


def _symmetry(surface, edges):
    """Mirror unique segments. A chain can start at either end of a symmetric mesh."""
    if surface.axis is None:
        return None
    mirrored = edges.copy()
    axis = surface.axis
    mirrored[:, :, axis] = 2 * surface.center[axis] - edges[:, :, axis]
    # Match endpoints in both orders, so the root location cannot flip the score.
    targets = np.concatenate((edges, edges[:, ::-1]))
    distances = cdist(mirrored.reshape(-1, 6), targets.reshape(-1, 6))
    return float(1 - np.minimum(distances.min(1) / (.065 * surface.scale), 1).mean())


def _chain_fit(parents, lengths, directions, degrees, eps):
    # Do not compare a branch to the trunk as a continuation of the trunk.
    idx = np.where((parents > 0) & (degrees[parents] == 1)
                   & (lengths > eps) & (lengths[parents] > eps))[0]
    if not len(idx):
        return None
    prev = parents[idx]
    ratio = lengths[idx] / lengths[prev]
    jump = np.clip(np.abs(np.log2(ratio)) - 1, 0, 1)
    turn = np.clip(1 - (directions[idx] * directions[prev]).sum(1), 0, 1)
    return float(1 - np.mean(.45 * jump + .55 * turn))


def _repeated_segments(joints, parents, lengths, directions, degrees, scale):
    """Two distant forks can both decode the same long limb with different tips."""
    repeated = np.zeros(len(parents), bool)
    long = np.flatnonzero(lengths > .075 * scale)
    if len(long) < 2:
        return repeated
    mid = (joints[long] + joints[parents[long]]) * .5
    i, j = np.nonzero(np.tril(cdist(mid, mid) < .015 * scale, -1))
    if not len(i):
        return repeated
    # Follow each unbranched run to its attachment. Parallel siblings,
    # subdivisions of one chain and isolated crossing points are fine.
    fork = np.zeros(len(parents), int)
    for child, parent in enumerate(parents[1:], 1):
        fork[child] = parent if degrees[parent] > 1 else fork[parent]
    i, j = long[i], long[j]
    apart = norm(joints[fork[i]] - joints[fork[j]]) > .1 * scale
    aligned = norm(directions[i] - directions[j]) < .25
    repeated[i[apart & aligned]] = True
    return repeated


def _wing_fit(points, tree, *, fluttering=False):
    """Reward separated, mirrored terminals supported by the lateral sheets."""
    near_sheet = tree.query(points)[0] < .045
    sides = []
    for sign in (-1, 1):
        tips = points[near_sheet & (sign * points[:, 0] > .175)]
        if not len(tips):
            return 0.
        sides.append(distinct_tips(tips))
    left, right = sides
    distances = cdist(left * [-1, 1, 1], right)
    rows, cols = linear_sum_assignment(np.minimum(distances, .04))
    matched = int(np.sum(distances[rows, cols] < .04))
    # Use intersection over union so a complete pair of fans beats a fan
    # with extra branches on one side. Cap the reward for adding more pairs.
    balance = matched / (len(left) + len(right) - matched)
    return min(matched / (1 if fluttering else 3), 1.) * balance


def _tip_fit(targets, ends, scale):
    dist = cdist(targets, ends) / scale
    rows, cols = linear_sum_assignment(np.minimum(dist, .04))
    return float(np.sum(dist[rows, cols] < .04) / len(targets))


def _path_fit(paths, asset, tolerance):
    """Short or crossed chains can pass the tip test but miss a bend."""
    distances, _ = nearest_bones(np.vstack(paths), asset.joints, asset.parents)
    worst = distances.reshape(len(paths), -1).max(1)
    return float(np.clip(2 - worst / tolerance, 0, 1).mean())


def score_appendages(surface, results):
    """Include local evidence only after all candidates have been repaired."""
    features = surface.appendages
    if not features.wing_fraction and features.tips is None:
        return
    tree = cKDTree((surface.points - surface.center) / surface.scale)
    for result in results:
        asset = result.asset
        leaf = np.bincount(asset.parents[1:], minlength=asset.J) == 0
        ends = asset.joints[leaf]
        total, weight = result.score, 100
        if features.wing_fraction:
            if features.panels:
                targets = np.stack(features.panels)[:, -1]
                fit = _tip_fit(targets, ends, surface.scale)
                paths = features.panels
                if surface.fluttering:
                    paths = [np.linspace(p[0], p[-1], len(p)) for p in paths]
                fit *= _path_fit(paths, asset, .02 * surface.scale)
                # A second, floating chain below a membrane is not an
                # extra supported rib, even when all four tips are present.
                normalized = (ends - surface.center) / surface.scale
                outer = normalized[abs(normalized[:, 0]) > .175]
                floating = np.sum(tree.query(outer)[0] > .045)
                fit *= len(paths) / (len(paths) + floating)
            else:
                fit = _wing_fit((ends - surface.center) / surface.scale, tree,
                                fluttering=surface.fluttering)
            result.parts["wings"] = fit
            total += 18 * fit
            weight += 18
            if fit == 0 or (features.panels and fit < 1):
                result.warnings.append("incomplete_wing_coverage")
        if features.tips is not None:
            # One nearby leaf cannot account for multiple adjacent feet.
            fit = _tip_fit(features.tips, ends, surface.scale)
            result.parts["legs"] = fit
            if features.legs:
                trace = _path_fit(features.legs, asset, .005 * surface.scale)
                result.parts["leg_paths"] = trace
                fit *= .5 + .5 * trace
            total += 15 * fit
            weight += 15
            if fit < 1:
                result.warnings.append("incomplete_leg_coverage")
        result.score = 100 * total / weight


@dataclass
class Evaluation:
    index: int
    asset: Asset
    distances: np.ndarray
    directions: np.ndarray
    owners: np.ndarray
    parts: dict
    redundant: int
    short: int
    score: float = 0.
    warnings: list[str] = field(default_factory=list)

    @property
    def chain_defect(self):
        return self.parts["detour_depth"] + self.parts["exterior_depth"]

    @property
    def key(self):
        return (self.chain_defect > 0, -self.parts.get("regional_legs", 0),
                -self.score, -self.parts["coverage"], self.redundant, self.index)

    def quality(self, repairs):
        low = self.chain_defect > 0 or self.score < 60 or self.parts["coverage"] < .48 or (
            self.parts["volume"] is not None and self.parts["volume"] < .35)
        level = "low" if low else "medium" if self.score < 80 or self.warnings else "high"
        warnings = self.warnings.copy()
        if low:
            warnings.append("review_skeleton")
        return dict(confidence=level, score=round(self.score, 2), warnings=warnings,
                    repaired=bool(repairs), repairs=repairs)


def evaluate(surface, index, asset):
    """Measure one skeleton independently. Peer agreement is added afterwards."""
    joints, parents = asset.joints.astype(float), asset.parents
    validate(joints, parents, asset.joint_names)
    scale = surface.scale
    eps = scale * 1e-4
    vectors = joints - joints[parents]
    vectors[0] = 0
    lengths = norm(vectors)
    if lengths.max() <= eps:
        raise GenerationError("degenerate skeleton")
    directions = unit(vectors)
    degrees = np.bincount(parents[1:], minlength=asset.J)
    distances, owners = nearest_bones(surface.points, joints, parents)
    # A missing thin limb can have little area. Include the worst 5% in
    # addition to the area-weighted mean. Thick trunks get a larger allowance.
    error = np.maximum(distances - surface.radius, 0) / (surface.radius + .025 * scale)
    fit = 1 / (1 + error ** 2)
    tail = max(1, len(fit) // 20)
    coverage = (.6 * np.average(fit, weights=surface.weights)
                + .4 * np.partition(fit, tail - 1)[:tail].mean())

    pair = cdist(joints, joints)
    siblings = (parents[:, None] == parents) & np.tril(pair <= eps, -1)
    duplicate = siblings.any(1)
    short = lengths <= eps
    short[0] = False
    # Nearby aligned terminals are only suspect if they compete for the
    # same support. Regular rows of fingers or legs alone are not a defect.
    leaf = degrees == 0
    overlap = ((pair < .018 * scale) & (cdist(directions, directions) < .35)
               & leaf[:, None] & leaf & ~np.eye(asset.J, dtype=bool))
    support = np.bincount(owners, minlength=asset.J)
    crowded = overlap.any(1) & (support < 3)
    repeated = _repeated_segments(joints, parents, lengths, directions, degrees, scale)
    redundant = int((duplicate | crowded | repeated).sum())
    topology = 1 - min(1, (redundant * 3 + short.sum() * 1.5) / (asset.J - 1))

    # A repeated, well-centered edge must not inflate geometric scores or make
    # its removal look like a loss of symmetry or volume fit.
    keep = lengths > eps
    edges = np.column_stack((joints[parents[keep]], joints[keep]))
    edges = np.unique(edges, axis=0).reshape(-1, 2, 3)
    depth = sum(d.depth for d in central_detours(asset, surface))
    parts = dict(coverage=float(coverage), volume=surface.volume(edges), detour_depth=depth,
                 exterior_depth=exterior_depth(asset, surface, lengths),
                 topology=float(topology), chain=_chain_fit(parents, lengths, directions, degrees, eps),
                 symmetry=_symmetry(surface, edges), consensus=None)
    return Evaluation(index, asset, distances, directions, owners, parts,
                      redundant, int(short.sum()))


def finalize(surface, result, candidates):
    """Always compare edits with the same unmodified peers as the original."""
    peers = []
    for other in candidates:
        if result.index == other.index:
            continue
        position = _match(result.asset.joints, result.directions, other.asset.joints,
                          other.directions, surface.scale)
        similar_distance = np.abs(result.distances - other.distances) < surface.scale * .025
        aligned = (result.directions[result.owners] * other.directions[other.owners]).sum(1)
        agreement = np.mean(similar_distance * np.maximum(0, aligned))
        peers.append(.7 * position + .3 * agreement)
    parts = result.parts
    if peers:
        parts["consensus"] = float(np.mean(peers))
    weights = WEIGHTS.copy()
    weights["volume"] *= surface.volume_confidence
    available = {k: w for k, w in weights.items() if parts[k] is not None}
    result.score = 100 * sum(w * parts[k] for k, w in available.items()) / sum(available.values())

    # A single wrong parent moves the entire continuation. Averaging over
    # all turns lets unrelated well-formed limbs dilute that cost.
    result.score = max(0., result.score - min(30, 4 * result.chain_defect))
    if parts["detour_depth"]:
        result.warnings.append("off_axis_chain")
    if parts["exterior_depth"]:
        result.warnings.append("exterior_chain")
    if parts["coverage"] < .67:
        result.warnings.append("incomplete_limb_coverage")
    if surface.volume_confidence < .5:
        result.warnings.append("uncertain_volume")
    elif parts["volume"] < .65:
        result.warnings.append("poor_volume_fit")
    if result.redundant:
        result.warnings.append("overlapping_branches")
    if result.short:
        result.warnings.append("short_bones")
    if parts["symmetry"] is not None and parts["symmetry"] < .65:
        result.warnings.append("asymmetric_branches")
    if parts["chain"] is not None and parts["chain"] < .6:
        result.warnings.append("irregular_chain")
    return result


def rank(mesh, candidates, check, *, species=None):
    """Return the full ranking and exclusions, without cloning mesh buffers."""
    surface = None
    valid, excluded = [], {}
    for row in sorted(candidates, key=lambda c: c.index):
        check()
        if row.error is not None:
            excluded[row.index] = row.error
            continue
        try:
            joints, parents = np.asarray(row.joints), np.asarray(row.parents)
            validate(joints, parents, row.joint_names)
            if surface is None:
                surface = Surface(mesh, species=species)
                check()
            asset = Asset.from_data(vertices=mesh.vertices, faces=mesh.faces,
                                    cls=mesh.cls, path=mesh.path, joints=joints,
                                    parents=parents, joint_names=row.joint_names)
            valid.append(evaluate(surface, row.index, asset))
        except GenerationError as exc:
            excluded[row.index] = str(exc)
    if not valid:
        raise GenerationError("no valid skeleton candidates")
    for result in valid:
        finalize(surface, result, valid)
    return surface, sorted(valid, key=lambda item: item.key), excluded
