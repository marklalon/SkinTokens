"""Deterministic, bounded local rotation checks for the delivered weights."""
import numpy as np
from scipy.spatial.transform import Rotation

from src.errors import GenerationError
from ..skeleton.geometry import norm


def validate(skin, mesh, joint_count):
    ids, weights = skin.ids, skin.weights
    if (ids.shape != (len(mesh.original_to_node), 4) or ids.shape != weights.shape
            or ids.min() < 0 or ids.max() >= joint_count
            or not np.isfinite(weights).all() or weights.min() < 0
            or not np.allclose(weights.sum(1), 1, atol=1e-6)):
        raise GenerationError("invalid procedural skin weights")
    # Compare each split vertex against its representative in export order.
    split = mesh.node_to_original[mesh.original_to_node]
    rows = np.flatnonzero(split != np.arange(len(split)))
    if (not np.array_equal(ids[rows], ids[split[rows]])
            or not np.array_equal(weights[rows], weights[split[rows]])):
        raise GenerationError("inconsistent skin weights at a mesh seam")


def _branches(parents, joints):
    subtree = np.eye(len(parents), dtype=bool)
    length = norm(joints - joints[parents])
    for child in range(len(parents) - 1, 0, -1):
        subtree[parents[child]] |= subtree[child]
    degree = np.bincount(parents[1:], minlength=len(parents))
    roots = np.flatnonzero(degree[parents[1:]] > 1) + 1
    if not len(roots):  # a single chain
        roots = np.unique(np.linspace(1, len(parents) - 1, min(6, len(parents) - 1), dtype=int))
    size = (subtree[roots] * length).sum(1)
    return subtree, roots[np.argsort(-size, kind="stable")[:6]]


def measure(mesh, skin, asset, labels, heat, owners, check):
    joints, parents = asset.joints, asset.parents
    subtree, branches = _branches(parents, joints)
    # Area-stratified triangles. One pose rotates all descendants about the
    # same pivot, so LBS reduces to one summed moving weight per vertex.
    cdf = mesh.area.cumsum(dtype=float)
    area_samples = (np.arange(8192) + .5) * cdf[-1] / 8192
    faces = mesh.faces[cdf.searchsorted(area_samples)]
    nodes, inverse = np.unique(faces.ravel(), return_inverse=True)
    tri = inverse.reshape(-1, 3)
    points = mesh.vertices[nodes].astype(float)
    ids, weights = skin.ids[nodes], skin.weights[nodes]
    # Strong competing influences on unrelated branches, excluding siblings
    # blending at their shared fork.
    main = ids[:, :1]
    unrelated = ~(subtree[main, ids] | subtree[ids, main] | (parents[main] == parents[ids]))
    mixed = (weights * unrelated).sum(1) > .2
    cross = np.zeros(len(nodes), bool)

    def lengths(p):
        t = p[tri]
        return norm(t - t[:, [1, 2, 0]])

    rest = np.maximum(lengths(points), 1e-12)
    worst = np.ones_like(rest)
    for joint in branches:
        check()
        moving = subtree[joint]
        influence = (moving[ids] * weights).sum(1)
        # A component pulled strongly despite no visible heat source for
        # this branch can indicate accidental attachment of a separate part.
        anchored = np.bincount(labels, weights=(heat > 0) & moving[owners]) > 0
        cross |= (influence > .25) & ~anchored[labels[nodes]]
        relative = points - joints[joint]
        for axis in np.eye(3):
            rotation = Rotation.from_rotvec(axis * np.deg2rad(15))
            delta = rotation.apply(relative) - relative
            stretch = lengths(points + influence[:, None] * delta) / rest
            np.maximum(worst, stretch, out=worst)
    p95, p99 = np.percentile(worst, [95, 99])
    return dict(tested_branches=len(branches), stretch_p95=round(float(p95), 5),
                stretch_p99=round(float(p99), 5),
                stretched_area=float((worst.max(1) > 1.5).mean()),
                cross_branch=float(mixed[tri].mean()), cross_component=float(cross[tri].mean()))


def attach(quality, stats):
    """Keep the skeleton score and only lower the overall confidence."""
    quality["skin"] = stats
    warnings = []
    if stats["fallback_ratio"] > .05 or stats["failed_blocks"]:
        warnings.append("skin_fallback")
    if stats["stretched_area"] > .01 or stats["stretch_p99"] > 1.5:
        warnings.append("skin_stretch")
    if stats["cross_branch"] > .05 or stats["cross_component"] > .05:
        warnings.append("skin_cross_influence")
    if stats["fallback_ratio"] > .25 or stats["stretched_area"] > .05 or stats["cross_branch"] > .15:
        quality["confidence"] = "low"
        warnings.append("review_skin")
    elif warnings and quality["confidence"] == "high":
        quality["confidence"] = "medium"
    quality["warnings"].extend(warnings)
