"""Identify a central continuation decoded under one side of a fork."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import norm, unit


@dataclass(frozen=True)
class Detour:
    fork: int
    side: int
    root: int
    depth: int


def exterior_depth(asset, surface, lengths):
    """Longest unsupported run on a solid mesh, ignoring thin surface detail."""
    if surface.volume_confidence < .5:
        return 0
    j, parents = asset.joints, asset.parents
    outside = ~surface.occupied(j)
    rows = np.flatnonzero(outside & outside[parents] & (parents >= 0))
    if len(rows) < 3:
        return 0
    mid = (j[rows] + j[parents[rows]]) * .5
    far = cKDTree(surface.points).query(mid)[0] > .04 * surface.scale
    depth = np.zeros(asset.J, int)
    span = np.zeros(asset.J)
    for i in rows[far & ~surface.occupied(mid)]:
        depth[i] = depth[parents[i]] + 1
        span[i] = span[parents[i]] + lengths[i]
    longest = int(depth[span > .12 * surface.scale].max(initial=0))
    return longest if longest >= 3 else 0


def _paired_return(j, children, branches, detour):
    """Compare the two limb paths independently of the midline threshold."""
    def path(start):
        ids = [start]
        while len(children[ids[-1]]) == 1:
            ids.append(children[ids[-1]][0])
        return ids

    ids = path(detour.side)
    # Compare up to the end of the suspect continuation. The other side
    # may have different subdivisions or extend farther than this one.
    points = j[ids[:ids.index(detour.root) + detour.depth]] * [-1, 1, 1]
    distance = np.r_[0., norm(np.diff(points, axis=0)).cumsum()]
    for other in branches:
        if j[other, 0] * j[detour.side, 0] >= 0 or norm(j[other] - points[0]) > .03:
            continue
        mirror = j[path(other)]
        arc = np.r_[0., norm(np.diff(mirror, axis=0)).cumsum()]
        if arc[-1] < .8 * distance[-1]:
            continue
        sampled = np.column_stack([np.interp(distance, arc, axis) for axis in mirror.T])
        if norm(sampled - points).max() < .035:
            return True
    return False


def central_detours(asset, surface):
    # In model space X is lateral. A bent head or an asymmetric pose can
    # defeat the whole-surface reflection test. Require local evidence too.
    if surface.axis not in (0, None):
        return []
    j = (asset.joints - surface.center) / surface.scale
    x, parents = j[:, 0], asset.parents
    children = [[] for _ in parents]
    for i, parent in enumerate(parents[1:], 1):
        children[parent].append(i)

    result = []
    for fork, branches in enumerate(children):
        stem = parents[fork]
        if (stem < 0 or len(branches) < 2 or abs(x[fork]) > .01
                or abs(x[stem]) > .015):
            continue
        forward = unit(j[fork] - j[stem])
        candidates = []
        for side in branches:
            if abs(x[side]) < .03:
                continue
            # Follow one unbranched lateral prefix back toward the trunk.
            limit = min(.025, .45 * abs(x[side]))
            root = side
            while x[root] * np.sign(x[side]) > limit and len(children[root]) == 1:
                root = children[root][0]
            if abs(x[root]) > limit:
                continue
            tip, depth = root, 1
            while len(children[tip]) == 1:
                child = children[tip][0]
                if abs(x[child]) > limit:
                    break
                tip, depth = child, depth + 1
            # A hand approaching the center, or a short terminal hook, is
            # insufficient. The continuation must extend beyond the fork.
            if (depth >= 3 and norm(j[tip] - j[root]) >= .10
                    and (j[tip] - j[fork]) @ forward > .10):
                candidates.append(Detour(fork, side, root, depth))
        if len(candidates) != 1:  # paired limbs returning together
            continue
        detour, = candidates
        if _paired_return(j, children, branches, detour):
            continue
        # A separate, already extended trunk makes this diagnosis ambiguous.
        if any(abs(x[b]) < .015 and children[b] and (j[b] - j[fork]) @ forward > .02
               for b in branches):
            continue
        reflected = j[detour.side] * [-1, 1, 1]
        mirror = norm(j[branches] - reflected).min() < .015
        stub = any(not children[b] and abs(x[b]) < .01
                   and (j[b] - j[fork]) @ forward > .02 for b in branches)
        centered = parents[stem] >= 0 and abs(x[parents[stem]]) < .015
        if mirror or (stub and (surface.axis == 0 or centered)):
            result.append(detour)
    return result


def reattach_central_chains(asset, surface):
    """Keep the lateral limbs and the entire returning subtree intact."""
    j, parents = asset.joints, asset.parents
    degree = np.bincount(parents[1:], minlength=asset.J)
    scale = surface.scale

    def interior(a, b):
        return (surface.volume_confidence < .5 or
                surface.occupied(np.linspace(a, b, 6)[1:-1]).all())

    for detour in central_detours(asset, surface):
        fork, root = detour.fork, detour.root
        chord = j[root] - j[fork]
        length = norm(chord)
        if length < .01 * scale:
            continue
        incoming = j[fork] - j[parents[fork]]
        outgoing = j[np.flatnonzero(parents == root)[0]] - j[root]

        # Prefer the unused central continuation. A predicted dead end
        # outside the surface can instead divide a verified interior chord.
        offset = j - j[fork]
        along = offset @ unit(chord)
        stubs = np.flatnonzero((parents == fork) & (degree == 0)
                               & (abs(j[:, 0] - surface.center[0]) < .01 * scale)
                               & (along > .1 * length) & (along < .9 * length))
        if len(stubs) == 1:
            stub = stubs[0]
            outside = surface.volume_confidence >= .5 and not surface.occupied(j[[stub]])[0]
            point = j[stub]
            if outside and norm(offset[stub]) < length and interior(j[fork], j[root]):
                point = j[fork] + chord * np.clip(norm(offset[stub]) / length, .25, .65)
                outside = False
            # Every turn along the proposed path must advance. This also
            # bounds the two-segment detour to sqrt(2) times the chord.
            a, b = point - j[fork], j[root] - point
            if (not outside and incoming @ a > 0 and a @ b > 0 and b @ outgoing > 0
                    and interior(j[fork], point) and interior(point, j[root])):
                j[stub] = point
                parents[root] = stub
                continue
        if incoming @ chord > 0 and chord @ outgoing > 0 and interior(j[fork], j[root]):
            parents[root] = fork
    if np.any(parents[1:] >= np.arange(1, asset.J)):
        asset.set_order(asset.dfs_order)
