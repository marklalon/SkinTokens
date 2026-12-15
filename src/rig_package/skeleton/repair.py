"""Conservative edit proposals. Never mutate the ranked skeleton or its peers."""

from dataclasses import replace

import numpy as np
from scipy.spatial.distance import cdist

from src.errors import GenerationError
from .geometry import norm, unit
from .scoring import evaluate, finalize


def _collapse(asset, surface):
    # The decoder can repeat a branch marker. Use only the coincidence
    # tolerance, not a fraction of the global median that can erase fingers.
    asset.collapse_near_parent_joints(distance_ratio=0, min_distance=surface.scale * 1e-4)


def _merge(asset, surface):
    """Fold identical sibling edges, recursively sharing common chain prefixes.

    The earliest joint always precedes all reattached children. Only segments
    with the same start and end have equivalent coverage by construction.
    """
    joints = asset.joints
    parents = asset.parents
    canonical = np.arange(asset.J)
    children = {}
    eps = surface.scale * 1e-4
    for i in range(1, asset.J):
        parent = canonical[parents[i]]
        parents[i] = parent
        siblings = children.setdefault(parent, [])
        if siblings:
            distances = norm(joints[siblings] - joints[i])
            nearest = distances.argmin()
            if distances[nearest] <= eps:
                canonical[i] = siblings[nearest]
                continue
        siblings.append(i)
    keep = np.flatnonzero(canonical == np.arange(asset.J))
    if len(keep) < asset.J:
        asset.set_order(keep.tolist())


def _move(asset, ids, delta, surface):
    """Limit a change to a fraction of the shorter incident edge."""
    if not len(ids):
        return
    lengths = norm(asset.joints - asset.joints[asset.parents])
    np.minimum.at(lengths, asset.parents[1:], lengths[1:].copy())
    limit = np.minimum(.008 * surface.scale, .15 * lengths[ids])
    step = delta * np.minimum(1., limit / np.maximum(norm(delta), 1e-12))[:, None]
    asset.joints[ids] += step


def _links(asset):
    parents = asset.parents
    degrees = np.bincount(parents[1:], minlength=asset.J)
    ids = np.where((degrees == 1) & (parents >= 0))[0]
    child = np.zeros(asset.J, dtype=int)
    child[parents[1:]] = np.arange(1, asset.J)
    return ids, parents[ids], child[ids]


def _center(asset, surface):
    if surface.volume_confidence < .5:
        return
    ids, before, after = _links(asset)
    if not len(ids):
        return
    j = asset.joints
    along = unit(j[after] - j[before])
    # Probe slightly toward the adjacent chord too, so a joint just outside a
    # wall can get an interior reference without snapping to another limb.
    points = j[ids].copy()
    outside = ~surface.occupied(points)
    chord = .5 * (j[before] + j[after])
    points[outside] += unit(chord - points)[outside] * surface.scale * .006
    offset, radius, valid = surface.sections(points, along)
    delta = points + offset - j[ids]
    use = (valid & (radius > surface.scale * .008)
           & (norm(delta) > .15 * radius) & (norm(delta) < 1.5 * radius))
    _move(asset, ids[use], delta[use] * .5, surface)


def _smooth(asset, surface):
    ids, before, after = _links(asset)
    j = asset.joints
    a, b = j[ids] - j[before], j[after] - j[ids]
    # Only damp small bends. Project to the chord without equalizing lengths.
    dot = (unit(a) * unit(b)).sum(1)
    use = (dot > .85) & (dot < .995)
    axis = unit(a + b)
    delta = axis * (a * axis).sum(1)[:, None] - a
    _move(asset, ids[use], delta[use] * .25, surface)


def _mirror(asset, surface):
    if surface.axis is None:
        return
    axis = surface.axis
    center = surface.center[axis]
    j = asset.joints
    reflected = j.copy()
    reflected[:, axis] = 2 * center - j[:, axis]
    nearest = cdist(j, reflected).argmin(1)
    degrees = np.bincount(asset.parents[1:], minlength=asset.J)
    delta = reflected[nearest] - j
    ids = np.where((asset.parents >= 0) & (asset.parents[nearest] >= 0)
                   & (degrees <= 1) & (degrees == degrees[nearest])
                   & (nearest[nearest] == np.arange(asset.J))
                   & (nearest[asset.parents] == asset.parents[nearest])
                   & (np.arange(asset.J) != nearest)
                   & (norm(delta) < surface.scale * .015))[0]
    _move(asset, ids, .5 * delta[ids], surface)


def _extend(asset, surface):
    if surface.volume_confidence < .5:
        return
    ids = np.where(np.bincount(asset.parents[1:], minlength=asset.J) == 0)[0]
    points = asset.joints[ids]
    vectors = points - asset.joints[asset.parents[ids]]
    along = unit(vectors)
    offset, radius, valid = surface.sections(points, along)
    depth, facing = surface.cast(points, along)
    # Require room in a narrow, centered continuation and an actual end cap.
    use = (valid & (radius > .008 * surface.scale) & (norm(offset) < .5 * radius)
           & (facing > .4) & (depth > 1.5 * radius) & (depth < norm(vectors)))
    delta = along[use] * (depth[use] - radius[use])[:, None]
    _move(asset, ids[use], delta, surface)


_EDITS = (_collapse, _merge, _center, _smooth, _mirror, _extend)


def _improves(old, new, scale):
    if (new.score <= old.score + 1e-6 or new.short > old.short
            or new.redundant > old.redundant or set(new.warnings) - set(old.warnings)):
        return False
    if new.parts["coverage"] < old.parts["coverage"] - 1e-6:
        return False
    # The average can hide damage to a fingertip or one thin limb.
    if np.max(new.distances - old.distances) > .003 * scale:
        return False
    volume = old.parts["volume"]
    return volume is None or new.parts["volume"] >= volume - .005


def repair(surface, current, ranked, check):
    applied = []
    for edit in _EDITS:
        check()
        source = current.asset
        # Only the small skeleton buffers are mutable. Mesh data stays shared.
        proposal = replace(source, matrix_local=source.matrix_local.copy(),
                           parents=source.parents.copy(), joint_names=source.joint_names.copy())
        try:
            edit(proposal, surface)
            if (np.array_equal(proposal.joints, source.joints)
                    and np.array_equal(proposal.parents, source.parents)):
                continue
            changes = [edit.__name__.lstrip("_")]
            if edit is _collapse:
                # Reparenting can itself expose identical siblings. Validate
                # that group as a unit so neither defect blocks the other.
                count = proposal.J
                _merge(proposal, surface)
                if proposal.J < count:
                    changes.append("merge")
            result = evaluate(surface, current.index, proposal)
        except GenerationError:
            continue
        finalize(surface, result, ranked)
        if _improves(current, result, surface.scale):
            current = result
            applied.extend(changes)
    return current, applied
