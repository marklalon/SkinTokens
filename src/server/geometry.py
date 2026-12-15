"""Separate detached display props from the geometry used for rig inference."""
import copy
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree


def character_scene(scene, check):
    """Return a shallow scene view and an optional mask in original row order."""
    parts = [p for inst in scene.instances for p in inst.primitives]
    if len(parts) < 2:
        return scene, None
    lo = np.array([p.positions.min(0) for p in parts])
    hi = np.array([p.positions.max(0) for p in parts])
    scale = (hi.max(0) - lo.min(0)).max()
    sizes = np.array([len(p.positions) for p in parts])
    fixed = np.zeros(len(parts), bool)
    # A long, narrow, separately displayed object must lie entirely beyond
    # the rest of the mesh on some axis. At most six candidates qualify.
    for i in np.unique(np.r_[lo.argmin(0), hi.argmax(0)]):
        check()
        extent = np.sort(hi[i] - lo[i])
        if (sizes[i] > .25 * sizes.sum() or extent[2] < .25 * scale
                or extent[1] > .2 * extent[2]):
            continue
        rest = np.arange(len(parts)) != i
        gap = np.maximum(lo[i] - hi[rest].max(0), lo[rest].min(0) - hi[i])
        if gap.max() < .005 * scale:
            continue
        # Preserve attached decorations and nearby, separately meshed limbs.
        tree = cKDTree(parts[i].positions)
        fixed[i] = all(not np.isfinite(tree.query(p.positions, distance_upper_bound=.04 * scale)[0]).any()
                       for k, p in enumerate(parts) if k != i)
    if not fixed.any() or sizes[fixed].sum() >= .5 * sizes.sum():
        return scene, None
    body = copy.copy(scene)
    body.instances = []
    flags = iter(fixed)
    for inst in scene.instances:
        moving = [p for p in inst.primitives if not next(flags)]
        if moving:
            body.instances.append(replace(inst, primitives=moving))
    return body, np.repeat(fixed, sizes)


def restore_static(rig, scene, static, *, auto_ground=True):
    """Reinsert excluded rows after alignment, preserving the upload layout."""
    shape = (len(static), rig.ids.shape[1])
    ids = np.zeros(shape, rig.ids.dtype)
    weights = np.zeros(shape, rig.weights.dtype)
    ids[~static], weights[~static] = rig.ids, rig.weights
    offset = np.array([0., -scene.vertices()[:, 1].min(), 0.]) if auto_ground else rig.offset
    return replace(rig, ids=ids, weights=weights, offset=offset)
