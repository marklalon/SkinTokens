"""Geometry-constrained edits to decoded skeletons, before skinning."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .geometry import distinct_tips, nearest_bones, norm


HELPER_FRACTION = .4


def _controls(paths):
    return paths[:, 0] + HELPER_FRACTION * (paths[:, -1] - paths[:, 0])


def _replace(asset, remove, coords, parents, label):
    """Replace whole terminal branches. Parent indices refer to the old tree
    followed by the new joints, in topological order.
    """
    keep = np.flatnonzero(~remove)
    indices = np.full(asset.J + len(coords), -1, dtype=int)
    indices[keep] = np.arange(len(keep))
    indices[asset.J:] = len(keep) + np.arange(len(coords))
    links = np.r_[asset.parents[keep], parents]
    if remove[0] or (indices[links[1:]] < 0).any():
        return
    names = [asset.joint_names[i] for i in keep]
    existing = set(names)
    for i in range(len(coords)):
        name = f"{label}_{i}"
        while name in existing:
            name = "_" + name
        names.append(name)
    matrices = np.tile(np.eye(4, dtype=asset.matrix_local.dtype), (len(coords), 1, 1))
    matrices[:, :3, 3] = coords
    asset.matrix_local = np.concatenate((asset.matrix_local[keep], matrices))
    asset.parents = np.r_[-1, indices[links[1:]]]
    asset.joint_names = names


def _chain(guide, scale, wing):
    """Split long spans and put joints at the largest remaining bends."""
    points = guide.astype(float)
    spacing = (.18 if wing else .08) * scale
    tolerance = (.02 if wing else .005) * scale
    keep = [0, len(points) - 1]
    while True:
        for a, b in zip(keep, keep[1:]):
            if b == a + 1:
                continue
            delta = points[b] - points[a]
            t = (points[a:b+1] - points[a]) @ delta / max(delta @ delta, 1e-20)
            error = norm(points[a:b+1] - points[a] - np.clip(t, 0, 1)[:, None] * delta)
            if error.max() > tolerance:
                split = a + int(error.argmax())
            elif norm(delta) > spacing:
                split = (a + b) // 2
            else:
                continue
            keep.insert(keep.index(b), split)
            break
        else:
            return guide[keep]


def _groups(parents, mask):
    """Connected subtrees of a topologically ordered skeleton."""
    roots = np.full(len(mask), -1)
    for i in np.flatnonzero(mask):
        root = roots[parents[i]]
        roots[i] = root if root >= 0 else i
    for root in np.flatnonzero(roots == np.arange(len(mask))):
        yield np.flatnonzero(roots == root)


def _complete(asset, surface, paths, wing):
    if not paths:
        return
    scale = surface.scale
    guides = np.stack(paths)
    roots = guides[:, 0]
    j = asset.joints
    # Local midline tolerates an offset between the thorax and the bounding
    # box. Never attach a new chain to the foot of another one.
    lateral = abs(j[:, 0] - roots[:, 0].mean()) / scale
    trunk = lateral < .009
    if surface.appendages.legs:
        # Exclude short, inward-pointing coxa stubs just above a leg.
        top = max(path[0, 2] for path in surface.appendages.legs)
        trunk &= j[:, 2] > top + .02 * scale
    # A decoded branch that returns to the midline is not a torso joint.
    for i in range(1, asset.J):
        trunk[i] &= trunk[asset.parents[i]]
    if not trunk.any():
        return
    anchors = np.flatnonzero(trunk)
    projected = roots.copy()
    projected[:, 0] = roots[:, 0].mean()
    anchors = anchors[cdist(projected, j[anchors]).argmin(1)]
    gaps = norm(j[anchors] - roots) / scale
    eligible = (gaps <= .075) & (gaps >= .003)
    capped = wing and surface.fluttering

    # Restrict edits to terminal subtrees in the corridor of the measured
    # limbs. A mixed subtree retains every ancestor of an unrelated joint.
    distances = cdist(j, guides.reshape(-1, 3)).reshape(asset.J, len(paths), -1).min(2) / scale
    distance = distances.min(1)
    owner = distances.argmin(1)
    if capped:
        # A previously exported helper lies on the chord, which can be
        # closer to another panel's curved centerline.
        controls = cdist(j, _controls(guides)) / scale
        helper = controls.min(1) < .015
        owner[helper] = controls[helper].argmin(1)
        distance[helper] = controls[helper].min(1)
    if wing:
        panels = surface.points[surface.appendages.panel_probes]
        tree = cKDTree(panels)
        eligible &= tree.query(guides)[0].max(axis=1) <= .04 * scale
        supported = tree.query(j)[0] < .035 * scale
        if capped:
            supported |= helper
        distal = lateral > .09
        near = supported & (distance < np.where(distal, .16, .06)) & (lateral > .009)
    else:
        distal = j[:, 2] < roots[:, 2].min() - .025 * scale
        near = (distance < .035) & (j[:, 2] < roots[:, 2].max() + .025 * scale)
    remove = near & ~trunk
    remove[0] = False
    for i in range(asset.J - 1, 0, -1):
        if not remove[i]:
            remove[asset.parents[i]] = False
    eligible[owner[distal & near & ~remove]] = False
    # In the absence of independent wing panels require evidence of at
    # least two decoded legs before interpreting thin parts as legs.
    if not wing and not surface.appendages.panels:
        leaf = np.bincount(asset.parents[1:], minlength=asset.J) == 0
        if np.sum(leaf & distal & remove) < 2:
            return

    # Compare each connected branch against its own path. Neighbouring
    # branches cannot supply a missing section or justify deleting a fork.
    degrees = np.bincount(asset.parents[1:], minlength=asset.J)
    tolerance = (.02 if wing else .005) * scale
    pending = []
    for ids in _groups(asset.parents, remove):
        ends = ids[degrees[ids] == 0]
        targets = np.unique(owner[ends])
        anchor = asset.parents[ids[0]]
        k = targets[0]
        if len(ends) > 1 and not capped:
            # Preserve distal fingers, toes and wing ribs on the same
            # component. A shared stump spanning several limbs can still
            # be separated if its branches are incomplete.
            unique_tips = not cKDTree(j[ends]).query_pairs(scale * .001)
            if len(targets) < len(ends) and unique_tips:
                eligible[targets] = False
                continue
            complete = norm(j[ends] - guides[owner[ends], -1]) <= 2 * tolerance
            if complete.all() and unique_tips:
                eligible[targets] = False
                continue
        elif len(ends) == 1 and trunk[anchor] and len(ids) >= 2:
            chain = j[ids].astype(float)
            tips_fit = norm(chain[-1] - guides[k, -1]) <= tolerance
            if capped:
                if len(ids) == 2 and (tips_fit or helper[ids[-1]]) and norm(chain[0] - roots[k]) <= tolerance:
                    eligible[k] = False
                    continue
            elif tips_fit and distances[ids, k].max() <= 2 * tolerance / scale:
                error, _ = nearest_bones(guides[k], chain, np.arange(len(chain)) - 1)
                if error.max() <= tolerance:
                    eligible[k] = False
                    continue
        pending.append((ids, targets))

    # If a branch touches an ineligible path, keep that branch intact
    # without also adding a second chain over its other paths.
    while True:
        before = eligible.sum()
        for _, targets in pending:
            if not eligible[targets].all():
                eligible[targets] = False
        if eligible.sum() == before:
            break
    remove[:] = False
    for ids, targets in pending:
        if eligible[targets].all():
            remove[ids] = True
    coords, parents = [], []
    for k in np.flatnonzero(eligible):
        chain = guides[k, [0, -1]] if capped else _chain(guides[k], scale, wing)
        start = asset.J + len(coords)
        parents.append(anchors[k])
        parents.extend(range(start, start + len(chain) - 1))
        coords.extend(chain)
    if coords:
        _replace(asset, remove, coords, parents, "wing" if wing else "leg")


def complete_legs(asset, surface):
    _complete(asset, surface, surface.appendages.legs, wing=False)


def complete_panels(asset, surface):
    _complete(asset, surface, surface.appendages.panels, wing=True)


def limit_fluttering(asset, surface):
    """Enforce the motion model's root + one leaf layout on decoded wings too.

    Named wings can be identified directly. The decoder normally emits only
    unknown names, so also follow lateral branches back to the thorax. This
    works for fused membranes and meshes without paired leg components.
    """
    features = surface.appendages
    if features.panels:
        # A malformed decode can attach floating tips to an antenna even
        # after all real membranes are covered. Remove only unsupported
        # terminal subtrees, before tracing a wing back towards the body.
        paths = np.stack(features.panels)
        leaf = np.bincount(asset.parents[1:], minlength=asset.J) == 0
        controls = cdist(_controls(paths), asset.joints)
        gaps = np.minimum(cdist(paths[:, -1], asset.joints[leaf]), controls[:, leaf])
        if gaps.min(1).max() <= .02 * surface.scale:
            far = cKDTree(surface.points).query(asset.joints)[0] > .045 * surface.scale
            lateral = abs(asset.joints[:, 0] - paths[:, 0, 0].mean()) / surface.scale
            drop = far & (lateral > .09) & (controls.min(0) > .015 * surface.scale)
            if drop.any():
                # Area probes may miss a thin antenna or leg altogether.
                drop[drop] &= cKDTree(asset.vertices).query(asset.joints[drop])[0] > .045 * surface.scale
            drop[0] = False
            for i in range(asset.J - 1, 0, -1):
                if not drop[i]:
                    drop[asset.parents[i]] = False
            if drop.any():
                asset.delete_joints(np.flatnonzero(drop).tolist())
    remove = np.zeros(asset.J, bool)
    for ids in wing_groups(asset, surface):
        if len(ids) > 2:
            root = ids[0]
            tip = ids[norm(asset.joints[ids] - asset.joints[root]).argmax()]
            remove[ids] = True
            remove[[root, tip]] = False
    if remove.any():
        asset.delete_joints(np.flatnonzero(remove).tolist())


def wing_groups(asset, surface):
    """Use the same branch boundaries for depth, helper placement and skin."""
    features = surface.appendages
    j = (asset.joints - surface.center) / surface.scale
    center = j[0, 0] if abs(j[0, 0]) < .03 else 0.
    if features.panels:
        center = (np.mean([p[0, 0] for p in features.panels]) - surface.center[0]) / surface.scale
    lateral = abs(j[:, 0] - center)
    labels = [str(name).casefold() for name in asset.joint_names]
    named = np.array(["wing" in name and "swing" not in name for name in labels])
    recognized = named.copy()
    if surface.fluttering and features.panels:
        # The short control of an unnamed hindwing may no longer pass
        # the lateral reach test used for the full-length branch.
        controls = _controls(np.stack(features.panels))
        recognized |= cdist(asset.joints, controls).min(1) < .015 * surface.scale
    possible = lateral > .009
    if features.legs:
        top = max(path[0, 2] for path in features.legs)
        possible &= asset.joints[:, 2] > top
    possible &= ~np.array([any(tag in name for tag in ("leg", "antenna", "foot", "toe"))
                           for name in labels])
    possible |= named
    possible[0] = False
    for ids in _groups(asset.parents, possible):
        if len(ids) < 2:
            continue
        root = ids[0]
        reach = lateral[ids].max()
        if not recognized[ids].any():
            if reach < .125:
                continue
            # Reject long vertical legs even on a welded insect.
            if np.ptp(j[ids, 2]) > 1.5 * reach and j[ids, 2].min() < j[root, 2] - reach:
                continue
        yield ids


def panel_branches(asset, surface):
    """Match whole branches, never individual vertices near overlapping wings."""
    if not surface.appendages.panels:
        return {}
    paths = np.stack(surface.appendages.panels)
    targets = paths[:, -1]
    degrees = np.bincount(asset.parents[1:], minlength=asset.J)
    matches = {}
    for ids in wing_groups(asset, surface):
        ends = asset.joints[ids[degrees[ids] == 0]]
        if not len(ends):
            continue
        distances = cdist(targets, ends)
        if surface.fluttering:
            distances = np.minimum(distances, cdist(_controls(paths), ends))
        # A shared stump that reaches two different panels cannot drive
        # either panel independently.
        if len(np.unique(distances.argmin(0))) > 1:
            continue
        gap = norm(paths[:, 0] - asset.joints[ids[0]])
        cost = np.maximum(gap, distances.min(1))
        k = int(cost.argmin())
        if cost[k] <= .025 * surface.scale and (k not in matches or cost[k] < matches[k][0]):
            matches[k] = (cost[k], ids)
    return {k: ids for k, (_, ids) in matches.items()}


def place_wing_helpers(asset, surface):
    """Shorten controls only after selection has compared full wing spans."""
    if not surface.fluttering:
        return False
    changed = False
    paths = {ids[0]: surface.appendages.panels[k] for k, ids in panel_branches(asset, surface).items()}
    for ids in wing_groups(asset, surface):
        if len(ids) != 2:
            continue
        root, tip = ids
        if (asset.parents == tip).any():
            continue
        origin, end = asset.joints[ids]
        delta = end - origin
        length = norm(delta)
        if length <= 1e-4 * surface.scale:
            continue
        if root in paths:
            target = origin + HELPER_FRACTION * (paths[root][-1] - origin)
            if norm(target - end) > 1e-6 * surface.scale:
                asset.joints[tip] = target
                changed = True
            continue
        # Without a traced panel, estimate reach along the decoded axis.
        # This also avoids shortening an existing helper on repeated export.
        axis = delta / length
        points = surface.points - origin
        along = points @ axis
        close = norm(points - along[:, None] * axis) < .06 * surface.scale
        reach = along[close].max(initial=0.)
        if reach < .1 * surface.scale:
            continue
        if not .3 * reach <= length <= .5 * reach:
            asset.joints[tip] = origin + HELPER_FRACTION * reach * axis
            changed = True
    return changed


def _graft(asset, surface, target, coords, links, joints):
    """Reuse a partial wing if it embeds in the donor with the same edges."""
    available = set(np.flatnonzero(target))
    mapped, additions, parents = [], [], []
    for point, parent in zip(coords, links):
        anchor = parent if parent < asset.J else mapped[parent - asset.J]
        children = [i for i in available if asset.parents[i] == anchor]
        match = min(children, key=lambda i: (norm(joints[i] - point), i), default=None)
        if match is not None and norm(joints[match] - point) <= .025:
            mapped.append(match)
            available.remove(match)
        else:
            mapped.append(asset.J + len(additions))
            additions.append(point)
            parents.append(anchor)
    if available or not additions:
        return False
    _replace(asset, np.zeros(asset.J, bool),
             np.asarray(additions) * surface.scale + surface.center, parents, "wing")
    return True


def mirror_fan(asset, surface):
    """Copy a supported outer fork onto a missing or truncated opposite wing."""
    if (surface.fluttering or surface.axis != 0 or not surface.appendages.wing_fraction
            or surface.appendages.panels):
        return
    j = (asset.joints - surface.center) / surface.scale
    parents = asset.parents
    leaves = np.bincount(parents[1:], minlength=asset.J) == 0
    sides = [j[leaves & (sign * j[:, 0] > .175)] for sign in (-1, 1)]
    counts = [len(distinct_tips(tips)) for tips in sides]
    if max(counts) < 3 or counts[0] == counts[1]:
        return
    full, missing = sides[0], sides[1]
    if counts[1] > counts[0]:
        full, missing = missing, full
    # In a dense fan, preserve a close pair only if the opposite wing
    # already has both. Never propagate coincident or crowded terminals.
    close = cKDTree(full).query(full, k=2)[0][:, 1]
    if close.min() < .025 or len(full) > 8:
        return
    if (close <= .0375).any():
        pairs = cdist(full[close <= .0375] * [-1, 1, 1], missing)
        if not len(missing) or pairs.min(1).max() > .01:
            return
    # Isolate the complete terminal subtree beyond the shoulder. Refuse
    # multiple attachments, returning edges and any unrelated descendants.
    x = j[:, 0] * np.sign(full[0, 0])
    source = np.flatnonzero(x > .115)
    target = x < -.115
    if x[0] > .115 or target[0] or np.any((x[parents[1:]] > .115) & (x[1:] <= .115)):
        return
    if np.sum(x[parents[source]] <= .115) != 1 or leaves[source].sum() != len(full):
        return
    root = parents[source[0]]
    distance = norm(j - j[root] * [-1, 1, 1])
    anchor = distance.argmin()
    if distance[anchor] > .025:
        # A completely missing wing can also lack the shoulder. Include it
        # only when it is an unbranched child of a central torso joint.
        anchor = parents[root]
        if (target.any() or anchor < 0 or abs(x[anchor]) > .009
                or x[root] < .015 or (parents == root).sum() != 1):
            return
        source = np.r_[root, source]
    elif target[anchor]:
        return
    coords = j[source] * [-1, 1, 1]
    if target.any():
        starts = parents[target][~target[parents[target]]]
        if len(starts) != 1 or starts[0] != anchor or cdist(j[target], coords).min(1).max() > .045:
            return
        # Do not replace a real terminal fork by a through-joint of the donor.
        if len(missing) > 1 and cdist(missing, full * [-1, 1, 1]).min(1).max() > .04:
            return
    tree = cKDTree((surface.points - surface.center) / surface.scale)
    links = np.searchsorted(source, parents[source]) + asset.J
    links[0] = anchor
    before = np.vstack([j[anchor], coords[links[1:] - asset.J]])
    # Reject stubs and branches doubling back towards the body. Sample
    # inside each bone as well, since supported endpoints may span a gap.
    if (norm(coords - before).min() < .008
            or np.any(abs(coords[:, 0]) + .015 < abs(before[:, 0]))):
        return
    # The proximal end of a missing shoulder can be inside the torso.
    outer = abs(coords[:, 0]) > .115
    samples = np.concatenate([coords, (before + coords) / 2] + [
        (before + t * (coords - before))[outer] for t in (.25, .75)])
    if tree.query(np.vstack([samples, samples * [-1, 1, 1]]))[0].max() > .04:
        return
    if target.any() and _graft(asset, surface, target, coords, links, j):
        return
    _replace(asset, target, coords * surface.scale + surface.center, links, "wing")
