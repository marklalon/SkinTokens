"""Bone heat sources and transfer to detached or unreferenced geometry."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..skin_interp import select_top_k
from ..skeleton.completion import panel_branches, wing_groups
from ..skeleton.geometry import nearest_bones, norm, unit
from ..skeleton.regions import branches
from ..utils import cpu_workers, parallel_rows
from . import kernels
from .mesh import match_layers


def _smoothstep(t):
    t = t.clip(0, 1)
    return t * t * (3 - 2 * t)


def _merge(ids, weights):
    """Sum duplicate influences and retain the heaviest four."""
    if ids.shape[1] >= 4:
        merged = kernels.merge(ids, weights)
        if merged is not None:
            return merged
    for i in range(1, ids.shape[1]):
        same = ids[:, :i] == ids[:, i:i + 1]
        rows = np.flatnonzero(same.any(1))
        weights[rows, same[rows].argmax(1)] += weights[rows, i]
        weights[rows, i] = 0
    order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(weights, order, axis=1)


def _mirrored_branches(joints, parents, surface, plane=None):
    """Map a lateral subtree to its first joint off the symmetry plane."""
    axis, center = plane if plane is not None else (surface.axis, surface.center[surface.axis])
    offset = joints[:, axis] - center
    degree = np.bincount(parents[1:], minlength=len(parents))
    lo, hi = offset.copy(), offset.copy()
    for j in range(len(parents) - 1, 0, -1):
        parent = parents[j]
        lo[parent] = min(lo[parent], lo[j])
        hi[parent] = max(hi[parent], hi[j])
    # Do not cut a chain that actually crosses the plane, or a lone limb.
    lateral = (degree > 0) & (abs(offset) > .015 * surface.scale) & ((lo > 0) | (hi < 0))
    branch = np.zeros(len(parents), np.int32)
    for fork in np.flatnonzero((degree >= 2) & (abs(offset) < .01 * surface.scale)):
        children = np.flatnonzero((parents == fork) & lateral)
        if len(children) < 2:
            continue
        reflected = joints[children].copy()
        reflected[:, axis] -= 2 * offset[children]
        gap = norm(reflected[:, None] - joints[children])
        nearest = gap.argmin(1)
        rows = np.arange(len(children))
        paired = ((nearest[nearest] == rows)
                  & (gap[rows, nearest] < .35 * abs(offset[children])))
        branch[children[paired]] = children[paired]
    for j, parent in enumerate(parents[1:], 1):
        if branch[parent]:
            branch[j] = branch[parent]
    return branch


def _branch_mass(roots, weights):
    """A rotation at a fork moves all descendants together."""
    same = roots[:, :, None] == roots[:, None, :]
    return (same * weights[:, None, :]).sum(2)


def _return_to_forks(skin, rows, roots, parents, fade):
    ids, w = skin.ids[rows], skin.weights[rows]
    moved = np.where(roots != 0, w * fade, 0)
    targets = np.where(roots != 0, parents[roots], 0)
    new_ids, top = _merge(np.column_stack((ids, targets)), np.column_stack((w - moved, moved)))
    skin.ids[rows] = new_ids
    skin.weights[rows] = top / top.sum(1)[:, None]


def _layer_plane(points, scale, check, tolerance=.001):
    """Nearby shells can hide the reflected surface from the global ray test."""
    center = (points.min(0) + points.max(0)) / 2
    tree = cKDTree(points)
    sample = points[::max(1, len(points) // 4096)]
    planes = []
    for axis in np.flatnonzero(np.ptp(points, axis=0) > .08 * scale):
        check()
        reflected = sample.copy()
        reflected[:, axis] = 2 * center[axis] - sample[:, axis]
        gap, _ = tree.query(reflected, distance_upper_bound=tolerance * scale)
        if np.isfinite(gap).mean() > .95:
            planes.append((axis, center[axis]))
    if len(planes) == 1:
        return planes[0]


@dataclass
class BranchLimits:
    """Geometry shared by every solve block, indexed by joint and mesh vertex."""
    joints: np.ndarray
    parents: np.ndarray
    branch: np.ndarray
    eligible: np.ndarray
    axis: int
    center: float
    scale: float

    def caps(self, root, points, active, check):
        """Geometric weight limits for one subtree at the selected vertices."""
        caps = np.empty(len(active))
        ids = np.flatnonzero(self.branch == root)
        links = np.searchsorted(ids, self.parents[ids])
        links[0] = -1  # The incoming connector rotates with the fork.
        heads, links = _segments(self.joints[ids].astype(float), links, self.scale)
        length = norm(heads[1:] - heads[links[1:]])
        offset = self.joints[root, self.axis] - self.center
        width = max(abs(offset), .04 * self.scale, np.median(length))
        for start in range(0, len(active), 16384):
            idx = active[start:start + 16384]
            p = points[idx]
            gap, _ = nearest_bones(p, heads, links, check)
            lateral = (p[:, self.axis] - self.center) * np.sign(offset)
            side = lateral / np.maximum(width, .65 * norm(p - self.joints[root]))
            caps[start:start + len(idx)] = np.minimum(side, 1.5 - gap / width).clip(0, 1)
        return caps

    def excess(self, root, points, rows, mass, check):
        """How much of this subtree's total weight should return to its fork?"""
        moved = np.zeros_like(mass)
        active = np.flatnonzero(self.eligible[rows] & (mass > 0) & (mass < 1))
        if len(active):
            caps = self.caps(root, points, active, check)
            # Keep firmly bound extremities even when they touch the midline.
            w = mass[active]
            moved[active] = (w - caps).clip(min=0) * (1 - _smoothstep((w - .85) / .15))
        return moved


def branch_limits(mesh, components, joints, parents, surface, owners, heat, gaps, check):
    """Constrain only surfaces with occlusion and competing mirrored sources."""
    labels = components.labels
    layers = components.body_layers
    # Shared visibility evidence, separate diffusion graphs. A fully lit
    # reference should have the same constraints as its occluded copies.
    if surface.axis is not None:
        plane = surface.axis, surface.center[surface.axis]
    elif len(layers):
        plane = _layer_plane(mesh.vertices[labels == layers[0]], surface.scale, check)
        gaps = np.zeros_like(gaps)
    elif components.hollow.any():
        # Folded walls need not share a triangulation across the midline.
        # Still require a unique reflection plane and paired skeleton forks.
        body = np.argmax(components.area * components.hollow)
        plane = _layer_plane(mesh.vertices[labels == body], surface.scale, check, tolerance=.015)
        gaps = gaps & (np.arange(len(gaps)) == body)
    else:
        return
    gaps[layers] = True
    if plane is None or not gaps.any():
        return
    branch = _mirrored_branches(joints, parents, surface, plane)
    if not branch.any():
        return
    roots = branch[owners]
    lo, hi = components.source_range(roots, (heat > 0) & (roots != 0))
    parts = gaps & (lo < hi) & ~components.independent
    if parts.any():
        return BranchLimits(joints, parents, branch, parts[labels], *plane, surface.scale)


def limit_wall_spill(skin, points, joints, parents, surface, check):
    """Fade weak, cross-plane diffusion on coupled hollow surfaces."""
    if not surface.thin_shell or surface.axis is None:
        return
    branch = _mirrored_branches(joints, parents, surface)
    if not branch.any():
        return
    axis = surface.axis
    center = surface.center[axis]
    width = 1.25 * (joints[:, axis] - center)
    width[0] = 1  # index 0 denotes an unpaired influence
    for start in range(0, len(skin), 16384):
        check()
        block = slice(start, start + 16384)
        ids, w = skin.ids[block], skin.weights[block]
        roots = branch[ids]
        side = (points[block, axis, None] - center) / width[roots]
        rows = np.flatnonzero(((roots != 0) & (side < 1) & (w > 0)).any(1))
        if not len(rows):
            continue
        w, roots = w[rows], roots[rows]
        # Preserve a firmly bound extremity even where it touches the
        # plane. Transfer only the diffuse part to the shared fork.
        mass = _branch_mass(roots, w)
        fade = (1 - _smoothstep(side[rows])) * (1 - _smoothstep(2 * mass - 1))
        _return_to_forks(skin, start + rows, roots, parents, fade)


def _fork_sources(heads, links, surface, points, distance, ends, check):
    """Let a thick trunk compete for skin near the base of its branches."""
    if surface.thin_shell:
        return
    forks = np.bincount(links[1:], minlength=len(heads)) >= 2
    forks[0] = False  # no incoming segment
    if not forks.any():
        return
    # A few nearby area samples estimate clearance at the segment midpoint.
    # Ignore thin segments where sample spacing can dominate the estimate.
    parent = links.clip(min=0)
    mid = (heads + heads[parent]) * .5
    radius = cKDTree(surface.points).query(mid, k=3)[0][:, -1].clip(max=.125 * surface.scale)
    floor = .055 * surface.scale
    forks &= (radius > floor) & (norm(heads - heads[parent]) > 0)
    if not forks.any():
        return
    # Protect the continuation of the trunk and the connector at the
    # fork itself. Only consider side branches within three generations.
    direction = unit(heads - heads[parent])
    side = forks[parent] & ((direction * direction[parent]).sum(1) < .5)
    for start in range(0, len(points), 32768):
        check()
        block = slice(start, start + 32768)
        nearest = ends[block]
        width = np.maximum(radius[nearest], floor)
        best = distance[block].copy()
        child = links[nearest]
        for _ in range(3):
            ancestor = parent[child]
            rows = np.flatnonzero(side[child] & (radius[ancestor] > width))
            child = ancestor
            if not len(rows):
                continue
            joint = ancestor[rows]
            a = heads[links[joint]]
            delta = heads[joint] - a
            rel = points[start + rows] - a
            t = ((rel * delta).sum(1) / (delta * delta).sum(1)).clip(0, 1)
            offset = t[:, None] * delta - rel
            gap = norm(offset)
            score = gap / np.minimum(3., (radius[joint] / width[rows]) ** 2)
            take = (gap < 2 * radius[joint]) & (score < best[rows])
            # A limb separated from the trunk by an air gap keeps its
            # nearest source. Never promote an occluded trunk segment.
            if take.any() and surface.scene is not None:
                eps = surface.scale * 1e-5
                ray = unit(offset[take])
                hit, _ = surface.cast(points[start + rows[take]] + eps * ray, ray)
                take[take] = hit >= gap[take] - 2 * eps
            best[rows[take]] = score[take]
            ends[start + rows[take]] = joint[take]
            distance[start + rows[take]] = gap[take]


def share_overlapping_tips(skin, points, joints, parents, check):
    """Partition existing limb weights along an overlapping helper bone."""
    delta = joints - joints[parents]
    length = norm(delta)
    direction = unit(delta)
    degree = np.bincount(parents[1:], minlength=len(joints))
    for leaf in np.flatnonzero(degree == 0):
        # A short leaf nearly inside a longer sibling loses almost every
        # nearest-segment contest. Constrain the split to an unambiguous pair.
        parent = parents[leaf]
        if parent == 0 or degree[parent] != 2 or not length[leaf]:
            continue
        sibling, = np.flatnonzero((parents == parent) & (np.arange(len(joints)) != leaf))
        if (not degree[sibling] or length[sibling] <= 1.65 * length[leaf]
                or direction[sibling] @ direction[leaf] <= .96):
            continue
        # Split after diffusion so the helper cannot displace sources on
        # other limbs. Fade smoothly both along the bone and away from it.
        check()
        rows, slot = np.nonzero((skin.ids == parent) & (skin.weights > 0))
        for start in range(0, len(rows), 32768):
            check()
            block = slice(start, start + 32768)
            r, col = rows[block], slot[block]
            rel = (points[r] - joints[leaf]) / length[leaf]
            t = np.minimum(1.2 - .85 * np.abs(rel @ direction[leaf]), 2 - norm(rel))
            share = _smoothstep(t)
            amount = skin.weights[r, col] * share
            ids, weights = skin.ids[r], skin.weights[r]
            # Merge a pre-existing tip influence, then keep the four largest.
            same = ids == leaf
            amount += (weights * same).sum(1)
            weights[same] = 0
            weights[np.arange(len(r)), col] *= 1 - share
            weights = np.column_stack((weights, amount))
            ids = np.column_stack((ids, np.full(len(r), leaf)))
            order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
            skin.ids[r] = np.take_along_axis(ids, order, axis=1)
            top = np.take_along_axis(weights, order, axis=1)
            skin.weights[r] = top / top.sum(1)[:, None]


def _hidden_card_tips(points, joints, parents, components, cards, owners, heat):
    """Find attached layers that hide a leaf with no other surface support."""
    labels = components.labels
    degree = np.bincount(parents[1:], minlength=len(joints))
    hidden = (degree == 0) & (degree[parents] == 1)
    # Visible constraints or support on a solid surface take precedence.
    hidden[owners[(heat > 0) | ~cards[labels]]] = False
    if not hidden[owners].any():
        return
    # Reject cards spanning competing tips. Require multiple layers that
    # pass near the pivot and mostly follow the same two segments.
    tips = np.flatnonzero(cards[labels] & (degree[owners] == 0))
    first = np.full(len(cards), len(joints), np.int32)
    last = np.full(len(cards), -1, np.int32)
    np.minimum.at(first, labels[tips], owners[tips])
    np.maximum.at(last, labels[tips], owners[tips])
    unique = (first == last) & hidden[last]
    rows = np.flatnonzero(unique[labels])
    leaf = last[labels[rows]]
    parent = parents[leaf]
    along = (owners[rows] == leaf) | (owners[rows] == parent)
    votes = np.bincount(labels[rows[along]], minlength=len(cards))
    length = norm(joints - joints[parents])
    close = norm(points[rows] - joints[leaf]) < .5 * length[leaf]
    supported = votes >= .7 * components.size
    anchors = rows[close & (owners[rows] == parent)]
    supported &= np.bincount(labels[anchors], minlength=len(cards)) > 0
    parts = np.flatnonzero(supported)
    layers = np.bincount(last[parts], minlength=len(joints))
    parts = parts[layers[last[parts]] >= 2]
    if not len(parts):
        return
    result = np.full(len(cards), -1, np.int32)
    result[parts] = last[parts]
    return result


def _bind_card_tips(skin, points, joints, parents, labels, owners, tips, check):
    # Use one axial profile across layers, independent of tessellation.
    # Preserve the projected attachment, blend to the incoming segment,
    # then transfer smoothly to the leaf past its pivot.
    rows = np.flatnonzero(tips[labels] >= 0)
    leaf = tips[labels[rows]]
    rows = rows[(owners[rows] == leaf) | (owners[rows] == parents[leaf])]
    delta = joints - joints[parents]
    length = norm(delta)
    for start in range(0, len(rows), 16384):
        check()
        r = rows[start:start + 16384]
        tip = tips[labels[r]]
        base = parents[tip]
        axis = delta[tip] / length[tip, None]
        rel = (points[r] - joints[base]) / length[tip, None]
        t = (rel * axis).sum(1)
        radial = norm(rel - t[:, None] * axis)
        blend = _smoothstep(t / 1.4) * _smoothstep(2 * (1 - radial))
        share = _smoothstep((t - .25) / 1.75)
        ids, top = _merge(np.column_stack((skin.ids[r], base, tip)),
                          np.column_stack((skin.weights[r] * (1 - blend[:, None]),
                                           blend * (1 - share), blend * share)))
        skin.ids[r] = ids
        skin.weights[r] = top / top.sum(1)[:, None]


def _vertex_area(mesh):
    # Several passes need it, and a solve never edits its mesh.
    cached = getattr(mesh, "_vertex_area", None)
    if cached is None or len(cached) != len(mesh.vertices):
        cached = np.bincount(mesh.faces.ravel(), weights=mesh.area.repeat(3) / 3,
                             minlength=len(mesh.vertices))
        try:
            mesh._vertex_area = cached
        except AttributeError:
            pass
    return cached.copy()


def _heat(mesh, distance, scale):
    return np.minimum(50., 4 * _vertex_area(mesh) / (distance**2 + (scale * 1e-5)**2))


def _segments(joints, parents, scale):
    """A segment rotates with its parent. Give leaves a short outward segment."""
    leaves = np.flatnonzero(np.bincount(parents[1:], minlength=len(joints)) == 0)
    delta = joints[leaves] - joints[parents[leaves]]
    tips = joints[leaves] + unit(delta) * np.minimum(norm(delta) * .35, .04 * scale)[:, None]
    return np.vstack((joints, tips)), np.r_[parents, leaves]


def panel_sources(asset, mesh, surface, owners, distance, heat, reach, check):
    """Seed each disconnected membrane from its own branch on both layers."""
    branches = panel_branches(asset, surface)
    if not branches:
        return []
    labels = surface.appendages.vertex_panel[mesh.node_to_original]
    panels = []
    for k, ids in branches.items():
        check()
        rows = np.flatnonzero(labels == k)
        if surface.fluttering:
            # An explicit rigid attachment needs no line-of-sight test.
            ids = ids[:1]
            owners[rows] = ids[0]
            distance[rows] = 0
            reach[ids[0]] = norm(mesh.vertices[rows] - asset.joints[ids[0]]).max()
        else:
            # Local parent indices, with the incoming torso edge excluded.
            links = np.searchsorted(ids, asset.parents[ids])
            links[0] = -1
            heads, links = _segments(asset.joints[ids].astype(float), links, surface.scale)
            distance[rows], ends = nearest_bones(mesh.vertices[rows], heads, links, check)
            owners[rows] = ids[links[ends]]
        panels.append((rows, ids))
    # The second surface of a double-sided panel can occlude the entire
    # first surface. A measured panel already establishes their attachment.
    local = _heat(mesh, distance, surface.scale)
    for rows, _ in panels:
        heat[rows] = local[rows]
    return panels


def isolate_wings(skin, panels, owners, asset, surface):
    """Enforce ownership after card transfer and any other cross-part blends."""
    for rows, ids in panels:
        if len(ids) == 1:
            skin.ids[rows, 0] = ids[0]
            skin.weights[rows] = (1, 0, 0, 0)
            continue
        weights = np.where(np.isin(skin.ids[rows], ids), skin.weights[rows], 0.)
        total = weights.sum(1)
        skin.weights[rows] = weights / np.maximum(total[:, None], 1e-8)
        empty = rows[total < 1e-8]
        skin.ids[empty, 0] = owners[empty]
        skin.weights[empty] = (1, 0, 0, 0)
    if surface.fluttering:
        # A control can also pick up stray weights outside a traced panel,
        # or belong to a decoded wing without any separate component.
        remap = np.arange(asset.J, dtype=skin.ids.dtype)
        for ids in wing_groups(asset, surface):
            if len(ids) == 2 and not (asset.parents == ids[1]).any():
                remap[ids[1]] = ids[0]
        rows = np.flatnonzero((remap[skin.ids] != skin.ids).any(1))
        if len(rows):
            skin.ids[rows], skin.weights[rows] = _merge(remap[skin.ids[rows]], skin.weights[rows])


def isolate_supports(skin, mesh, components, asset, region, check):
    """Return leg spill on outstretched limbs to the leg's torso attachment."""
    x, _, z = mesh.vertices.T
    x = x - region.center
    h = (z - region.floor) / region.height
    labels = components.labels
    # Detached feathers can extend well inside the crop at the shoulder.
    # Never classify an entire connected body as a wing.
    outer = np.zeros(len(components.size), bool)
    outer[labels[abs(x) > region.half_width]] = True
    outer[labels[h < .25]] = False
    detached = outer[labels]
    legs = branches(region, asset.joints, asset.parents)
    for (pair, side), ids in legs.items():
        check()
        limb = np.zeros(asset.J, bool)
        limb[ids] = True
        offset = region.pairs[pair, 0]
        # Blend across the midline and around the shoulder on continuous
        # meshes. Keep the lower leg and toes unrestricted on their own side.
        keep = np.minimum((side * x / offset + .4) / .8, (.72 - h) / .16)
        keep = np.minimum(keep, (region.half_width - abs(x)) / (.2 * region.half_width))
        keep[detached] = 0
        keep[(h < .25) & (side * x > 0)] = 1
        rows = np.flatnonzero((keep < 1) & limb[skin.ids].any(axis=1))
        for start in range(0, len(rows), 32768):
            check()
            block = rows[start:start + 32768]
            old = skin.ids[block]
            weights = skin.weights[block]
            moved = weights * limb[old] * (1 - _smoothstep(keep[block, None]))
            anchor = np.full(len(block), asset.parents[ids[0]], dtype=old.dtype)
            new, values = _merge(np.column_stack((old, anchor)),
                                 np.column_stack((weights - moved, moved.sum(1))))
            skin.ids[block] = new
            skin.weights[block] = values / values.sum(axis=1, keepdims=True)

    # Tiny feather cards straddling the shoulder can shear when only one
    # corner follows a leg. Share one blend per card, preserving wing panels.
    cards = components.cards & ~components.independent & ~outer
    if not legs or not cards.any():
        return
    leg_ids = np.concatenate(list(legs.values()))
    affected = (np.isin(skin.ids, leg_ids) & (skin.weights > .001)).any(axis=1)
    cards &= np.bincount(labels[affected], minlength=len(cards)) > 0
    rows = np.flatnonzero(cards[labels])
    if not len(rows):
        return
    rows = rows[np.argsort(labels[rows])]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(labels[rows])), len(rows)]
    for start in range(0, len(starts) - 1, 1024):
        check()
        bounds = starts[start:start + 1025]
        block = rows[bounds[0]:bounds[-1]]
        group = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
        total = np.zeros((len(bounds) - 1, asset.J), np.float32)
        np.add.at(total, (group[:, None], skin.ids[block]), skin.weights[block])
        ids, weights = select_top_k(total, 4)
        skin.ids[block] = ids[group]
        skin.weights[block] = (weights / weights.sum(axis=1, keepdims=True))[group]


def _blocked_sources(mesh, surface, start, ray, distance):
    """Test visibility from a contiguous block of welded vertices."""
    points = mesh.vertices[start:start + len(ray)]
    eps = surface.scale * 1e-5
    hit, facing, face = surface.cast_faces(points + eps * ray, ray)
    limit = distance - 2 * eps
    blocked = hit < limit
    # A ray coplanar with an incident triangle to float32 precision can
    # hit that triangle anywhere along its path. Only retry such self-hits.
    tolerance = 4 * np.finfo(np.float32).eps * surface.scale
    rows = np.flatnonzero(blocked & (face >= 0) & (abs(facing) * distance <= tolerance))
    if not len(rows):
        return blocked
    tri = mesh.original_to_node[surface.faces[face[rows]]]
    own = (tri == (start + rows)[:, None]).any(1)
    retry = rows[own]
    if len(retry):
        # Shift out of the plane so a real wall behind it still blocks heat.
        u, v, w = mesh.vertices[tri[own]].astype(float).transpose(1, 0, 2)
        normal = unit(np.cross(v - u, w - u))
        normal[facing[retry] < 0] *= -1
        origin = points[retry] + eps * (ray[retry] + normal)
        hit, _ = surface.cast(origin, ray[retry])
        blocked[retry] = hit < limit[retry]
    return blocked


def sources(asset, mesh, surface, check):
    joints = asset.joints.astype(float)
    heads, links = _segments(joints, asset.parents, surface.scale)
    points = mesh.vertices
    distance, ends = nearest_bones(points, heads, links, check)
    _fork_sources(heads, links, surface, points, distance, ends, check)
    owners = links[ends]
    # Integrated heat scales with local surface area, so increasing the
    # tessellation doesn't make joint transitions sharper.
    heat = _heat(mesh, distance, surface.scale)
    for start in range(0, len(points), 32768):
        check()
        s = slice(start, start + 32768)
        p = points[s]
        a = heads[owners[s]]
        d = unit(heads[ends[s]] - a)
        target = a + d * np.clip(((p - a) * d).sum(1), 0, norm(heads[ends[s]] - a))[:, None]
        ray = unit(target - p)
        if surface.scene is not None:
            heat[s][_blocked_sources(mesh, surface, start, ray, distance[s])] = 0

    reach = np.zeros(len(joints))
    np.maximum.at(reach, links[1:], norm(heads[1:] - heads[links[1:]]))
    return owners, distance, heat, reach


def _sheet_attachment(mesh, components, owners, rows, roots, parents, local, scale):
    """Find a hidden solid core under long sheets at a branch junction."""
    labels = components.labels
    # Include the incoming segment so the skin can fade back into the
    # body. Never borrow evidence from sheets over a different segment.
    base = np.full(len(components.size), -1, np.int32)
    base[labels[rows]] = roots
    branch = base[labels]
    samples = np.flatnonzero((branch > 0) & ((owners == branch) | (owners == parents[branch])))
    body = np.flatnonzero(local)
    if not len(samples) or not len(body):
        return body[:0]
    points = mesh.vertices
    gap, idx = cKDTree(points[samples]).query(points[body])
    nearest = samples[idx]
    match = (gap < .02 * scale) & (owners[body] == owners[nearest])
    # A parent-only contact cannot establish support for a hidden child.
    supported = np.unique(owners[body[match & (owners[body] == branch[nearest])]])
    components.attachment[samples] = np.isin(branch[samples], supported)
    return body[match & components.attachment[nearest]]


def _terminal_chains(parents, degree):
    # Index unbranched chains by the first joint after a fork.
    chain = np.arange(len(parents))
    for j, parent in enumerate(parents[1:], 1):
        if degree[parent] == 1:
            chain[j] = chain[parent]
    terminal = ~np.isin(chain, chain[degree > 1])
    return chain, terminal


def recover_sources(mesh, components, owners, heat, distance, parents, scale, check):
    """Restore direct layer correspondences before inferring hidden chains."""
    labels, size = components.labels, components.size
    if len(size) < 2:
        return
    restore = np.zeros(len(labels), bool)
    copies = match_layers(mesh, components, owners, heat, scale, check)
    if copies is not None:
        restore[copies] = True
    lit = (heat > 0) | restore
    body = labels == components.area.argmax()
    degree = np.bincount(parents[1:], minlength=len(parents))
    chain, terminal = _terminal_chains(parents, degree)
    near = distance < .055 * scale
    local = body & near
    total = np.bincount(owners[local], minlength=len(parents))
    seen = np.bincount(owners[local & lit], minlength=len(parents))
    blocked = terminal & (total >= 8) & (seen < .05 * total)
    # Require two successive blocked joints visible together on a secondary
    # component. Isolated occlusions and regular limb contacts stay blocked.
    rows = np.flatnonzero(~body & near & lit & blocked[owners])
    if len(rows):
        key = labels[rows].astype(np.int64) * len(parents)
        parent = parents[owners[rows]]
        paired = (parent >= 0) & np.isin(key + parent, key + owners[rows])
        supported = np.unique(chain[owners[rows[paired]]])
        restore |= local & blocked[owners] & np.isin(chain[owners], supported)

    # Long open sheets may surround a chain far beyond the solid surface.
    # A single visible corner must not rigidly pin the entire sheet.
    sheets = components.sheets & ~components.independent
    if sheets.any():
        rows = np.flatnonzero(sheets[labels])
        lo = np.full((len(size), 3), np.inf)
        hi = -lo
        np.minimum.at(lo, labels[rows], mesh.vertices[rows])
        np.maximum.at(hi, labels[rows], mesh.vertices[rows])
        visible = np.bincount(labels[lit], minlength=len(size))
        long = ((hi - lo).max(1) > .15 * scale) & (visible < .5 * size)
        rows = rows[long[labels[rows]] & terminal[owners[rows]]]
        if len(rows):
            keys = labels[rows].astype(np.int64) * len(parents) + chain[owners[rows]]
            _, inverse, votes = np.unique(keys, return_inverse=True, return_counts=True)
            first = np.full(len(votes), len(parents))
            last = np.zeros(len(votes))
            np.minimum.at(first, inverse, owners[rows])
            np.maximum.at(last, inverse, owners[rows])
            take = (votes[inverse] >= .7 * size[labels[rows]]) & (last[inverse] > first[inverse])
            restore[rows[take]] = True
            # These sheets span several segments on a single chain. Keep
            # their solve even if they also pass close to another surface.
            components.independent[labels[rows[take]]] = True
            # A short underlying stump may touch just the first segment,
            # so it cannot pass the two-consecutive-joint test above.
            roots = chain[owners[rows]]
            hidden = take & blocked[roots] & (roots > 0)
            if hidden.any():
                core = _sheet_attachment(mesh, components, owners, rows[hidden], roots[hidden],
                                         parents, local, scale)
                restore[core] = True
    if restore.any():
        heat[restore] = _heat(mesh, distance, scale)[restore]


def prune(skin, points, joints, distance, reach, scale):
    """A lower bound to distance from any segment owned by this joint."""
    empty = np.empty(len(skin), bool)

    def rows(part):
        limit = 3 * distance[part] + .06 * scale
        weights = skin.weights[part]
        for slot in range(4):
            ids = skin.ids[part, slot]
            far = norm(points[part] - joints[ids]) - reach[ids] > limit
            weights[far, slot] = 0
        total = weights.sum(1)
        weights /= np.maximum(total, 1e-12)[:, None]
        empty[part] = total < 1e-8

    parallel_rows(rows, len(skin), min_chunk=32768)
    return empty


def _interpolate(points, mesh, faces, tree, skin, bound=np.inf):
    """Project onto nearby solved triangles and merge shared joint IDs.

    Candidates whose centroid lies beyond *bound* are skipped; a row with
    none left returns an infinite gap.
    """
    from trimesh.triangles import closest_point, points_to_barycentric

    k = min(len(faces), 6)
    centroid, near = tree.query(points, k=k, distance_upper_bound=bound)
    absent = ~np.isfinite(centroid).reshape(-1)
    near = near.reshape(-1)
    near[absent] = 0
    triangles = faces[near]
    closest = closest_point(mesh.vertices[triangles], points.repeat(k, axis=0))
    dist = norm(closest.reshape(-1, k, 3) - points[:, None])
    dist.reshape(-1)[absent] = np.inf
    best = dist.argmin(1) + np.arange(len(points)) * k
    tri = triangles[best]
    bary = points_to_barycentric(mesh.vertices[tri].astype(float), closest[best])
    bary = np.nan_to_num(bary, nan=0., posinf=0., neginf=0.).clip(0, 1)
    ids = skin.ids[tri].reshape(-1, 12)
    weights = (skin.weights[tri] * bary[:, :, None]).reshape(-1, 12)
    ids, weights = _merge(ids, weights)
    return ids, weights, dist.min(1), tri[:, 0]


def _smooth_cards(skin, faces, gaps, scale, check):
    """Relax projected tips within each sheet, keeping contact points anchored."""
    nodes, inverse = np.unique(faces.ravel(), return_inverse=True)
    tri = inverse.reshape(-1, 3)
    edges = csr_matrix((np.ones(tri.size, np.float32), (tri.ravel(), tri[:, [1, 2, 0]].ravel())),
                       shape=(len(nodes), len(nodes)))
    graph = edges + edges.T
    graph.setdiag(1)
    graph.data.fill(1)
    graph = graph.multiply(1 / graph.sum(1)).tocsr()
    ids = skin.ids[nodes]
    source = csr_matrix((skin.weights[nodes].ravel(), (np.arange(len(nodes)).repeat(4), ids.ravel())),
                        shape=(len(nodes), max(4, int(ids.max()) + 1)))
    blend = np.clip(gaps[nodes] / (.02 * scale), 0, 1).astype(np.float32)[:, None]
    weights = source
    anchors = source.multiply(1 - blend)
    for _ in range(3):
        check()
        weights = anchors + (graph @ weights).multiply(blend)
    for start in range(0, len(nodes), 4096):
        check()
        block = slice(start, start + 4096)
        ids, w = select_top_k(weights[block].toarray(), 4)
        # Padding columns may exceed the joint count on short skeletons.
        skin.ids[nodes[block]] = np.where(w > 0, ids, 0)
        skin.weights[nodes[block]] = w / w.sum(1)[:, None]


def _nearby_parts(points, parts, count, scale, check):
    """Group touching pieces for voting only. Never weld their diffusion graphs."""
    if len(parts) < 2 or parts.min() == parts.max():
        return parts
    tree = cKDTree(points)
    target = parts.copy()
    for start in range(0, len(points), 65536):
        check()
        block = slice(start, start + 65536)
        # Bound both the search and the number of edges on dense layers.
        gap, idx = tree.query(points[block], k=min(4, len(points)), workers=cpu_workers())
        other = parts[idx]
        contact = (other != parts[block, None]) & (gap < .015 * scale)
        rows = np.flatnonzero(contact.any(1))
        target[start + rows] = other[rows, contact[rows].argmax(1)]
    cross = target != parts
    graph = csr_matrix((np.ones(cross.sum(), bool), (parts[cross], target[cross])),
                       shape=(count, count))
    _, groups = connected_components(graph, directed=False)
    return groups[parts]


def _resolve_fork_ties(mesh, skin, detached, components, owners, distance, scale, check, asset):
    """Keep ambiguous nearest-segment fallbacks on a locally supported limb."""
    labels, size = components.labels, components.size
    parents = asset.parents
    degree = np.bincount(parents[1:], minlength=len(parents))
    forks = degree > 1
    if not forks.any():
        return
    rows = np.flatnonzero(detached[labels] & (distance > .08 * scale))
    if not forks[owners[rows]].any():
        return
    chain, terminal = _terminal_chains(parents, degree)
    if not terminal[owners[rows]].any():
        return
    parts = labels[rows]
    group = _nearby_parts(mesh.vertices[rows], parts, len(size), scale, check)
    # Count surface area, not vertices. Multiple segments of the same
    # unbranched limb vote together, including its outward leaf extension.
    mass = _vertex_area(mesh)[rows]
    votes = csr_matrix((mass, (group, chain[owners[rows]])), shape=(len(size), len(parents))).tocoo()
    area = np.bincount(group, weights=mass)
    supported = terminal[votes.col] & (votes.data >= .7 * area[votes.row])
    winner = np.full(len(size), -1, np.int32)
    winner[votes.row[supported]] = votes.col[supported]
    candidates = (winner[group] >= 0) & forks[owners[rows]]
    rows = rows[candidates]
    roots = winner[group[candidates]]
    for root in np.unique(roots):
        check()
        # Only displace an ancestor fork, never a competing limb. Recompute
        # exact segment distances without the connector owned by the fork.
        ancestors = np.zeros(len(parents), bool)
        parent = parents[root]
        while parent >= 0:
            ancestors[parent] = True
            parent = parents[parent]
        target = rows[(roots == root) & ancestors[owners[rows]]]
        ids = np.flatnonzero(chain == root)
        if not len(target) or len(ids) < 2:
            continue
        heads, links = _segments(asset.joints[ids].astype(float), np.arange(len(ids)) - 1, scale)
        gap, ends = nearest_bones(mesh.vertices[target], heads, links, check)
        tied = gap <= 1.05 * distance[target]
        skin.ids[target[tied], 0] = ids[links[ends[tied]]]


def _limit_detached_projections(skin, projected, rows, gaps, labels, detached, parents,
                                contact, remote, check):
    """Keep a distant donor on another limb from capturing a free corner."""
    degree = np.bincount(parents[1:], minlength=len(parents))
    if not (degree > 1).any():
        return
    near = np.flatnonzero(detached[labels[rows]] & (gaps[rows] < contact))
    if not len(near):
        return
    chain, terminal = _terminal_chains(parents, degree)
    # Require all contacts to agree on a terminal chain, both geometrically
    # and in the solved weights. Different joints on that chain can blend.
    parts = labels[rows[near]]
    roots = chain[skin.ids[rows[near], 0]]
    same = chain[projected.ids[near]] == roots[:, None]
    supported = terminal[roots] & ((projected.weights[near] * same).sum(1) >= .7)
    anchor = np.full(len(detached), -1, np.int32)
    np.maximum.at(anchor, parts, roots)
    anchor[parts[~supported | (anchor[parts] != roots)]] = -1

    # Reject the projection before card smoothing and rigid attachment.
    # Leave real contacts, ambiguous parts and joint transitions intact.
    for start in range(0, len(rows), 16384):
        check()
        block = rows[start:start + 16384]
        root = anchor[labels[block]]
        far = remote[block] & (gaps[block] >= contact) & np.isfinite(gaps[block])
        idx = np.flatnonzero(far & (root == chain[skin.ids[block, 0]]))
        if not len(idx):
            continue
        ids = projected.ids[start + idx]
        weights = projected.weights[start + idx]
        # A blended donor that still supports the attached limb can carry
        # a legitimate transition. Require a majority on one disjoint
        # terminal chain, so a trace influence cannot veto a torso donor.
        overlap = ((chain[ids] == root[idx, None]) & (weights > 0)).any(1)
        dominant = _branch_mass(chain[ids], weights) > .5
        reject = ~overlap & (terminal[ids] & dominant).any(1)
        gaps[block[idx[reject]]] = np.inf


def transfer(mesh, skin, missing, components, owners, distance, scale, check, asset=None, heat=None):
    """Attach nearby sheets and fill missing rows. Return whether weights changed."""
    labels, parts, size = components.labels, components.parts, components.size
    cards = components.cards & ~components.independent
    attached = components.attachment & ~missing
    rows = np.flatnonzero(missing | cards[labels] | attached)
    if not len(rows):
        return False
    skin.ids[missing] = 0
    skin.ids[missing, 0] = owners[missing]
    skin.weights[missing] = (1, 0, 0, 0)
    # Only fully unheated pieces lack local constraints. A failed solve,
    # a seam or an unused vertex is not evidence of a detached part.
    detached = np.zeros(len(size), bool)
    if asset is not None and heat is not None and missing.any():
        detached = np.bincount(labels[missing & (heat == 0)], minlength=len(size)) == size
        detached &= components.area > 0
        _resolve_fork_ties(mesh, skin, detached, components, owners, distance, scale, check, asset)
    # A self-supported sheet is never a donor. Only its attachment can
    # blend with the underlying solved surface.
    donors = ~(components.cards | components.independent)
    solved = ~missing[mesh.faces].any(1) & donors[parts]
    area = np.bincount(parts, weights=mesh.area * solved)
    faces = mesh.faces[solved & (area[parts] >= .005 * area.max())]
    if not len(faces):
        return bool(missing.any())
    corners = mesh.vertices[faces]
    centers = corners.mean(1)
    # Projections farther than the local limit are discarded below. Such a
    # triangle's centroid is within the limit plus its own radius, so the
    # bound skips only candidates that cannot be used. Far detached parts
    # make unbounded searches on a compact tree very slow.
    radius = float(norm(corners - centers[:, None]).max())
    limit = .08 * scale
    tree = cKDTree(centers, compact_nodes=False, balanced_tree=False)
    del corners, centers
    bound = (limit + radius) * 1.001
    projected = skin.take(rows)
    found = np.empty(len(rows))
    body = components.area.argmax()

    # Each row expands to six candidate triangles. Limit both the scratch
    # space per thread and the total number of chunks between checks.
    chunk = 4096
    batch = chunk * min(cpu_workers(), 8)

    def project(chunks):
        part = slice(start + chunks.start * chunk, min(start + chunks.stop * chunk, stop))
        block = rows[part]
        ids, weights, gap, donor = _interpolate(mesh.vertices[block], mesh, faces, tree, skin, bound)
        total = weights.sum(1)
        local = (gap <= limit) & (total > 1e-8)
        local &= ~attached[block] | (labels[donor] == body)
        found[part] = np.where(local, gap, np.inf)
        projected.ids[part] = ids
        projected.weights[part] = weights / np.maximum(total[:, None], 1e-8)

    for start in range(0, len(rows), batch):
        check()
        stop = min(start + batch, len(rows))
        parallel_rows(project, (stop - start + chunk - 1) // chunk, min_chunk=1)
    gaps = np.full(len(skin), np.inf)
    gaps[rows] = found

    contact = .0075 * scale
    if detached.any():
        _limit_detached_projections(skin, projected, rows, gaps, labels, detached,
                                    asset.parents, contact, distance > .08 * scale, check)

    # Require contact at the base. Only a supported hidden tip can bend
    # independently beyond the range of a valid body projection.
    nearest = np.full(len(size), np.inf)
    np.minimum.at(nearest, labels[rows], gaps[rows])
    cards &= nearest < contact
    tips = None
    if asset is not None and heat is not None and cards.any():
        tips = _hidden_card_tips(mesh.vertices, asset.joints, asset.parents, components,
                                 cards, owners, heat)
    outside = labels[rows[~np.isfinite(gaps[rows])]]
    cards[outside] = False if tips is None else tips[outside] >= 0
    local = cards[labels[rows]] & np.isfinite(gaps[rows])
    local |= missing[rows] & (gaps[rows] <= distance[rows] + .01 * scale)
    skin.ids[rows[local]] = projected.ids[local]
    skin.weights[rows[local]] = projected.weights[local]
    contacts = np.flatnonzero(attached[rows] & (gaps[rows] < .035 * scale))
    for start in range(0, len(contacts), 4096):
        check()
        a = contacts[start:start + 4096]
        r = rows[a]
        keep = _smoothstep((gaps[r, None] / scale - .005) / .03)
        ids, top = _merge(np.column_stack((skin.ids[r], projected.ids[a])),
                          np.column_stack((keep * skin.weights[r], (1 - keep) * projected.weights[a])))
        skin.ids[r] = ids
        skin.weights[r] = top / top.sum(1)[:, None]
    if cards.any():
        _smooth_cards(skin, mesh.faces[cards[parts]], gaps, scale, check)
    if tips is not None:
        _bind_card_tips(skin, mesh.vertices, asset.joints, asset.parents, labels, owners, tips, check)

    # Keep tiny, fully unheated decorations rigid at the nearest attachment.
    small = ~cards & (size <= 32) & (size == np.bincount(labels[missing], minlength=len(size)))
    candidates = rows[small[labels[rows]] & local]
    anchors = np.full(len(size), -1, np.int32)
    candidates = candidates[np.argsort(gaps[candidates])]
    _, first = np.unique(labels[candidates], return_index=True)
    anchors[labels[candidates[first]]] = candidates[first]
    attached = rows[anchors[labels[rows]] >= 0]
    extent = np.zeros(len(size))
    anchor = anchors[labels[attached]]
    np.maximum.at(extent, labels[attached], norm(mesh.vertices[attached] - mesh.vertices[anchor]))
    rigid = attached[extent[labels[attached]] < .05 * scale]
    skin.ids[rigid] = skin.ids[anchors[labels[rigid]]]
    skin.weights[rigid] = skin.weights[anchors[labels[rigid]]]
    return bool(missing.any() or cards.any() or len(contacts))
