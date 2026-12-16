"""Detect paired supports below extra lateral limbs in model space (Z up)."""
from dataclasses import dataclass, replace

import numpy as np

from src.errors import GenerationError
from ..info.asset import Asset
from . import validate
from .completion import _groups, _replace
from .geometry import nearest_bones, norm


@dataclass(frozen=True)
class Supports:
    # Each row is the positive X offset and Y coordinate of a mirrored pair.
    pairs: np.ndarray
    center: float
    floor: float
    height: float
    half_width: float

    @property
    def spacing(self):
        return self.pairs[1, 1] - self.pairs[0, 1]


@dataclass(frozen=True)
class Region(Supports):
    origin: np.ndarray
    scale: float
    global_count: int
    feet: np.ndarray | None


def _supports(vertices, faces, center, height, z):
    """Intersect each crossing triangle once, independent of seams and vertex density."""
    below = vertices[:, 2] < z
    side = below[faces]
    crossings = side & ~side[:, [2, 0, 1]]
    # Bound the cost of sorting pathological or highly layered sections.
    if not 12 <= np.count_nonzero(crossings) <= 131072:
        return
    i, k = np.nonzero(crossings)
    a, b = vertices[faces[i, k]], vertices[faces[i, k - 1]]
    x, y = (a[:, :2] + (b - a)[:, :2] * ((z - a[:, 2]) / (b - a)[:, 2])[:, None]).T
    x -= center
    order = np.argsort(y)
    gaps = np.flatnonzero(np.diff(y[order]) > .055 * height) + 1
    if not 1 <= len(gaps) <= 4:
        return
    pairs = []
    for group in np.split(order, gaps):
        # A low tail can be a third section, but crosses the midline.
        if np.min(abs(x[group])) < .012 * height:
            continue
        sides = []
        for sign in (-1, 1):
            ids = group[x[group] * sign > 0]
            if len(ids) < 3:
                return
            xy = np.column_stack((x[ids] * sign, y[ids]))
            if np.ptp(xy, axis=0).max() > .25 * height:
                return
            sides.append((xy.min(0) + xy.max(0)) / 2)
        if np.max(abs(sides[0] - sides[1])) > .035 * height:
            return
        pairs.append(np.mean(sides, axis=0))
    if len(pairs) == 2 and pairs[1][1] - pairs[0][1] > .3 * height:
        return np.array(pairs), abs(x).max()


def paired_sections(asset, center, floor, height, levels, tolerance):
    sections = [_supports(asset.vertices, asset.faces, center, height, floor + t * height)
                for t in levels]
    if any(section is None for section in sections):
        return
    (a, left), (b, right) = sections
    if np.max(abs(a - b)) <= tolerance * height:
        return (a + b) / 2, max(left, right)


def has_area(vertices, faces):
    for start in range(0, len(faces), 65536):
        a, b, c = vertices[faces[start:start + 65536]].transpose(1, 0, 2)
        if np.any(norm(np.cross(b - a, c - a)) > 0):
            return True
    return False


def body_view(asset, global_count):
    """Keep a shared trunk and four feet while masking outstretched arms or wings."""
    v, f = asset.vertices, asset.faces
    lo, hi = v.min(0), v.max(0)
    width, depth, height = hi - lo
    if height <= 0 or depth < .3 * height or width < .5 * height:
        return
    center = (lo[0] + hi[0]) / 2
    sections = paired_sections(asset, center, lo[2], height, (.115, .17), .095)
    if sections is None:
        return
    pairs, outside = sections
    half_width = 1.55 * outside
    # Require genuinely bilateral reach above the supports. A single prop,
    # or the normal breadth of a quadruped's shoulders, is insufficient.
    x = v[:, 0] - center
    high = v[:, 2] > lo[2] + .35 * height
    for sign in (-1, 1):
        if np.count_nonzero(high & (sign * x > 2.25 * outside)) < max(4, .005 * len(v)):
            return
    keep = abs(x) < half_width
    if height > depth:
        # A tall vertical torso still dominates a narrow crop. Leave the
        # shoulder girdle and the lower back in both views for registration.
        keep &= v[:, 2] < lo[2] + .675 * height
    faces = f[keep[f].all(axis=1)]
    if not len(faces):
        return
    used = np.zeros(len(v), bool)
    used[faces] = True
    points = v[used]
    lower, upper = points.min(0), points.max(0)
    origin = (lower + upper) / 2
    scale = (upper - lower).max() / 2
    if scale < .35 * height or not has_area(v, faces):
        return
    proxy = Asset.from_data(vertices=(v - origin) / scale, faces=faces,
                            cls=asset.cls, path=asset.path)
    low = _supports(v, f, center, height, lo[2] + .065 * height)
    feet = None
    if low is not None and np.max(abs(low[0] - pairs)) < .09 * height:
        feet = np.column_stack((low[0], np.full(2, lo[2] + .065 * height)))
    return Region(pairs, center, lo[2], height, half_width, origin, scale, global_count, feet), proxy


def branches(region, joints, parents, *, reach=.15):
    """Match whole lateral subtrees, never just a low terminal or a tail."""
    x, y, z = joints.T
    x = x - region.center
    h = (z - region.floor) / region.height
    margin = min(.025 * region.height, .3 * region.pairs[:, 0].min())
    gap = region.spacing
    found = {}
    for ids in _groups(parents, abs(x) > margin):
        start = ids[0]
        if not start or not 3 <= len(ids) <= 32 or h[start] < .26:
            continue
        sign = int(np.sign(x[start]))
        if (np.any(sign * x[ids] < 0) or abs(x[ids]).max() > region.half_width
                or h[ids].max() > .75 or h[ids].min() < -.05):
            continue
        feet = ids[h[ids] <= reach]
        if not len(feet):
            continue
        for pair, (offset, position) in enumerate(region.pairs):
            near = abs(y[feet] - position) < min(.17 * region.height, .38 * gap)
            if (abs(y[ids] - position).max() < .48 * gap
                    and np.any(near & (abs(x[feet] * sign - offset) < .7 * offset))):
                found[pair, sign] = ids
    return found


def donors(region, rows):
    """Undo the proxy transform. Local predictions never enter global ranking."""
    for row in rows:
        if row.error is not None:
            continue
        try:
            validate(row.joints, row.parents, row.joint_names)
        except GenerationError:
            continue
        joints = row.joints * region.scale + region.origin
        parents = row.parents
        # A crop can end both shins one joint early. Only continue a
        # descending leaf when a third, lower cross section confirms its path.
        if region.feet is not None:
            for (pair, side), ids in branches(region, joints, parents, reach=.22).items():
                tip = ids[joints[ids, 2].argmin()]
                if (joints[tip, 2] <= region.floor + .15 * region.height
                        or np.any(parents == tip) or joints[parents[tip], 2] <= joints[tip, 2]):
                    continue
                foot = region.feet[pair].copy()
                foot[0] = region.center + side * foot[0]
                if norm(foot[:2] - joints[tip, :2]) < .06 * region.height:
                    joints = np.vstack((joints, foot))
                    parents = np.append(parents, tip)
        yield joints, parents, branches(region, joints, parents)


def _graft(region, asset, pair, sides, local):
    """Select a donor by foot alignment and proximity to a common trunk fork."""
    offset, position = region.pairs[pair]
    x, y, z = asset.joints.T
    central = abs(x - region.center) < .3 * region.pairs[:, 0].min()
    for i in range(1, asset.J):
        central[i] &= central[asset.parents[i]]
    h = (z - region.floor) / region.height
    trunk = np.flatnonzero(central & (h > .28) & (h < .72)
                           & (abs(y - position) < .45 * region.spacing))
    if not len(trunk):
        return
    best, cost = None, np.inf
    for joints, parents, groups in local:
        if not all((pair, side) in groups for side in sides):
            continue
        limbs = [groups[pair, side] for side in sides]
        forks = joints[[parents[ids[0]] for ids in limbs]]
        distances = norm(asset.joints[trunk, None] - forks).max(axis=1)
        anchor = trunk[distances.argmin()]
        if distances.min() > .2 * region.height:
            continue
        error = distances.min()
        for ids, side in zip(limbs, sides):
            goal = [region.center + side * offset, position, region.floor + .06 * region.height]
            error += norm(joints[ids] - goal).min()
        if error < cost:
            best, cost = (anchor, joints, parents, limbs), error
    return best


def _overlaps_leg(region, asset, anchor, joints, parents, ids):
    """Check for a hip or descending stub even when it ends above the low sections."""
    tolerance = min(.035 * region.height, .3 * region.pairs[:, 0].min())
    children = asset.joints[asset.parents == anchor]
    if np.any(norm(children - joints[ids[0]]) < tolerance):
        return True

    # Compare the lower half of each descending bone to the donor path.
    # A shared shoulder or a crossing at a single point is insufficient.
    start, end = asset.joints[asset.parents[1:]], asset.joints[1:]
    descending = start[:, 2] - end[:, 2] > tolerance
    if not descending.any():
        return False
    mid = (start[descending] + end[descending]) / 2
    links = np.searchsorted(ids, parents[ids])
    links[0] = -1
    distances, _ = nearest_bones(np.vstack((mid, end[descending])), joints[ids], links)
    return np.any(distances.reshape(2, -1).max(axis=0) < tolerance)


def complete(region, asset, local):
    """Append missing branches, leaving every existing joint and parent intact."""
    matched = branches(region, asset.joints, asset.parents)
    coords, links = [], []
    for pair, (offset, position) in enumerate(region.pairs):
        sides = [s for s in (-1, 1) if (pair, s) not in matched]
        if not sides:
            continue
        # Do not superimpose a second chain on an ambiguous partial leg.
        x, y, z = asset.joints.T
        near = ((abs(y - position) < .35 * region.spacing)
                & (z < region.floor + .25 * region.height))
        sides = [side for side in sides
                 if not np.any(near & (side * (x - region.center) > .35 * offset))]
        if not sides:
            continue
        graft = _graft(region, asset, pair, sides, local)
        if graft is None:
            continue
        anchor, joints, parents, limbs = graft
        for ids in limbs:
            if _overlaps_leg(region, asset, anchor, joints, parents, ids):
                continue
            remap = {parents[ids[0]]: anchor}
            for i in ids:
                remap[i] = asset.J + len(coords)
                links.append(remap[parents[i]])
                coords.append(joints[i])
    if not coords:
        return asset
    proposal = replace(asset, skin=None, sampled_vertex_groups=None)
    _replace(proposal, np.zeros(asset.J, bool), coords, links, "regional_leg")
    validate(proposal.joints, proposal.parents, proposal.joint_names)
    return proposal


def prune_overlap(region, asset):
    """Two nearly coincident trailing chains can pull one tail in opposite directions."""
    j, p = asset.joints, asset.parents
    degree = np.bincount(p[1:], minlength=asset.J)
    behind = ((j[:, 1] > region.pairs[1, 1]) &
              (abs(j[:, 0] - region.center) < .02 * region.height))
    paths = []
    for tip in np.flatnonzero(behind & (degree == 0)):
        path = [tip]
        while p[path[-1]] > 0 and degree[p[path[-1]]] == 1:
            path.append(p[path[-1]])
        if len(path) >= 3 and behind[path].all() and np.ptp(j[path, 2]) > .2 * region.height:
            paths.append(path)
    if len(paths) != 2:
        return False
    # Compare even the midpoints of the shorter terminal chain. Neither
    # fork belongs to the paths, so no other attachments are ever removed.
    short, long = sorted(paths, key=lambda path: (len(path), -j[path[0], 2]))
    points = j[short]
    probes = np.vstack((points, (points[1:] + points[:-1]) / 2))
    distances, _ = nearest_bones(probes, j[long], np.arange(len(long)) - 1)
    if distances.max() > .045 * region.height:
        return False
    asset.delete_joints(list(map(int, short)))
    return True


def coverage(region, asset):
    """Count supported legs only on a full skeleton with two lateral limbs."""
    x = asset.joints[:, 0] - region.center
    if min(-x.min(), x.max()) < region.half_width:
        return 0
    return len(branches(region, asset.joints, asset.parents))
