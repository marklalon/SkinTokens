"""Find a seated rider and match the mount to its visible limb extremities."""
from dataclasses import dataclass

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.errors import GenerationError
from ..info.asset import Asset
from .completion import _groups
from .geometry import Surface, norm
from .repair import repair
from .scoring import rank


@dataclass(frozen=True)
class Mounted:
    rider: np.ndarray
    seat: np.ndarray
    height: float  # rider scale, independent of high crests and spread wings
    feet: np.ndarray
    tips: np.ndarray

    def views(self, mesh):
        for mask in (~self.rider, self.rider):
            vertices = mesh.vertices[mask]
            lower, upper = vertices.min(0), vertices.max(0)
            origin = (lower + upper) / 2
            scale = (upper - lower).max() / 2
            remap = np.cumsum(mask, dtype=np.int32) - 1
            faces = remap[mesh.faces[mask[mesh.faces[:, 0]]]]
            local = Asset.from_data(vertices=(vertices - origin) / scale, faces=faces,
                                    cls=mesh.cls, path=mesh.path)
            yield local, origin, scale


def _proposals(asset):
    """Seed with upright instances, including nearby clothing in the same view."""
    ends = asset.vertex_bias
    if (ends is None or len(ends) < 2 or ends[-1] != len(asset.vertices)
            or np.any(np.diff(ends, prepend=0) <= 0)):
        return
    starts = np.r_[0, ends[:-1]]
    lo = np.minimum.reduceat(asset.vertices, starts)
    hi = np.maximum.reduceat(asset.vertices, starts)
    size, mid = hi - lo, (hi + lo) / 2
    h = size[:, 2]
    upright = ((h > .35 * (hi[:, 2].max() - lo[:, 2].min()))
               & (size[:, :2].max(1) < h) & (size[:, 0] > .2 * h))
    # Limit surface queries even on uploads containing many overlapping layers.
    seeds = np.flatnonzero(upright)
    seen = set()
    for i in seeds[np.argsort(-h[seeds])[:4]]:
        extent = np.maximum(size[i] / 2, [.42 * h[i], .42 * h[i], .6 * h[i]])
        inside = (abs(mid - mid[i]) + size / 2 <= extent).all(1)
        key = inside.tobytes()
        if inside.all() or key in seen:
            continue
        seen.add(key)
        yield np.repeat(inside, ends - starts)


def _contact(vertices, faces, on_rider, center, middle, height):
    """Opposite vertical rays measure saddle contact, including on coarse meshes."""
    probes = np.tile(middle, (9, 1)).astype(np.float32)
    probes[:, 0] = center
    probes[:, 1] += np.linspace(-.2, .2, len(probes)) * height
    if not on_rider.any() or on_rider.all():
        return

    def trace(mask, *rays):
        scene = EmbreeScene()
        # Hold the geometry until Embree has finished tracing this view.
        _triangles = TriangleMesh(scene, np.asarray(vertices, np.float32),
                                  np.asarray(faces[mask], np.int32))
        for start, sign in rays:
            probes[:, 2] = start
            directions = np.zeros_like(probes)
            directions[:, 2] = sign
            hit = scene.run(probes, directions, output=1)
            z = probes[:, 2] + sign * hit["tfar"]
            z[hit["primID"] < 0] = np.nan
            yield z

    upward = (vertices[:, 2].min() - height, 1)
    downward = (vertices[:, 2].max() + height, -1)
    underside, = trace(on_rider, upward)
    back, belly = trace(~on_rider, downward, upward)
    # Require a band of contact between the legs, below the upper torso.
    close = ((abs(underside - back) < .12 * height)
             & (abs(back - (middle[2] - .13 * height)) < .18 * height))
    start, stop = np.flatnonzero(np.diff(np.r_[False, close, False])).reshape(-1, 2).T
    if len(start):
        i = (stop - start).argmax()
        band = slice(start[i], stop[i])
        if stop[i] - start[i] >= 2:
            seat = np.array([center, probes[band, 1].mean(), back[band].mean()])
            return seat, np.median(belly[band])


def _footprints(v, faces, floor, belly, center):
    """Find connected surfaces spanning the gap from the ground to the belly."""
    clearance = belly - floor
    if not np.isfinite(clearance) or clearance <= 0:
        return
    # Use the same local tolerance at both ends and for bilateral symmetry.
    # A flat torso must not join the legs due to roundoff in the ray hits.
    tolerance = .1 * clearance
    low = v[:, 2] < belly - tolerance
    # Bound the temporary weld and graph on large uploads.
    keep = low[faces].any(1)
    if not 0 < np.count_nonzero(keep) <= 500_000:
        return
    faces = faces[keep]
    below = low[faces]
    # Weld coincident UV seams only for this graph. Edges above the belly
    # must not connect different legs through the torso.
    xyz, ids = np.unique(v[faces[below]], axis=0, return_inverse=True)
    tri = np.full(faces.shape, -1, np.int32)
    tri[below] = ids.ravel()
    edges = np.column_stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()))
    edges = edges[(edges >= 0).all(1)]
    graph = csr_matrix((np.ones(len(edges), bool), edges.T), shape=(len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    crossing = tri[~below.all(1)]
    reaches = np.zeros(count, bool)
    reaches[labels[crossing[crossing >= 0]]] = True

    # Allow uneven soles. Multiple toes that join higher up share a label.
    ground = xyz[:, 2] <= floor + tolerance
    lo = np.full((count, 3), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, labels[ground], xyz[ground])
    np.maximum.at(hi, labels[ground], xyz[ground])
    valid = reaches & np.isfinite(lo[:, 2])
    left = valid & (hi[:, 0] < center)
    right = valid & (lo[:, 0] > center)
    # Keep the same upper bound on branch matching as the section detector.
    if not (1 <= left.sum() == right.sum() <= 5):
        return
    sides = []
    for mask in (left, right):
        points = (lo[mask] + hi[mask]) / 2
        points[:, 2] = lo[mask, 2]  # Sole height is independent of tessellation above it.
        points[:, 0] = abs(points[:, 0] - center)
        sides.append(points[np.argsort(points[:, 1])])
    if np.max(abs(sides[0] - sides[1])) <= tolerance:
        return np.mean(sides, axis=0)


def _landmarks(v, faces, points, seat, height, belly):
    """Collect symmetric foot and wing targets in the shared coordinate frame."""
    center, y, _ = seat
    floor = points[:, 2].min()
    pairs = _footprints(v, faces, floor, belly, center)
    feet, tips = [], []
    if pairs is not None:
        # Reject a lone pair far behind the rider (e.g. trailing feet in flight).
        margin = .35 * height if len(pairs) == 1 else 0
        if pairs[0, 1] - margin < y < pairs[-1, 1] + margin:
            feet = [[center + sign * x, pos, z] for x, pos, z in pairs for sign in (-1, 1)]
    # Spread wings can carry the entire pose without ground contact.
    span = np.ptp(points[:, 0]) / 2
    if span > .7 * height:
        tips = [points[sign * (points[:, 0] - center) > .95 * span].mean(0)
                for sign in (-1, 1)]
    return np.asarray(feet).reshape(-1, 3), np.asarray(tips).reshape(-1, 3)


def detect(asset):
    """Find a centered body with two hanging legs over a longer supporting body."""
    v, f = asset.vertices, asset.faces
    for rider in _proposals(asset):
        lower, upper = v[~rider], v[rider]
        lo, hi = lower.min(0), lower.max(0)
        center = (lo[0] + hi[0]) / 2
        bottom, top = upper.min(0), upper.max(0)
        middle = (bottom + top) / 2
        height = top[2] - bottom[2]
        if (abs(middle[0] - center) > .08 * height or hi[1] - lo[1] < height
                or min(middle[1] - lo[1], hi[1] - middle[1]) < .2 * height):
            continue
        on_rider = rider[f[:, 0]]
        contact = _contact(v, f, on_rider, center, middle, height)
        if contact is None:
            continue
        seat, belly = contact
        low = upper[(upper[:, 2] < seat[2] - .15 * height)
                    & (abs(upper[:, 1] - seat[1]) < .3 * height), 0] - center
        if any(np.sum(sign * low > .1 * height) < 3 for sign in (-1, 1)):
            continue
        feet, tips = _landmarks(v, f[~on_rider], lower, seat, height, belly)
        if len(feet) or len(tips):
            return Mounted(rider, seat, height, feet, tips)


@dataclass(frozen=True)
class Part:
    index: int
    asset: Asset
    surface: Surface
    scale: float
    joints: np.ndarray  # in the shared frame, asset stays in the local frame
    edits: list


def _spine(layout, mount):
    """Keep the central ancestors of independently matched limb branches."""
    joints, parents = mount.joints, mount.asset.parents
    x = joints[:, 0] - layout.seat[0]
    trunk = abs(x) < .05 * layout.height
    if not trunk[0]:
        return
    for i in range(1, len(parents)):
        trunk[i] &= trunk[parents[i]]

    targets = np.vstack((layout.feet, layout.tips))
    tolerance = np.r_[np.full(len(layout.feet), .17 * layout.height),
                      .35 * abs(layout.tips[:, 0] - layout.seat[0])]
    forks, costs = [], []
    for ids in _groups(parents, ~trunk):
        side = np.sign(x[ids[0]])
        if len(ids) < 2 or np.any(side * x[ids] < 0):
            continue
        distance = norm(joints[ids, None] - targets).min(0) / tolerance
        same_side = side * (targets[:, 0] - layout.seat[0]) > 0
        costs.append(np.where(same_side & (distance <= 1), distance, np.inf))
        forks.append(parents[ids[0]])
    if len(costs) < len(targets):
        return
    # Prefer the closest supported branch. A long branch cannot count twice.
    try:
        branches, _ = linear_sum_assignment(costs)
    except ValueError:  # no feasible one-to-one assignment
        return
    spine = np.zeros(len(parents), bool)
    spine[np.asarray(forks)[branches]] = True
    for i in range(len(parents) - 1, 0, -1):
        spine[parents[i]] |= spine[i]
    return joints[spine], np.flatnonzero(spine)


def _anchor(layout, spine, rider):
    """Attach the pelvis below the measured seat on the root-connected midline."""
    h, seat = layout.height, layout.seat
    root = rider.joints[0]
    if (norm(root - seat) > .2 * h or abs(root[0] - seat[0]) > .08 * h
            or rider.joints[:, 2].max() < root[2] + .25 * h):
        return
    feet = rider.joints[rider.joints[:, 2] < root[2] - .18 * h, 0] - seat[0]
    if any(not np.any(sign * feet > .08 * h) for sign in (-1, 1)):
        return
    j, ids = spine
    distance = np.where(j[:, 2] < root[2], norm(j - root), np.inf)
    if distance.min() <= .35 * h:
        return int(ids[distance.argmin()])


def _parts(view, rows, check):
    local, origin, scale = view
    try:
        surface, ranked, _ = rank(local, rows, check)
    except GenerationError:
        return
    for original in ranked:
        result, edits = repair(surface, original, ranked, check)
        joints = result.asset.joints * scale + origin
        yield Part(result.index, result.asset, surface, scale, joints, edits)


def assemble(layout, mesh, rows, check):
    """Row 0 is the full fallback, row 1 the mount, remaining rows the rider."""
    lower, upper = layout.views(mesh)
    mount = next(_parts(lower, [r for r in rows if r.index == 1], check), None)
    if mount is None:
        return
    spine = _spine(layout, mount)
    if spine is None:
        return
    for rider in _parts(upper, [r for r in rows if r.index >= 2], check):
        anchor = _anchor(layout, spine, rider)
        if anchor is None:
            continue
        parents = np.r_[mount.asset.parents, anchor, rider.asset.parents[1:] + mount.asset.J]
        names = [f"mount_{n}" for n in mount.asset.joint_names] + [
            f"rider_{n}" for n in rider.asset.joint_names]
        joints = np.vstack((mount.joints, rider.joints))
        yield rider.index, joints, parents, names, (mount, rider)
