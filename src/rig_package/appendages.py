"""Geometry shared by inference sampling and skeleton selection (Z up, X lateral)."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def area_probes(vertices, faces, count=4096):
    """Deterministic area probes, independent of the request RNG."""
    area = np.empty(len(faces))
    for i in range(0, len(faces), 65536):
        a, b, c = vertices[faces[i:i + 65536]].transpose(1, 0, 2)
        area[i:i + len(a)] = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cdf = area.cumsum()
    if not len(cdf) or cdf[-1] <= 0:
        return None
    ids = cdf.searchsorted((np.arange(count) + 0.5) * cdf[-1] / count)
    a, b, c = vertices[faces[ids]].transpose(1, 0, 2)
    u, v = np.random.default_rng(0).random((2, count, 1))
    points = a + np.sqrt(u) * ((1 - v) * (b - a) + v * (c - a))
    return points, ids, area


def _wing_fraction(points):
    """Require two broad, thin, approximately mirrored outer surfaces."""
    sides = [points[points[:, 0] * sign > .125] for sign in (-1, 1)]
    for side in sides:
        if len(side) < .06 * len(points) or np.max(abs(side[:, 0])) < .28:
            return 0.
        thickness, width, _ = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(side.T)), 0))
        if width < .04 or thickness > .25 * width:
            return 0.
    left, right = sides
    distances = cKDTree(left).query(right * [-1, 1, 1])[0]
    if min(map(len, sides)) < .7 * max(map(len, sides)) or np.mean(distances < .035) < .85:
        return 0.
    return (len(left) + len(right)) / len(points)


def _sections(triangles, root, tip, wing):
    """Trace section midpoints without assuming evenly tessellated limbs."""
    axis = tip - root
    length = np.linalg.norm(axis)
    if length <= 0 or len(triangles) > 25_000:
        return None
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2, 3)
    heights = (edges - root) @ (axis / length)
    points = []
    for h in np.linspace(.025, .94 if wing else .98, 17) * length:
        mask = (heights[:, 0] < h) != (heights[:, 1] < h)
        if mask.sum() < 2:
            return None
        a, b = edges[mask].transpose(1, 0, 2)
        u, v = heights[mask].T
        section = a + ((h - u) / (v - u))[:, None] * (b - a)
        span = np.ptp(section, axis=0)
        if np.linalg.norm(span) > (.85 if wing else .22) * length:
            return None
        points.append(section.min(0) + .5 * span)
    points = np.asarray(points)
    if np.linalg.norm(np.diff(points, axis=0), axis=1).max() > .2 * length:
        return None
    return points


def _paired(paths, center, scale):
    """Require distinct tips and corresponding paths on opposite sides."""
    if len(paths) < 4 or len(paths) % 2:
        return False
    paths = (np.stack(paths) - center) / scale
    left = paths[paths[:, -1, 0] < 0]
    right = paths[paths[:, -1, 0] > 0]
    if len(left) != len(right) or len(left) * 2 != len(paths):
        return False
    if cKDTree(paths[:, -1]).query_pairs(.025):
        return False
    diff = left[:, None] * [-1, 1, 1] - right
    cost = np.linalg.norm(diff, axis=-1).max(axis=-1)
    return cost[linear_sum_assignment(cost)].max() < .025


def _panel_paths(xyz, labels, indices, parts, areas, center, scale):
    """Separate broad wing panels, coalescing double-sided copies."""
    candidates = np.flatnonzero(areas > .035 * areas.sum())
    if not 4 <= len(candidates) <= 16:
        return (), None
    paths = []
    panel = np.full(len(areas), -1, np.int8)
    for i in candidates:
        points = xyz[labels == i]
        x = points[:, 0] - center[0]
        if x.min() * x.max() < 0 or abs(x).max() < .2 * scale or abs(x).min() > .05 * scale:
            continue
        root = points[abs(x) <= abs(x).min() + .01 * scale].mean(0)
        radius = np.linalg.norm(points - root, axis=1)
        tip = points[radius > .97 * radius.max()].mean(0)
        path = _sections(xyz[indices[parts == i]], root, tip, wing=True)
        if path is None:
            return (), None
        # Keep both sides of a membrane together, including every UV copy.
        for k, other in enumerate(paths):
            if np.linalg.norm(path - other, axis=1).max() < .01 * scale:
                panel[i] = k
                break
        else:
            panel[i] = len(paths)
            paths.append(path)
    return (tuple(paths), panel) if _paired(paths, center, scale) else ((), None)


@dataclass(frozen=True)
class Appendages:
    wing_fraction: float = 0.
    tips: np.ndarray | None = None
    legs: tuple = ()
    panels: tuple = ()
    leg_probes: np.ndarray | None = None
    panel_probes: np.ndarray | None = None
    vertex_panel: np.ndarray | None = None


def _thin_legs(vertices, faces, area, center, scale, wings, probe_ids):
    """Find groups of long, low-area components extending down on both sides."""
    # Bound the extra weld and connectivity buffers on large uploads.
    if len(vertices) > 250_000 or len(faces) > 500_000:
        return Appendages(wings), None
    # Weld UV seams only for connectivity. Keep original triangle IDs and normals.
    xyz, index = np.unique(vertices, axis=0, return_inverse=True)
    indices = index.ravel()[faces]
    graph = coo_matrix((np.ones(len(faces) * 2, bool),
                        (indices[:, :2].ravel(), indices[:, 1:].ravel())),
                       shape=(len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    if count < 4:
        return Appendages(wings), None
    parts = labels[indices[:, 0]]
    areas = np.bincount(parts, weights=area, minlength=count) * .5
    lo = np.full((count, 3), np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, labels, xyz)
    np.maximum.at(hi, labels, xyz)
    lengths = np.linalg.norm(hi - lo, axis=1)
    use = ((areas > 0) & (areas < .012 * areas.sum()) & (areas < .2 * lengths**2)
           & (lengths > .08 * scale) & (hi[:, 2] - lo[:, 2] > .55 * lengths)
           & (lo[:, 2] < center[2] - .1 * scale))
    if not 4 <= use.sum() <= 16 or areas[use].sum() > .08 * areas.sum():
        return Appendages(wings), None
    tips, paths = [], []
    for i in np.flatnonzero(use):
        points = xyz[labels == i]
        end = points[points[:, 2] < lo[i, 2] + .06 * lengths[i]]
        tips.append(end.mean(0))
        if probe_ids is not None:
            root = points[points[:, 2] > hi[i, 2] - .04 * lengths[i]].mean(0)
            path = _sections(xyz[indices[parts == i]], root, tips[-1], wing=False)
            if path is not None:
                paths.append(path)
    tips = np.array(tips)
    if min(np.sum(tips[:, 0] < center[0]), np.sum(tips[:, 0] > center[0])) < 2:
        return Appendages(wings), None
    if len(paths) != len(tips) or not _paired(paths, center, scale):
        return Appendages(wings, tips), use[parts]
    panels, panel = (), None
    if wings:
        panels, panel = _panel_paths(xyz, labels, indices, parts, areas, center, scale)
    owners = parts[probe_ids]
    vertex_panel = panel[labels[index.ravel()]] if panel is not None else None
    panel_probes = panel[owners] >= 0 if panel is not None else None
    return Appendages(wings, tips, tuple(paths), panels, use[owners],
                      panel_probes, vertex_panel), use[parts]


def detect(vertices, faces, probes, *, trace=False):
    """Return compact scoring evidence and a temporary sampling mask."""
    if probes is None:
        return Appendages(), None
    center = (vertices.max(0) + vertices.min(0)) / 2
    scale = float(np.ptp(vertices, axis=0).max())
    points, ids, area = probes
    wings = _wing_fraction((points - center) / scale)
    return _thin_legs(vertices, faces, area, center, scale, wings, ids if trace else None)


def sampling_regions(vertices, faces, *, export_meta=None):
    """Allocate at most a third of the point budget to local detail.

    Only the full, normalized mesh passes its export metadata here. Keep
    probe positions and triangle IDs, dropping per-face areas and masks.
    """
    probes = area_probes(vertices, faces)
    trace = export_meta is not None and vertices.dtype == np.float32
    features, legs = detect(vertices, faces, probes, trace=trace)
    if trace and probes is not None:
        export_meta["surface_samples"] = (probes[0], probes[1], features)
    regions = []
    if legs is not None:
        regions.append((legs, 1 / 6))
    fraction = features.wing_fraction
    if 0 < fraction < .5:
        # Bring sparse lateral sheets toward half the input, retaining body detail.
        share = min(.30, (.5 - fraction) / (1 - fraction), 1 / 3 - sum(s for _, s in regions))
        x = vertices[:, 0]
        lateral = np.abs(x[faces].mean(1) - (x.min() + x.max()) * .5)
        mask = (lateral > .125 * np.ptp(vertices, axis=0).max()) & (probes[2] > 0)
        if mask.any():
            regions.append((mask, share))
    return regions
