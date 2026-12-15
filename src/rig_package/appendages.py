"""Geometry shared by inference sampling and skeleton selection (Z up, X lateral)."""
from dataclasses import dataclass

import numpy as np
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


def _thin_legs(vertices, faces, area, center, scale):
    """Find groups of long, low-area components extending down on both sides."""
    # Bound the extra weld and connectivity buffers on large uploads.
    if len(vertices) > 250_000 or len(faces) > 500_000:
        return None, None
    # Weld UV seams only for connectivity. Keep original triangle IDs and normals.
    xyz, index = np.unique(vertices, axis=0, return_inverse=True)
    indices = index.ravel()[faces]
    graph = coo_matrix((np.ones(len(faces) * 2, bool),
                        (indices[:, :2].ravel(), indices[:, 1:].ravel())),
                       shape=(len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    if count < 4:
        return None, None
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
        return None, None
    tips = []
    for i in np.flatnonzero(use):
        end = xyz[(labels == i) & (xyz[:, 2] < lo[i, 2] + .06 * lengths[i])]
        tips.append(end.mean(0))
    tips = np.array(tips)
    if min(np.sum(tips[:, 0] < center[0]), np.sum(tips[:, 0] > center[0])) < 2:
        return None, None
    return use[parts], tips


@dataclass(frozen=True)
class Appendages:
    wing_fraction: float = 0.
    tips: np.ndarray | None = None


def detect(vertices, faces, probes):
    """Return compact scoring evidence and a temporary sampling mask."""
    if probes is None:
        return Appendages(), None
    center = (vertices.max(0) + vertices.min(0)) / 2
    scale = float(np.ptp(vertices, axis=0).max())
    points, _, area = probes
    wings = _wing_fraction((points - center) / scale)
    legs, tips = _thin_legs(vertices, faces, area, center, scale)
    return Appendages(wings, tips), legs


def sampling_regions(vertices, faces):
    """Allocate at most a third of the existing point budget to local detail."""
    probes = area_probes(vertices, faces)
    features, legs = detect(vertices, faces, probes)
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
