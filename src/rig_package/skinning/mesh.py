"""Temporary diffusion topology in model space. Never edit the export mesh."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..skeleton.geometry import norm, unit
from ..utils import cpu_workers
from . import kernels


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    area: np.ndarray
    original_to_node: np.ndarray
    node_to_original: np.ndarray


class Components:
    """Classify the welded islands once for heat recovery and transfer."""

    def __init__(self, mesh, graph):
        count, self.labels = connected_components(graph, directed=False)
        self.parts = self.labels[mesh.faces[:, 0]]
        self.size = np.bincount(self.labels, minlength=count)
        self.area = np.bincount(self.parts, weights=mesh.area, minlength=count)
        faces = np.bincount(self.parts, minlength=count)
        # A closed triangulated shell has at least 2V - 4 faces.
        self.sheets = (self.size <= 48) & (faces > 0) & (faces < 2 * self.size - 4)
        self.sheets[self.area.argmax()] = False
        self.cards = self.sheets & (self.area < .03 * self.area.max())
        minimum = .05 * self.area.sum()
        if self.area[self.cards].sum() < minimum:
            self.cards[:] = False
        if self.area[self.sheets].sum() < minimum:
            self.sheets[:] = False
        self.independent = np.zeros(count, bool)
        self.attachment = np.zeros(len(self.labels), bool)
        self.body_layers = np.empty(0, np.int32)
        self.hollow = np.zeros(count, bool)

    def source_range(self, owners, active):
        """Compare min and max to distinguish empty, rigid and mixed components."""
        lower = np.full(len(self.size), owners.max() + 1, np.int32)
        upper = np.full(len(self.size), -1, np.int32)
        np.minimum.at(lower, self.labels[active], owners[active])
        np.maximum.at(upper, self.labels[active], owners[active])
        return lower, upper


def _oriented_keys(faces, n):
    """Cyclic rotations of a triangle agree, reversed winding does not.

    Indices are below *n*. Pack them into one integer when they fit, which
    compares much faster than raw bytes.
    """
    start = faces.argmin(1)
    order = (start[:, None] + np.arange(3)) % 3
    rotated = np.take_along_axis(faces, order, axis=1)
    if n ** 3 < 2 ** 63:
        rotated = rotated.astype(np.int64)
        return (rotated[:, 0] * n + rotated[:, 1]) * n + rotated[:, 2]
    return np.ascontiguousarray(rotated).view(f"V{3 * faces.itemsize}").ravel()


def match_layers(mesh, components, owners, heat, scale, check):
    """Find hidden vertices with a visible counterpart on a repeated surface."""
    labels, size = components.labels, components.size
    # Small sheets and mechanically attached parts have their own binding.
    eligible = (size > 48) & ~components.independent
    if eligible.sum() < 2:
        return
    visible = np.bincount(labels[heat > 0], minlength=len(size))
    lit = eligible & (visible >= .5 * size)
    hidden = eligible & ~lit
    if not hidden.any() or not lit.any():
        return

    check()
    donors = np.flatnonzero(lit[labels])
    # Most hidden vertices have no donor in range. A compact tree makes
    # those failed searches far more expensive.
    tree = cKDTree(mesh.vertices[donors], compact_nodes=False, balanced_tree=False)
    mapping = np.full(len(labels), -1, mesh.faces.dtype)
    rows = np.flatnonzero(hidden[labels])
    for start in range(0, len(rows), 65536):
        check()
        block = rows[start:start + 65536]
        gap, idx = tree.query(mesh.vertices[block], distance_upper_bound=.01 * scale,
                              workers=cpu_workers())
        near = np.isfinite(gap)
        mapping[block[near]] = donors[idx[near]]

    # Proximity alone could couple touching limbs. Require matching triangles
    # over most of the layer, all on a single other component.
    faces = np.flatnonzero(hidden[components.parts])
    faces = faces[(mapping[mesh.faces[faces]] >= 0).all(1)]
    if not len(faces):
        return
    check()
    n = len(mesh.vertices)
    keys = _oriented_keys(mesh.faces[lit[components.parts]], n)
    matched = np.isin(_oriented_keys(mapping[mesh.faces[faces]], n), keys)
    faces = faces[matched]
    if not len(faces):
        return
    check()
    src = components.parts[faces]
    dst = labels[mapping[mesh.faces[faces, 0]]]
    pair, inverse = np.unique(src.astype(np.int64) * len(size) + dst, return_inverse=True)
    area = np.bincount(inverse, weights=mesh.area[faces])
    layer, base = np.divmod(pair, len(size))
    # Require direct evidence for the same bone. A matching patch behind
    # another occluder or controlled by a different limb stays unheated.
    supported = (mapping >= 0) & (heat[mapping] > 0) & (owners == owners[mapping])
    fraction = supported[mesh.faces[faces]].mean(1)
    support = np.bincount(inverse, weights=mesh.area[faces] * fraction)
    accepted = (area >= .8 * components.area[layer]) & (support >= .5 * components.area[layer])
    if not accepted.any():
        return
    # Only the family containing the largest surface can establish body
    # symmetry. Use its well-lit reference, independent of component order.
    body = components.area.argmax()
    layer, base = layer[accepted], base[accepted]
    reference = base[layer == body]
    donor = reference[0] if len(reference) else body
    copies = layer[base == donor]
    if len(copies):
        components.body_layers = np.r_[donor, copies]
    rows = np.unique(mesh.faces[faces[accepted[inverse]]])
    return rows[supported[rows] & (heat[rows] == 0)]


def _group(keys):
    """Label equal rows of *keys* by their bytes. Only the partition matters:
    callers never depend on the order of the labels."""
    grouped = kernels.group_rows(keys)
    if grouped is not None:
        return grouped[0], grouped[1]
    keys = np.ascontiguousarray(keys)
    _, pos, counts = np.unique(keys.view(f"V{keys.itemsize * keys.shape[1]}").ravel(),
                               return_inverse=True, return_counts=True)
    return pos.ravel(), counts


def _pairs(edge):
    """The two occurrences, in index order, of each key used exactly twice."""
    grouped = kernels.group_rows(edge[:, None])
    if grouped is not None:
        _, counts, first, second = grouped
        return first[counts == 2], second[counts == 2]
    order = np.argsort(edge, kind="stable")
    boundary = np.flatnonzero(np.r_[True, np.diff(edge[order]) != 0, True])
    start = boundary[:-1][np.diff(boundary) == 2]
    return order[start], order[start + 1]


def _seams(vertices, faces, normals, ends):
    """Pair only unambiguous, oppositely oriented split edges in one instance."""
    n = len(vertices)
    identity = np.arange(n, dtype=np.int32)
    keys = np.empty((n, 4), np.float32)
    keys[:, :3] = vertices + 0.0  # canonicalize negative zero
    keys[:, 3] = np.searchsorted(ends, identity, side="right") if ends is not None else 0
    pos, counts = _group(keys)
    duplicate = counts[pos] > 1
    if not duplicate.any():
        return identity

    # Count all occurrences, including interior edges. A contact at a point,
    # two closed shells touching, or a non-manifold edge is not a UV seam.
    face, corner = np.nonzero(duplicate[faces] | duplicate[faces[:, [1, 2, 0]]])
    if not len(face):
        return identity
    a, b = faces[face, corner], faces[face, (corner + 1) % 3]
    x, y = pos[a], pos[b]
    edge = np.minimum(x, y) * np.int64(n) + np.maximum(x, y)
    i, j = _pairs(edge)
    pair = ((x[i] == y[j]) & ((normals[face[i]] * normals[face[j]]).sum(1) > -.5))
    i, j = i[pair], j[pair]
    u, v = np.r_[a[i], b[i]], np.r_[b[j], a[j]]
    split = u != v
    if not split.any():
        return identity
    graph = csr_matrix((np.ones(split.sum(), bool), (u[split], v[split])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _junctions(edge, uses, paired, face, normals, winding):
    """Classify junctions by all incident faces, independent of material grouping."""
    exposed = np.zeros(len(uses), bool)
    rows = np.flatnonzero((uses[edge] > 2) & paired[edge])
    if not len(rows):
        return exposed
    rows = rows[np.argsort(edge[rows], kind="stable")]
    starts = np.flatnonzero(np.r_[True, np.diff(edge[rows]) != 0])
    for size in (3, 4):
        start = starts[uses[edge[rows[starts]]] == size]
        if not len(start):
            continue
        copies = rows[start[:, None] + np.arange(size)]
        ids = edge[rows[start]]
        direction = winding[copies]
        d = normals[face[copies]]
        if size == 3:
            # A sheet ends on an otherwise smooth surface.
            for i, j in ((0, 1), (0, 2), (1, 2)):
                exposed[ids] |= ((direction[:, i] != direction[:, j])
                                 & ((d[:, i] * d[:, j]).sum(1) > .9))
            continue
        # Try all three pairings. A folded sheet on a smooth surface has
        # one aligned pair and one opposed pair, both counter-wound.
        for i, j, k in ((1, 2, 3), (2, 1, 3), (3, 1, 2)):
            first = (d[:, 0] * d[:, i]).sum(1)
            other = (d[:, j] * d[:, k]).sum(1)
            folded = ((first > .9) & (other < -.9)) | ((first < -.9) & (other > .9))
            exposed[ids] |= (folded & (direction[:, 0] != direction[:, i])
                             & (direction[:, j] != direction[:, k]))
            # Four sheets can also terminate in a transverse cross with
            # alternating winding. Exclude two independently smooth pairs.
            axes = ((d[:, 0] - d[:, i]) * (d[:, j] - d[:, k])).sum(1)
            exposed[ids] |= ((first < -.9) & (other < -.9) & (abs(axes) < 2)
                             & (direction[:, 0] == direction[:, i])
                             & (direction[:, j] == direction[:, k]))
    return exposed


def _cut_links(a, b, face, normals, pos):
    """Pair open boundary edges along a continuous run of identical positions."""
    n = len(pos)
    x, y = pos[a], pos[b]
    key = np.minimum(x, y) * np.int64(n) + np.maximum(x, y)
    _, first, edge, uses = np.unique(key, return_index=True, return_inverse=True,
                                     return_counts=True)
    forward = np.bincount(edge, weights=x < y)
    paired = (forward > 0) & (forward < uses) & (uses <= 4)
    last = first.copy()
    np.maximum.at(last, edge, np.arange(len(edge)))
    left, right = face[first[uses == 2]], face[last[uses == 2]]
    # A continuous cut can follow a sharper crease than a lone UV edge.
    # Still exclude coincident front and back faces.
    alignment = (normals[left] * normals[right]).sum(1)
    paired[uses == 2] &= alignment > -.9
    exposed = _junctions(edge, uses, paired, face, normals, x < y)
    exposed[uses == 2] = alignment > -.5

    # Require a run of matching edges. A single aligned edge or a point
    # contact between independent pieces must retain separate weights.
    i, j = x[first], y[first]
    graph = csr_matrix((np.ones(paired.sum(), bool), (i[paired], j[paired])), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    cuts = np.bincount(labels[i[paired & exposed]], minlength=count) >= 2
    # A closed rim can be sharp along its entire length (e.g. an eye
    # inset). A pair of folded sheets sharing an open line cannot.
    simple = paired & (uses == 2)
    degree = np.bincount(np.r_[i[simple], j[simple]], minlength=n)
    rims = np.bincount(labels[i[simple]], minlength=count) >= 3
    rims[labels[degree != 2]] = False
    cuts |= rims
    take = (paired & cuts[labels[i]])[edge]
    if not take.any():
        return None
    # Link only copies of the same edge, never all vertices at a position.
    low, high = np.where(x < y, a, b), np.where(x < y, b, a)
    ref = first[edge[take]]
    nodes = np.r_[low[take], high[take]]
    targets = np.r_[low[ref], high[ref]]
    return nodes, targets


def _stitch_cuts(vertices, faces, normals, original_faces, check):
    """Recover continuous cuts left by material and index-buffer splits."""
    n = len(vertices)
    pos, counts = _group(vertices + 0.)
    duplicate = counts[pos] > 1
    if not duplicate.any():
        return None

    # After welding UV splits, only open edges can be part of a cut.
    # Two intact shells sharing an edge have no open copies of it.
    face, corner = np.nonzero(duplicate[faces] | duplicate[faces[:, [1, 2, 0]]])
    if not len(face):
        return None
    a, b = faces[face, corner], faces[face, (corner + 1) % 3]
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0, True])
    first, uses = order[start[:-1]], np.diff(start)
    rows = first[uses == 1]
    # Two of the four copies may already be paired by the per-instance
    # UV pass. Recover their original winding for junction classification,
    # while keeping genuinely interior edges of closed shells excluded.
    possible = (uses == 2) & duplicate[a[first]] & duplicate[b[first]]
    if possible.any():
        pairs = order[start[:-1][possible, None] + [0, 1]]
        u = original_faces[face[pairs], corner[pairs]]
        v = original_faces[face[pairs], (corner[pairs] + 1) % 3]
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        split = (lo[:, 0] != lo[:, 1]) | (hi[:, 0] != hi[:, 1])
        rows = np.r_[rows, pairs[split].ravel()]
    if not len(rows):
        return None
    check()
    links = _cut_links(a[rows], b[rows], face[rows], normals, pos)
    if links is None:
        return None
    nodes, targets = links
    graph = csr_matrix((np.ones(len(nodes), bool), (nodes, targets)), shape=(n, n))
    count, welded = connected_components(graph, directed=False)

    # A badly wound sliver at the end of a cut may still split a vertex.
    # Close it only when the copies already share a topological neighbor.
    check()
    locations = np.empty(count, pos.dtype)
    locations[welded] = pos
    remaining = np.bincount(locations)[pos] > 1
    if not remaining.any():
        return welded
    left, right = first[remaining[a[first]]], first[remaining[b[first]]]
    neighbors = np.r_[b[left], a[right]]
    opposite = np.r_[a[left], b[right]]
    key = welded[neighbors].astype(np.int64) * n + pos[opposite]
    _, first, group = np.unique(key, return_index=True, return_inverse=True)
    u, v = welded[opposite], welded[opposite[first[group]]]
    split = u != v
    if split.any():
        graph = csr_matrix((np.ones(split.sum(), bool), (u[split], v[split])), shape=(count, count))
        welded = connected_components(graph, directed=False)[1][welded]
    return welded


def _close_split_vertices(points, faces, check):
    """Pin coincident corners only if a surface path already joins them."""
    pos, counts = _group(points + 0.)
    if len(counts) == len(points):
        return
    check()
    # At a pinched fold two fans can meet without sharing even one edge.
    # Independent layers and separate pieces touching at a point stay apart.
    n = len(points)
    graph = csr_matrix((np.ones(faces.size, bool), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
                       shape=(n, n))
    labels = connected_components(graph, directed=False)[1]
    group, sizes = _group(np.column_stack((pos, labels)))
    if len(sizes) < n:
        return group


def build_mesh(asset, ends, check):
    vertices = np.asarray(asset.vertices, np.float32)
    faces = np.asarray(asset.faces, np.int32)
    normals = np.empty((len(faces), 3), np.float32)
    for start in range(0, len(faces), 65536):
        check()
        a, b, c = vertices[faces[start:start + 65536]].transpose(1, 0, 2)
        normals[start:start + len(a)] = np.cross(b - a, c - a)
    twice_area = norm(normals)
    valid = twice_area > 0
    faces, twice_area = faces[valid], twice_area[valid]
    normals = normals[valid] / twice_area[:, None]
    check()
    nodes = _seams(vertices, faces, normals, ends)
    check()
    representatives = np.empty(nodes.max() + 1, np.int32)
    representatives[nodes] = np.arange(len(vertices))
    stitched = _stitch_cuts(vertices[representatives], nodes[faces], normals, faces, check)
    check()
    if stitched is not None:
        nodes = stitched[nodes]
        representatives = np.empty(stitched.max() + 1, np.int32)
        representatives[nodes] = np.arange(len(vertices))
    merged = _close_split_vertices(vertices[representatives], nodes[faces], check)
    if merged is not None:
        nodes = merged[nodes]
        representatives = np.empty(merged.max() + 1, np.int32)
        representatives[nodes] = np.arange(len(vertices))
    return Mesh(vertices[representatives], nodes[faces], twice_area * .5, nodes, representatives)


def adjacency(mesh, check):
    """Positive cotangent conductances keep obtuse and skinny faces connected."""
    vertices, faces = mesh.vertices, mesh.faces
    values = kernels.cotangents(vertices, faces, mesh.area)
    if values is None:
        values = _cotangents(vertices, faces, mesh.area, check)
    n = len(vertices)
    edges = csr_matrix((values.ravel(), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
                       shape=(n, n))
    return edges + edges.T


def _cotangents(vertices, faces, area, check):
    values = np.empty((len(faces), 3), np.float32)
    for start in range(0, len(faces), 65536):
        check()
        block = slice(start, start + 65536)
        p = vertices[faces[block]]
        for i in range(3):
            a, b, c = p[:, i], p[:, (i + 1) % 3], p[:, (i + 2) % 3]
            dot = np.einsum("ij,ij->i", a - c, b - c)
            values[block, i] = np.clip(dot / (4 * area[block]), .025, 5.)
    return values


def couple_walls(mesh, graph, labels, surface, check, *, components=None, heat=None):
    """Add local diffusion edges through a thin wall, never across parts."""
    points = mesh.vertices
    # A reconstruction can be one continuous, perforated skin with a
    # variable wall thickness. Require widespread occlusion on that part
    # before considering a wider search than the global thin-shell test.
    adaptive = components is not None
    if adaptive:
        if surface.scene is None:
            return graph
        blocked = np.bincount(labels[heat == 0], minlength=len(components.size))
        candidates = ((components.size >= 128) & ~components.independent
                      & (blocked > .35 * components.size) & (blocked < components.size))
        if not candidates.any():
            return graph
    normals = np.zeros_like(points)
    incident = points.copy() if adaptive else None
    for start in range(0, len(mesh.faces), 65536):
        check()
        faces = mesh.faces[start:start + 65536]
        a, b, c = points[faces].transpose(1, 0, 2)
        area_normal = np.cross(b - a, c - a)
        if adaptive:
            centers = (a + b + c) / 3
            for corner in range(3):
                incident[faces[:, corner]] = centers
        for corner in range(3):
            if not kernels.scatter_add(normals, faces[:, corner], area_normal):
                np.add.at(normals, faces[:, corner], area_normal)

    # An inward ray crosses the material, whereas an outward ray could
    # bridge the air gap between touching limbs. Retain the original BVH
    # face indices even when build_mesh discarded degenerate faces.
    eps = surface.scale * 1e-5
    limit = .035 * surface.scale if adaptive else surface.wall_limit
    target = np.full(len(points), -1, np.int32)
    for start in range(0, len(points), 32768):
        check()
        block = slice(start, start + 32768)
        direction = -unit(normals[block])
        origin = points[block] + eps * direction
        if adaptive:
            # Rays starting exactly on a rim can miss the corresponding
            # edge due to rounding. Bias toward an incident face.
            origin += eps * unit(incident[block] - points[block])
        dist, facing, hit = surface.cast_faces(origin, direction)
        if adaptive:
            paired = candidates[labels[block]] & (dist < limit) & (facing > .5)
        else:
            paired = surface.wall_hits(dist, facing)
        rows = np.flatnonzero((hit >= 0) & paired)
        source = start + rows
        tri = mesh.original_to_node[surface.faces[hit[rows]]]
        gap = norm(points[tri] - points[source, None])
        nearest = tri[np.arange(len(rows)), gap.argmin(1)]
        local = ((labels[source] == labels[nearest]) & (source != nearest)
                 & (gap.min(1) < 2 * limit))
        target[source[local]] = nearest[local]

    rows = np.flatnonzero(target >= 0)
    if adaptive:
        # Isolated folds, limb contacts and a handful of densely tessellated
        # creases cannot establish a hollow body. Vote by surface area.
        area = np.bincount(mesh.faces.ravel(), weights=mesh.area.repeat(3) / 3,
                           minlength=len(points))
        hidden = rows[heat[rows] == 0]
        support = np.bincount(labels[hidden], weights=area[hidden], minlength=len(candidates))
        components.hollow = candidates & (support > .25 * components.area)
        rows = rows[components.hollow[labels[rows]]]
        if not len(rows):
            return graph
    links = csr_matrix((np.ones(len(rows), np.float32), (rows, target[rows])), shape=graph.shape)
    return graph + links + links.T
