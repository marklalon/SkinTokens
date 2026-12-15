"""Temporary diffusion topology in model space. Never edit the export mesh."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..skeleton.geometry import norm, unit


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


def _seams(vertices, faces, normals, ends):
    """Pair only unambiguous, oppositely oriented split edges in one instance."""
    n = len(vertices)
    identity = np.arange(n, dtype=np.int32)
    keys = np.empty((n, 4), np.float32)
    keys[:, :3] = vertices + 0.0  # canonicalize negative zero
    keys[:, 3] = np.searchsorted(ends, identity, side="right") if ends is not None else 0
    _, pos, counts = np.unique(keys.view("V16").ravel(), return_inverse=True, return_counts=True)
    duplicate = counts[pos] > 1
    if not duplicate.any():
        return identity

    # Count all occurrences, including interior edges. A contact at a point,
    # two closed shells touching, or a non-manifold edge is not a UV seam.
    face, corner = np.nonzero(duplicate[faces] | duplicate[faces[:, [1, 2, 0]]])
    a, b = faces[face, corner], faces[face, (corner + 1) % 3]
    x, y = pos[a], pos[b]
    edge = np.minimum(x, y) * np.int64(n) + np.maximum(x, y)
    order = np.argsort(edge, kind="stable")
    boundary = np.flatnonzero(np.r_[True, np.diff(edge[order]) != 0, True])
    start = boundary[:-1][np.diff(boundary) == 2]
    i, j = order[start], order[start + 1]
    pair = ((x[i] == y[j]) & ((normals[face[i]] * normals[face[j]]).sum(1) > -.5))
    i, j = i[pair], j[pair]
    u, v = np.r_[a[i], b[i]], np.r_[b[j], a[j]]
    split = u != v
    if not split.any():
        return identity
    graph = csr_matrix((np.ones(split.sum(), bool), (u[split], v[split])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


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
    return Mesh(vertices[representatives], nodes[faces], twice_area * .5, nodes, representatives)


def adjacency(mesh, check):
    """Positive cotangent conductances keep obtuse and skinny faces connected."""
    vertices, faces = mesh.vertices, mesh.faces
    values = np.empty((len(faces), 3), np.float32)
    for start in range(0, len(faces), 65536):
        check()
        block = slice(start, start + 65536)
        p = vertices[faces[block]]
        for i in range(3):
            a, b, c = p[:, i], p[:, (i + 1) % 3], p[:, (i + 2) % 3]
            dot = np.einsum("ij,ij->i", a - c, b - c)
            values[block, i] = np.clip(dot / (4 * mesh.area[block]), .025, 5.)
    n = len(vertices)
    edges = csr_matrix((values.ravel(), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
                       shape=(n, n))
    return edges + edges.T


def couple_walls(mesh, graph, labels, surface, check):
    """Add local diffusion edges through a thin wall, never across parts."""
    points = mesh.vertices
    normals = np.zeros_like(points)
    for start in range(0, len(mesh.faces), 65536):
        check()
        faces = mesh.faces[start:start + 65536]
        a, b, c = points[faces].transpose(1, 0, 2)
        area_normal = np.cross(b - a, c - a)
        for corner in range(3):
            np.add.at(normals, faces[:, corner], area_normal)

    # An inward ray crosses the material, whereas an outward ray could
    # bridge the air gap between touching limbs. Retain the original BVH
    # face indices even when build_mesh discarded degenerate faces.
    eps = surface.scale * 1e-5
    target = np.full(len(points), -1, np.int32)
    for start in range(0, len(points), 32768):
        check()
        block = slice(start, start + 32768)
        direction = -unit(normals[block])
        dist, facing, hit = surface.cast_faces(points[block] + eps * direction, direction)
        rows = np.flatnonzero((hit >= 0) & surface.wall_hits(dist, facing))
        source = start + rows
        tri = mesh.original_to_node[surface.faces[hit[rows]]]
        gap = norm(points[tri] - points[source, None])
        nearest = tri[np.arange(len(rows)), gap.argmin(1)]
        local = ((labels[source] == labels[nearest]) & (source != nearest)
                 & (gap.min(1) < 2 * surface.wall_limit))
        target[source[local]] = nearest[local]

    rows = np.flatnonzero(target >= 0)
    links = csr_matrix((np.ones(len(rows), np.float32), (rows, target[rows])), shape=graph.shape)
    return graph + links + links.T
