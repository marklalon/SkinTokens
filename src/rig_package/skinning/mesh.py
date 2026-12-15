"""Temporary diffusion topology in model space. Never edit the export mesh."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..skeleton.geometry import norm


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    area: np.ndarray
    original_to_node: np.ndarray
    node_to_original: np.ndarray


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
