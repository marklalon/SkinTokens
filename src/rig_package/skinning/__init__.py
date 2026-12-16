"""CPU bone heat skinning for one selected, repaired skeleton."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from src.errors import GenerationError
from ..glb_io import SparseSkin
from . import quality
from .binding import (isolate_supports, isolate_wings, limit_wall_spill,
                      panel_sources, prune, share_overlapping_tips, sources, transfer)
from .diffusion import diffuse
from .mesh import Mesh, build_mesh


@dataclass
class _Solution:
    mesh: Mesh
    skin: SparseSkin
    labels: np.ndarray
    heat: np.ndarray
    owners: np.ndarray
    missing: np.ndarray
    proxies: int
    failed: int

    def finish(self, asset, check):
        rows = self.mesh.original_to_node
        result = self.skin.take(rows)
        quality.validate(result, self.mesh, asset.J)
        stats = quality.measure(self.mesh, self.skin, asset, self.labels, self.heat, self.owners, check)
        stats.update(fallback_ratio=float(self.missing[rows].mean()),
                     proxy_components=self.proxies, failed_blocks=self.failed)
        return result, stats


_shared = None


@contextmanager
def shared_topology():
    """Within one request, bind every candidate on the same welded mesh.

    Candidates share the input arrays. The welded mesh, and the diffusion
    graph cached on it, depend only on those arrays and instance ends.
    """
    global _shared
    previous, _shared = _shared, {}
    try:
        yield
    finally:
        _shared = previous


def _mesh(asset, ends, check):
    if _shared is None:
        return build_mesh(asset, ends, check)
    key = (id(asset.vertices), id(asset.faces), np.asarray(ends).tobytes())
    hit = _shared.get(key)
    if hit is not None and hit[0] is asset.vertices and hit[1] is asset.faces:
        return hit[2]
    mesh = build_mesh(asset, ends, check)
    _shared[key] = (asset.vertices, asset.faces, mesh)
    return mesh


def _solve(asset, surface, ends, check):
    mesh = _mesh(asset, ends, check)
    if not len(mesh.faces):
        raise GenerationError("no non-degenerate triangles for skinning")
    owners, distance, heat, reach = sources(asset, mesh, surface, check)
    panels = panel_sources(asset, mesh, surface, owners, distance, heat, reach, check)
    check()
    skin, components, proxies, failed = diffuse(mesh, owners, heat, check, surface, asset.parents,
                                                distance, asset.joints)
    check()
    missing = prune(skin, mesh.vertices, asset.joints, distance, reach, surface.scale)
    if transfer(mesh, skin, missing, components, owners, distance, surface.scale, check, asset, heat):
        empty = prune(skin, mesh.vertices, asset.joints, distance, reach, surface.scale)
        skin.ids[empty, 0] = owners[empty]
        skin.weights[empty] = (1, 0, 0, 0)
    share_overlapping_tips(skin, mesh.vertices, asset.joints, asset.parents, check)
    limit_wall_spill(skin, mesh.vertices, asset.joints, asset.parents, surface, check)
    isolate_wings(skin, panels, owners, asset, surface)
    if surface.region is not None:
        isolate_supports(skin, mesh, components, asset, surface.region, check)
    order = np.argsort(-skin.weights, axis=1, kind="stable")
    skin.ids = np.take_along_axis(skin.ids, order, axis=1)
    skin.weights = np.take_along_axis(skin.weights, order, axis=1)
    skin.ids[skin.weights == 0] = 0
    check()
    return _Solution(mesh, skin, components.labels, heat, owners, missing, proxies, failed)


def bind(asset, surface, ends, check):
    """Return a SparseSkin in upload order and JSON-safe diagnostics."""
    return _solve(asset, surface, ends, check).finish(asset, check)


def bind_mounted(asset, rider, parts, ends, check):
    """Solve in isolation, then measure the assembled rig in the shared frame."""
    nodes = np.empty(asset.N, np.int32)
    sizes = np.diff(np.r_[0, ends])
    results = []
    offset = 0
    for mask, part in zip((~rider, rider), parts):
        local_ends = np.cumsum(sizes[mask[ends - 1]])
        result = _solve(part.asset, part.surface, local_ends, check)
        nodes[mask] = result.mesh.original_to_node + offset
        offset += len(result.mesh.vertices)
        results.append(result)

    # The connecting edge only transmits motion through the hierarchy.
    # It must never compete for heat on either surface.
    a, b = results
    split = parts[0].asset.J
    ids = np.vstack((a.skin.ids, b.skin.ids + split))
    weights = np.vstack((a.skin.weights, b.skin.weights))
    ids[weights == 0] = 0
    original = np.empty(offset, np.int32)
    original[nodes] = np.arange(asset.N)
    vertices = asset.vertices[original]
    faces = np.vstack((a.mesh.faces, b.mesh.faces + len(a.mesh.vertices)))
    area = np.r_[a.mesh.area * parts[0].scale ** 2, b.mesh.area * parts[1].scale ** 2]
    mesh = Mesh(vertices, faces, area, nodes, original)
    combined = _Solution(mesh, SparseSkin(ids, weights), np.r_[a.labels, b.labels + a.labels.max() + 1],
                         np.r_[a.heat, b.heat], np.r_[a.owners, b.owners + split],
                         np.r_[a.missing, b.missing], a.proxies + b.proxies, a.failed + b.failed)
    return combined.finish(asset, check)
