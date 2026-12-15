"""CPU bone heat skinning for one selected, repaired skeleton."""
import numpy as np

from src.errors import GenerationError
from . import quality
from .binding import prune, sources, transfer
from .diffusion import diffuse
from .mesh import build_mesh


def bind(asset, surface, ends, check):
    """Return a SparseSkin in upload order and JSON-safe diagnostics."""
    mesh = build_mesh(asset, ends, check)
    if not len(mesh.faces):
        raise GenerationError("no non-degenerate triangles for skinning")
    owners, distance, heat, reach = sources(asset, mesh, surface, check)
    check()
    skin, labels, proxies, failed = diffuse(mesh, owners, heat, check)
    check()
    missing = prune(skin, mesh.vertices, asset.joints, distance, reach, surface.scale)
    transfer(mesh, skin, missing, labels, owners, distance, surface.scale, check)
    if missing.any():
        empty = prune(skin, mesh.vertices, asset.joints, distance, reach, surface.scale)
        skin.ids[empty, 0] = owners[empty]
        skin.weights[empty] = (1, 0, 0, 0)
    order = np.argsort(-skin.weights, axis=1, kind="stable")
    skin.ids = np.take_along_axis(skin.ids, order, axis=1)
    skin.weights = np.take_along_axis(skin.weights, order, axis=1)
    skin.ids[skin.weights == 0] = 0
    check()
    result = skin.take(mesh.original_to_node)
    quality.validate(result, mesh, asset.J)
    stats = quality.measure(mesh, skin, asset, labels, heat, owners, check)
    stats.update(fallback_ratio=float(missing[mesh.original_to_node].mean()),
                 proxy_components=proxies, failed_blocks=failed)
    return result, stats
