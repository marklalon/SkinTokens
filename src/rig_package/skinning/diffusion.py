"""Screened Laplacian solves. Keep only four influences per output row."""
import logging

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ..glb_io import SparseSkin
from .assemblies import assembly_sources
from .binding import _heat, recover_sources
from .mesh import Components, adjacency, couple_walls, match_layers

try:
    from cvxopt import cholmod, matrix as dense_matrix, spmatrix
except (ImportError, OSError):
    cholmod = None

logger = logging.getLogger(__name__)

# Small components rarely amortize the conversion to CVXOPT.
_CHOLMOD_MIN_ROWS = 1024


# Estimate two factors with fill-in, indices and work space. This controls
# proxy resolution, never admission of the input mesh.
_FACTOR_BYTES = 64 * 1024**2
_BYTES_PER_ENTRY = 32 * 16


def _proxy(points, graph, budget, check):
    """Aggregate only vertices connected *inside* the same voxel.

    This is called on one connected component. Increasing the cell width
    eventually puts the whole component in a single cell.
    """
    origin = points.min(0)
    extent = float(np.ptp(points, axis=0).max())
    cells = max(1, int(np.sqrt(budget / 7)))
    # The diffusion graph is symmetric. Connectivity needs each edge only
    # once, even when several voxel sizes must be tried.
    edges = graph.tocoo(copy=False)
    upper = edges.row < edges.col
    left, right = edges.row[upper], edges.col[upper]
    del edges, upper
    while True:
        check()
        cell = np.minimum(((points - origin) * (cells / extent)).astype(np.int32), cells - 1)
        key = (cell[:, 0] * cells + cell[:, 1]) * cells + cell[:, 2]
        local = key[left] == key[right]
        inside = csr_matrix((np.ones(local.sum(), bool), (left[local], right[local])),
                            shape=graph.shape)
        count, labels = connected_components(inside, directed=False)
        del inside
        entries = count
        if count <= budget:
            assign = csr_matrix((np.ones(len(points)), labels, np.arange(len(points) + 1, dtype=np.int32)),
                                shape=(len(points), count))
            coarse = (assign.T @ graph @ assign).tocsr()
            coarse.setdiag(0)
            coarse.eliminate_zeros()
            entries += coarse.nnz
            if entries <= budget:
                break
        cells = max(1, min(cells - 1, int(cells * np.sqrt(budget / entries) * .9)))
    # A proxy edge combines a strip of fine edges acting in parallel.
    coarse.data /= np.sqrt(len(points) / count)
    return coarse, assign, labels


def _retain(skin, rows, group, values):
    """Merge one group (joint IDs in ascending order) with previous winners."""
    # Earlier groups win ties. On large meshes most distant joints cannot
    # displace even the fourth weight, so avoid sorting those rows.
    if len(rows) >= 1024:
        cutoff = skin.weights[rows, 3]
        improve = values[:, 0] > cutoff
        for col in range(1, values.shape[1]):
            improve |= values[:, col] > cutoff
        if not improve.all():
            take = np.flatnonzero(improve)
            if not len(take):
                return
            rows, values = rows[take], values[take]
    values = np.where(np.isfinite(values), values, 0).clip(0, 1)
    weights = np.column_stack((skin.weights[rows], values))
    order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    ids = np.column_stack((skin.ids[rows], np.broadcast_to(group, values.shape)))
    skin.weights[rows] = np.take_along_axis(weights, order, axis=1)
    skin.ids[rows] = np.take_along_axis(ids, order, axis=1)


def _cholmod_solver(matrix):
    """Factor once for all RHS groups. CHOLMOD reads only one triangle."""
    coo = matrix.tocoo(copy=False)
    system = spmatrix(coo.data, coo.row, coo.col, size=coo.shape)
    # Simplicial LDL^T avoids supernodal overhead for our narrow RHS groups.
    # CPU workers process one request at a time. Restore CVXOPT's global option.
    previous = cholmod.options.get("supernodal")
    try:
        cholmod.options["supernodal"] = 0
        factor = cholmod.symbolic(system)
        cholmod.numeric(system, factor)
    finally:
        if previous is None:
            cholmod.options.pop("supernodal", None)
        else:
            cholmod.options["supernodal"] = previous

    def solve(rhs):
        result = dense_matrix(rhs)
        cholmod.solve(factor, result)
        return np.asarray(result)

    return solve


def _solve(points, graph, heat, owners, rows, skin, budget, check):
    coarse, assign, labels = graph, None, None
    if graph.nnz + len(rows) > budget:
        coarse, assign, labels = _proxy(points, graph, budget, check)
    active = np.flatnonzero(heat)
    joints = np.unique(owners[active])
    sources = csr_matrix((heat[active], (active, owners[active])),
                         shape=(len(rows), int(joints[-1]) + 1))
    rhs = sources if assign is None else (assign.T @ sources).tocsr()
    del sources
    diagonal = coarse.astype(float, copy=False).sum(1).A1 + rhs.sum(1).A1
    matrix = diags(diagonal, format="csc") - coarse.tocsc()
    check()
    # diffuse() only submits mixed components, each with positive heat.
    # Their screened graph Laplacians are positive definite. Guard against
    # asymmetric rounding during coarsening before using one triangle.
    if (cholmod is not None and matrix.shape[0] >= _CHOLMOD_MIN_ROWS
            and (matrix != matrix.T).nnz == 0):
        try:
            solve = _cholmod_solver(matrix)
        except (ArithmeticError, RuntimeError, ValueError, TypeError):
            logger.warning("CHOLMOD factorization failed, retrying with SuperLU", exc_info=True)
        else:
            if _solve_groups(solve, rhs, joints, graph, labels, heat, owners, rows, skin, check):
                return True
            del solve
            logger.warning("CHOLMOD solve failed, retrying with SuperLU")
        check()
    try:
        factor = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.)
    except RuntimeError:
        return False
    return _solve_groups(factor.solve, rhs, joints, graph, labels, heat, owners, rows, skin, check)


def _solve_groups(solve, rhs, joints, graph, labels, heat, owners, rows, skin, check):
    if labels is not None:
        inverse = (1 / (graph.sum(1).A1 + heat)).astype(np.float32)
    for start in range(0, len(joints), 8):
        check()
        group = joints[start:start + 8]
        try:
            weights = solve(rhs[:, group].toarray(order="F"))
            if not np.isfinite(weights).all():
                raise ArithmeticError("non-finite diffusion solution")
        except (ArithmeticError, RuntimeError, ValueError, TypeError):
            # An earlier group may already have populated top-four slots.
            skin.ids[rows] = 0
            skin.weights[rows] = 0
            return False
        if labels is not None:
            # Prolong and relax on the original triangles to soften cell edges.
            weights = weights.astype(np.float32)[labels]
            # A vertex has at most one heat source. Scatter just this
            # group's contributions instead of storing another N x 8 array.
            heated = np.flatnonzero((owners >= group[0]) & (owners <= group[-1]) & (heat > 0))
            columns = np.searchsorted(group, owners[heated])
            source = heat[heated].astype(np.float32)
            for _ in range(5):
                check()
                update = graph @ weights
                update[heated, columns] += source
                update *= inverse[:, None]
                update -= weights
                update *= .75
                weights += update
                del update
        for i in range(0, len(rows), 65536):
            check()
            _retain(skin, rows[i:i + 65536], group, weights[i:i + 65536])
    return True


def diffuse(mesh, owners, heat, check, surface=None, parents=None, distance=None, joints=None):
    graph = adjacency(mesh, check)
    components = Components(mesh, graph)
    labels = components.labels
    count = len(components.size)
    fixed = None
    if surface is not None and surface.thin_shell:
        graph = couple_walls(mesh, graph, labels, surface, check)
    elif parents is not None:
        if joints is not None:
            fixed = assembly_sources(mesh, components, parents, joints, owners, heat, check)
        # Restore local constraints before terminal-chain heuristics and
        # the top-four solve can give the entire layer to a few extremities.
        restore = match_layers(mesh, components, owners, heat, surface.scale, check)
        if restore is not None:
            heat[restore] = _heat(mesh, distance, surface.scale)[restore]
        recover_sources(mesh, components, owners, heat, distance, parents, surface.scale)
    n = len(labels)
    skin = SparseSkin(np.zeros((n, 4), np.int32), np.zeros((n, 4), np.float32))
    active = heat > 0
    lower = np.full(count, owners.max() + 1, np.int32)
    upper = np.full(count, -1, np.int32)
    np.minimum.at(lower, labels[active], owners[active])
    np.maximum.at(upper, labels[active], owners[active])

    if fixed is not None:
        attached = fixed >= 0
        lower[attached] = upper[attached] = fixed[attached]

    # A single owner gives the exact constant solution. Only unheated
    # components without a contact attachment still need transfer.
    rigid = (lower == upper)[labels]
    skin.ids[rigid, 0] = lower[labels[rigid]]
    skin.weights[rigid, 0] = 1
    mixed = np.flatnonzero((lower < upper)[labels])
    if not len(mixed):
        return skin, components, 0, 0
    budget = max(1, _FACTOR_BYTES // _BYTES_PER_ENTRY)
    order = mixed[np.argsort(labels[mixed], kind="stable")]
    boundaries = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0, True])
    entries = np.r_[0, (1 + np.diff(graph.indptr)[order]).cumsum()][boundaries]
    proxies = failed = start = 0
    while start < len(boundaries) - 1:
        check()
        # Pack whole independent components in one block diagonal solve.
        end = np.searchsorted(entries, entries[start] + budget, side="right") - 1
        if end == start:
            end += 1
            proxies += 1
        rows = order[boundaries[start]:boundaries[end]]
        block = graph if len(rows) == n and count == 1 else graph[rows][:, rows]
        if not _solve(mesh.vertices[rows], block, heat[rows], owners[rows],
                      rows, skin, budget, check):
            failed += 1
        start = end
    return skin, components, proxies, failed
