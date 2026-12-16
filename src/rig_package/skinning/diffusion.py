"""Screened Laplacian solves. Keep only four influences per output row."""
import logging

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ..glb_io import SparseSkin
from . import kernels
from .assemblies import assembly_sources
from .binding import branch_limits, recover_sources
from .mesh import Components, adjacency, couple_walls

try:
    from cvxopt import cholmod, matrix as dense_matrix, spmatrix
except (ImportError, OSError):
    cholmod = None

logger = logging.getLogger(__name__)

# Small components rarely amortize the conversion to CVXOPT.
_CHOLMOD_MIN_ROWS = 1024
# Up to this many RHS groups, a supernodal factorization pays for itself.
_SUPERNODAL_MAX_SOLVES = 2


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
    graph = graph.tocsr()
    rows = np.repeat(np.arange(graph.shape[0], dtype=np.int32), np.diff(graph.indptr))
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
            # assign.T @ graph @ assign, summing each fine edge into its cell
            # pair directly. Clipped float32 conductances add exactly in float64.
            coarse = csr_matrix((graph.data.astype(float), (labels[rows], labels[graph.indices])),
                                shape=(count, count))
            coarse.setdiag(0)
            coarse.eliminate_zeros()
            entries += coarse.nnz
            if entries <= budget:
                break
        cells = max(1, min(cells - 1, int(cells * np.sqrt(budget / entries) * .9)))
    # A proxy edge combines a strip of fine edges acting in parallel.
    coarse.data /= np.sqrt(len(points) / count)
    return coarse, assign, labels


def _retain(skin, rows, group, values, check=None):
    """Merge a group of shared or per-row joint IDs with previous winners."""
    ids = np.broadcast_to(group, values.shape)
    whole = len(rows) - len(rows) % 65536
    if kernels.kernels() is not None:
        # One compiled pass per block size class, with the same prefilter.
        if check is not None:
            check()
        shared = np.ndim(group) < 2
        if whole:
            kernels.retain(skin, rows[:whole], group if shared else ids[:whole],
                           values[:whole], True)
        if whole < len(rows):
            kernels.retain(skin, rows[whole:], group if shared else ids[whole:],
                           values[whole:], len(rows) - whole >= 1024)
        return
    for i in range(0, len(rows), 65536):
        if check is not None:
            check()
        block = slice(i, i + 65536)
        _retain_block(skin, rows[block], ids[block], values[block])


def _retain_block(skin, rows, group, values):
    if kernels.retain(skin, rows, group, values, len(rows) >= 1024):
        return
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
            rows, group, values = rows[take], group[take], values[take]
    values = np.where(np.isfinite(values), values, 0).clip(0, 1)
    weights = np.column_stack((skin.weights[rows], values))
    order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    ids = np.column_stack((skin.ids[rows], group))
    skin.weights[rows] = np.take_along_axis(weights, order, axis=1)
    skin.ids[rows] = np.take_along_axis(ids, order, axis=1)


def _cholmod_solver(matrix, solves):
    """Factor once for all RHS groups. CHOLMOD reads only one triangle."""
    coo = matrix.tocoo(copy=False)
    system = spmatrix(coo.data, coo.row, coo.col, size=coo.shape)
    # A supernodal factorization takes about half the time, but each narrow
    # RHS group then solves more slowly. Most blocks need one or two groups.
    # CPU workers process one request at a time. Restore CVXOPT's global option.
    previous = cholmod.options.get("supernodal")
    try:
        cholmod.options["supernodal"] = 2 if solves <= _SUPERNODAL_MAX_SOLVES else 0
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


def _solve(points, graph, heat, owners, rows, skin, budget, check, limits=None):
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

    def run(solve):
        return _solve_groups(solve, rhs, joints, graph, labels, heat, owners, rows, skin,
                             check, points, limits)

    # diffuse() only submits mixed components, each with positive heat.
    # Their screened graph Laplacians are positive definite. Guard against
    # asymmetric rounding during coarsening before using one triangle.
    if (cholmod is not None and matrix.shape[0] >= _CHOLMOD_MIN_ROWS
            and (matrix != matrix.T).nnz == 0):
        # Branch limits add a solve per fork and per projected subtree.
        branched = limits is not None and limits.eligible[rows].any()
        solves = np.inf if branched else -(-len(joints) // 8)
        try:
            solve = _cholmod_solver(matrix, solves)
        except (ArithmeticError, RuntimeError, ValueError, TypeError):
            logger.warning("CHOLMOD factorization failed, retrying with SuperLU", exc_info=True)
        else:
            if run(solve):
                return True
            del solve
            logger.warning("CHOLMOD solve failed, retrying with SuperLU")
        check()
    try:
        factor = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.)
    except RuntimeError:
        return False
    return run(factor.solve)


class _SolveFailure(Exception):
    """Only numerical failures may trigger a retry with another solver."""


def _solve_groups(solve, rhs, joints, graph, labels, heat, owners, rows, skin, check, points, limits):
    if labels is not None:
        inverse = (1 / (graph.sum(1).A1 + heat)).astype(np.float32)

    def values(group):
        check()
        try:
            weights = solve(rhs[:, group].toarray(order="F"))
        except (ArithmeticError, RuntimeError, ValueError, TypeError) as exc:
            raise _SolveFailure from exc
        if not np.isfinite(weights).all():
            raise _SolveFailure("non-finite diffusion solution")
        if labels is not None:
            # Prolong and relax on the original triangles to soften cell edges.
            weights = weights.astype(np.float32)[labels]
            # A vertex has at most one heat source. Scatter just this
            # group's contributions instead of storing another N x 8 array.
            heated = np.flatnonzero(np.isin(owners, group) & (heat > 0))
            columns = np.searchsorted(group, owners[heated])
            source = heat[heated].astype(np.float32)
            check()
            column = np.full(len(weights), -1, np.int64)
            column[heated] = columns
            dense = np.zeros(len(weights), np.float32)
            dense[heated] = source
            relaxed = kernels.relax(graph, weights, column, dense, inverse, 5)
            if relaxed is not None:
                return relaxed
            for _ in range(5):
                check()
                update = graph @ weights
                update[heated, columns] += source
                update *= inverse[:, None]
                update -= weights
                update *= .75
                weights += update
                del update
        return weights

    try:
        if limits is not None and limits.eligible[rows].any():
            joints = _solve_branches(values, joints, points, rows, skin, limits, check)
        for start in range(0, len(joints), 8):
            group = joints[start:start + 8]
            _retain(skin, rows, group, values(group), check)
    except _SolveFailure:
        # An earlier group may already have populated top-four slots.
        skin.ids[rows] = 0
        skin.weights[rows] = 0
        return False
    return True


def _solve_branches(values, joints, points, rows, skin, limits, check):
    """Project complete subtrees before they compete with the trunk for four slots."""
    # Root 0 marks unrestricted joints. Its parent -1 is not a fork.
    roots = limits.branch[joints]
    forks = limits.parents[roots]
    local = np.arange(len(rows))
    for fork in np.unique(forks[forks >= 0]):
        # The fork may have no direct heat, or may itself be below the
        # top-four cutoff. Combine its own solution and all returns once.
        returned = values([fork])[:, 0].astype(float) if fork in joints else np.zeros(len(rows))
        for root in np.unique(roots[forks == fork]):
            ids = joints[roots == root]
            mass = np.zeros(len(rows))
            best = _empty_skin(len(rows))
            for start in range(0, len(ids), 8):
                group = ids[start:start + 8]
                w = values(group)
                mass += w.sum(1)
                _retain(best, local, group, w, check)
            moved = limits.excess(root, points, rows, mass, check)
            returned += moved
            # Uniform scaling preserves the ranking within a branch.
            best.weights *= (1 - moved / np.maximum(mass, 1e-30))[:, None]
            _retain(skin, rows, best.ids, best.weights, check)
        _retain(skin, rows, fork, returned[:, None], check)
    return joints[(roots == 0) & ~np.isin(joints, forks)]


def _empty_skin(n):
    return SparseSkin(np.zeros((n, 4), np.int32), np.zeros((n, 4), np.float32))


def _smooth_cutoff(skin, graph, limits, points, check):
    """Soften discontinuities where neighboring vertices chose different top fours.

    Relax only saturated rows, on their existing support. A rejected limb
    cannot diffuse back across the symmetry plane. Keep the untruncated
    neighbors and rigid attachments as boundary conditions.
    """
    # Keep extremities anchored even when two joints share a limb tip.
    trunk = limits.branch[skin.ids] == 0
    paired = (~trunk * skin.weights).sum(1)
    rows = np.flatnonzero(limits.eligible & trunk.any(1) & (paired > 0) & (paired < .8)
                          & (skin.weights[:, 3] > 0) & (skin.weights[:, 0] < .85))
    if not len(rows):
        return
    weights = skin.weights.copy()
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
    ids = skin.ids[rows]
    roots = limits.branch[ids]
    constraints = []
    for root in np.unique(roots[roots != 0]):
        local = np.flatnonzero((roots == root).any(1))
        mask = roots[local] == root
        cap = limits.caps(root, points, rows[local], check)
        # Preserve any strong-tip exemption granted by the original projection.
        cap = np.maximum(cap, (skin.weights[rows[local]] * mask).sum(1))
        fork = ids[local] == limits.parents[root]
        # If truncation dropped the fork, use the strongest retained trunk
        # influence. Rows with no trunk slot stay fixed.
        target = np.where(fork.any(1), fork.argmax(1), trunk[rows[local]].argmax(1))
        constraints.append((local, mask, cap, target))
    index = np.arange(len(rows)).repeat(4)
    neighbors = graph[rows]
    degree = neighbors.sum(1).A1[:, None]
    indptr = np.arange(0, weights.size + 1, 4, dtype=np.int32)
    shape = len(weights), int(skin.ids.max()) + 1
    for _ in range(5):
        check()
        # Gather four columns per row without allocating a dense N x J field.
        field = csr_matrix((weights.ravel(), skin.ids.ravel(), indptr), shape=shape)
        update = np.asarray((neighbors @ field)[index, ids.ravel()]).reshape(-1, 4)
        update += .5 * degree * weights[rows]
        update /= np.maximum(update.sum(1, keepdims=True), 1e-12)
        for local, mask, cap, target in constraints:
            branch = update[local] * mask
            mass = branch.sum(1)
            excess = (mass - cap).clip(min=0)
            update[local] -= branch * (excess / np.maximum(mass, 1e-12))[:, None]
            update[local, target] += excess
        weights[rows] = update
    skin.weights[rows] = weights[rows]


def diffuse(mesh, owners, heat, check, surface=None, parents=None, distance=None, joints=None):
    # Only the mesh determines the graph. Candidates may share a mesh.
    graph = getattr(mesh, "_adjacency", None)
    if graph is None:
        graph = adjacency(mesh, check)
        mesh._adjacency = graph
    components = Components(mesh, graph)
    labels = components.labels
    count = len(components.size)
    fixed = limits = None
    if surface is not None and surface.thin_shell:
        graph = couple_walls(mesh, graph, labels, surface, check)
    elif parents is not None:
        if joints is not None:
            fixed = assembly_sources(mesh, components, parents, joints, owners, heat, check)
            graph = couple_walls(mesh, graph, labels, surface, check, components=components, heat=heat)
        gaps = np.bincount(labels[heat == 0], minlength=count) > 0
        recover_sources(mesh, components, owners, heat, distance, parents, surface.scale, check)
        if joints is not None:
            limits = branch_limits(mesh, components, joints, parents, surface, owners, heat, gaps, check)
    n = len(labels)
    skin = _empty_skin(n)
    lower, upper = components.source_range(owners, heat > 0)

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
                      rows, skin, budget, check, limits):
            failed += 1
        start = end
    if limits is not None:
        _smooth_cutoff(skin, graph, limits, mesh.vertices, check)
    return skin, components, proxies, failed
