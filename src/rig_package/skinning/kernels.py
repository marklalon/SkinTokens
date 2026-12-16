"""Compiled row kernels for the diffusion solve. Each has a NumPy fallback.

Both kernels reproduce the arithmetic of the NumPy code they replace, in
the same order and precision, so results do not depend on JIT availability.
"""
import logging
from functools import cache

import numpy as np

try:
    from numba import prange
except ImportError:
    prange = range


def _retain_rows(weights, ids, rows, group, values, prefilter):
    """Stable top four of a row's previous winners followed by ``values``."""
    n, k = values.shape
    top = np.empty((n, 4), np.float64)
    who = np.empty((n, 4), np.int64)
    for r in prange(n):
        row = rows[r]
        if prefilter:
            cutoff = weights[row, 3]
            improve = False
            for c in range(k):
                if values[r, c] > cutoff:
                    improve = True
                    break
            if not improve:
                continue
        filled = 0
        for c in range(4 + k):
            if c < 4:
                value = np.float64(weights[row, c])
                joint = np.int64(ids[row, c])
            else:
                value = np.float64(values[r, c - 4])
                if not np.isfinite(value):
                    value = 0.
                value = min(max(value, 0.), 1.)
                joint = np.int64(group[r, c - 4])
            # An equal earlier entry stays ahead (a stable descending sort).
            at = filled
            while at > 0 and top[r, at - 1] < value:
                at -= 1
            if at >= 4:
                continue
            last = min(filled, 3)
            for s in range(last, at, -1):
                top[r, s] = top[r, s - 1]
                who[r, s] = who[r, s - 1]
            top[r, at] = value
            who[r, at] = joint
            filled = min(filled + 1, 4)
        for s in range(4):
            weights[row, s] = top[r, s]
            ids[row, s] = who[r, s]


def _relax(indptr, indices, data, weights, column, source, inverse, steps):
    """Damped Jacobi steps ``w += .75 * ((A @ w + s) / d - w)`` in float32."""
    n, k = weights.shape
    current = weights
    scratch = np.empty_like(weights)
    damping = np.float32(.75)
    for _ in range(steps):
        for i in prange(n):
            # Visit each neighbor once for all columns. Every entry still
            # accumulates its terms in CSR order.
            for c in range(k):
                scratch[i, c] = 0
            for jj in range(indptr[i], indptr[i + 1]):
                a, j = data[jj], indices[jj]
                for c in range(k):
                    scratch[i, c] += a * current[j, c]
            for c in range(k):
                total = scratch[i, c]
                if column[i] == c:
                    total += source[i]
                total *= inverse[i]
                total -= current[i, c]
                total *= damping
                scratch[i, c] = current[i, c] + total
        current, scratch = scratch, current
    return current


def _group_rows(words):
    """Label equal rows in order of first occurrence, with an open-address hash.

    Also return each group's size and its first two rows (-1 if absent).
    """
    n, k = words.shape
    size = 1
    while size < 2 * n:
        size *= 2
    mask = np.uint64(size - 1)
    table = np.full(size, -1, np.int64)
    labels = np.empty(n, np.int64)
    counts = np.zeros(n, np.int64)
    first = np.empty(n, np.int64)
    second = np.full(n, -1, np.int64)
    groups = 0
    for r in range(n):
        h = np.uint64(0)
        for c in range(k):
            h = (h ^ np.uint64(words[r, c])) * np.uint64(0x9E3779B97F4A7C15)
            h ^= h >> np.uint64(29)
        slot = h & mask
        while True:
            g = table[slot]
            if g < 0:
                table[slot] = groups
                labels[r] = groups
                counts[groups] = 1
                first[groups] = r
                groups += 1
                break
            q = first[g]
            same = True
            for c in range(k):
                if words[q, c] != words[r, c]:
                    same = False
                    break
            if same:
                labels[r] = g
                if counts[g] == 1:
                    second[g] = r
                counts[g] += 1
                break
            slot = (slot + np.uint64(1)) & mask
    return labels, counts[:groups], first[:groups], second[:groups]


def _merge_rows(ids, weights):
    """Sum repeated IDs into their first column, then keep a stable top four."""
    n, k = weights.shape
    out_ids = np.zeros((n, 4), np.int64)
    out = np.zeros((n, 4), weights.dtype)
    for r in range(n):
        w = weights[r].copy()
        for i in range(1, k):
            for c in range(i):
                if ids[r, c] == ids[r, i]:
                    w[c] += w[i]
                    w[i] = 0
                    break
        filled = 0
        for c in range(k):
            value = w[c]
            at = filled
            while at > 0 and out[r, at - 1] < value:
                at -= 1
            if at >= 4:
                continue
            for s in range(min(filled, 3), at, -1):
                out[r, s] = out[r, s - 1]
                out_ids[r, s] = out_ids[r, s - 1]
            out[r, at] = value
            out_ids[r, at] = ids[r, c]
            filled = min(filled + 1, 4)
    return out_ids, out


def _scatter_add(out, index, values):
    """``np.add.at(out, index, values)`` for rows, in the same order."""
    for r in range(len(index)):
        for c in range(out.shape[1]):
            out[index[r], c] += values[r, c]


def _cotangents(vertices, faces, area):
    """Clipped cotangent conductance at each corner, as ``mesh.adjacency``."""
    n = len(faces)
    out = np.empty((n, 3), np.float32)
    low, high = np.float32(.025), np.float32(5.)
    for f in prange(n):
        for i in range(3):
            a, b, c = faces[f, i], faces[f, (i + 1) % 3], faces[f, (i + 2) % 3]
            dot = np.float32(0)
            for d in range(3):
                dot += (vertices[a, d] - vertices[c, d]) * (vertices[b, d] - vertices[c, d])
            out[f, i] = min(max(dot / (np.float32(4) * area[f]), low), high)
    return out


def _jit(function, signature, **options):
    """Cache compiled code on disk when the package directory is writable."""
    from numba import njit
    try:
        return njit(signature, cache=True, **options)(function)
    except Exception:
        return njit(signature, **options)(function)


@cache
def kernels():
    """Compile once per process. Returns ``None`` when Numba is unavailable."""
    try:
        import numba
        from numba import config, types

        if config.DISABLE_JIT:
            return None
        f4, f8, i4, i8 = types.float32, types.float64, types.int32, types.int64
        any2 = lambda t: types.Array(t, 2, "A", readonly=True)
        retain = _jit(_retain_rows, [types.void(types.Array(f4, 2, "C"), types.Array(i4, 2, "C"),
                                                types.Array(i8, 1, "C", readonly=True), any2(i8),
                                                any2(v), types.boolean)
                                     for v in (f4, f8)], parallel=True)
        vec = lambda t: types.Array(t, 1, "C", readonly=True)
        relax = _jit(_relax, types.Array(f4, 2, "C")(vec(i8), vec(i8), vec(f4), types.Array(f4, 2, "C"),
                                                     vec(i8), vec(f4), vec(f4), i8), parallel=True)
        u4 = types.Array(types.uint32, 2, "C", readonly=True)
        out = types.Array(i8, 1, "C")
        group = _jit(_group_rows, types.Tuple((out, out, out, out))(u4))
        # Projection threads call merge concurrently. Release the GIL without
        # entering a second parallel region (unsafe with Numba workqueue).
        merge = _jit(_merge_rows, [types.Tuple((types.Array(i8, 2, "C"), types.Array(v, 2, "C")))(
                                       any2(i8), any2(v)) for v in (f4, f8)], nogil=True)
        scatter = _jit(_scatter_add, [types.void(types.Array(v, 2, "C"), vec(i4), any2(v))
                                      for v in (f4, f8)])
        cot = _jit(_cotangents, types.Array(f4, 2, "C")(any2(f4), any2(i4), vec(f4)), parallel=True)
        return numba, retain, relax, group, merge, scatter, cot
    except Exception:
        logging.getLogger(__name__).warning("Diffusion kernels unavailable, using NumPy",
                                            exc_info=True)
        return None


def retain(skin, rows, group, values, prefilter):
    """Merge ``values`` into ``skin`` rows in place. False if not compiled."""
    compiled = kernels()
    if compiled is None:
        return False
    if values.dtype not in (np.float32, np.float64):
        values = values.astype(np.float64)
    compiled[1](skin.weights, skin.ids, np.ascontiguousarray(rows, np.int64),
                np.broadcast_to(np.asarray(group, np.int64), values.shape), values, bool(prefilter))
    return True


def relax(graph, weights, column, source, inverse, steps):
    """Run ``steps`` relaxation steps. Returns ``None`` if not compiled."""
    compiled = kernels()
    if compiled is None or graph.dtype != np.float32 or weights.dtype != np.float32:
        return None
    return compiled[2](graph.indptr.astype(np.int64), graph.indices.astype(np.int64), graph.data,
                       np.ascontiguousarray(weights), column, source, inverse, steps)


def group_rows(keys):
    """Group equal rows of a C-contiguous 2-D array by their bytes.

    Returns ``(labels, counts, first, second)`` with groups numbered in order
    of first occurrence, or ``None`` if not compiled. ``first`` and
    ``second`` are each group's first two rows, ``second`` -1 for a single.
    """
    compiled = kernels()
    if compiled is None:
        return None
    keys = np.ascontiguousarray(keys)
    words = keys.view(np.uint32).reshape(len(keys), -1)
    return compiled[3](words)


def merge(ids, weights):
    """Compiled ``binding._merge``. Returns ``None`` if not compiled."""
    compiled = kernels()
    if compiled is None or weights.dtype not in (np.float32, np.float64) or not len(ids):
        return None
    top_ids, top = compiled[4](ids.astype(np.int64, copy=False), weights)
    return top_ids.astype(ids.dtype, copy=False), top


def scatter_add(out, index, values):
    """``np.add.at`` over rows of a C-contiguous float array. False if not compiled."""
    compiled = kernels()
    if (compiled is None or out.dtype not in (np.float32, np.float64) or values.dtype != out.dtype
            or not out.flags.c_contiguous):
        return False
    compiled[5](out, np.ascontiguousarray(index, np.int32), values)
    return True


def cotangents(vertices, faces, area):
    """Compiled corner conductances. Returns ``None`` if not compiled."""
    compiled = kernels()
    if (compiled is None or vertices.dtype != np.float32 or faces.dtype != np.int32
            or area.dtype != np.float32):
        return None
    return compiled[6](vertices, faces, np.ascontiguousarray(area))
