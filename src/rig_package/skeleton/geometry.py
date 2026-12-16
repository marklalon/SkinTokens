"""Request-local surface and volume evidence, shared across skeletons and edits."""

import logging
from functools import cache

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from ..appendages import area_probes, detect
from ..utils import parallel_rows


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(norm(v)[..., None], 1e-12)


def distinct_tips(points):
    """Group nearby terminals in normalized coordinates, outermost first."""
    keep = []
    for i in np.argsort(-abs(points[:, 0])):
        if not keep or norm(points[i] - points[keep]).min() > .0375:
            keep.append(i)
    return points[keep]


def _nearest_block(xyz, joints, start, length2):
    """Fuse projections and the stable minimum without a segment matrix."""
    n = xyz.shape[1]
    best = np.full(n, np.inf)
    owners = np.ones(n, np.int64)
    d2 = np.empty((len(joints), n), np.float64)
    for k in range(len(joints)):
        for i in range(n):
            dx = joints[k, 0] - xyz[0, i]
            dy = joints[k, 1] - xyz[1, i]
            dz = joints[k, 2] - xyz[2, i]
            d2[k, i] = dx * dx + dy * dy + dz * dz
    for k in range(len(start)):
        length = length2[k]
        if length == 0:
            continue
        denom = max(length, 1e-20)
        a = start[k]
        for i in range(n):
            d = d2[a, i]
            twice_dot = d + length - d2[k + 1, i]
            t = min(max(twice_dot * .5 / denom, 0.), 1.)
            segment = d + t * (t * length - twice_dot)
            if segment < best[i]:
                best[i] = segment
                owners[i] = k + 1
    return np.sqrt(np.maximum(best, 0.)), owners


@cache
def distance_kernel():
    """Compile one signature at CPU worker startup, including read-only inputs."""
    try:
        from numba import config, njit, types

        if config.DISABLE_JIT:
            return None
        coords = types.Array(types.float64, 2, "C", readonly=True)
        indices = types.Array(types.int64, 1, "C", readonly=True)
        lengths = types.Array(types.float64, 1, "C", readonly=True)
        # Keep the arithmetic order of the SciPy path, including at ties.
        return njit((coords, coords, indices, lengths))(_nearest_block)
    except Exception:
        logging.getLogger(__name__).warning(
            "Bone distance kernel unavailable, using SciPy", exc_info=True)
        return None


def nearest_bones(points, joints, parents, check=None):
    """Exact point-to-segment distances. Bound scratch space for long decodes."""
    start = parents[1:]
    length2 = norm(joints[1:] - joints[start]) ** 2
    distances, owners = [], []
    # Work on contiguous point vectors per bone, keeping the distance and
    # projection buffers small enough to reuse between arithmetic passes.
    block_size = max(1, 32_768 // len(start))
    kernel = None
    if (joints.dtype == np.float64 and joints.shape == (len(parents), 3)
            and points.ndim == 2 and points.shape[1] == 3 and length2.ndim == 1):
        kernel = distance_kernel()
    if kernel is not None:
        joints = np.ascontiguousarray(joints)
        start = np.ascontiguousarray(start, np.int64)
    else:
        length2 = length2[:, None]
        denom = np.maximum(length2, 1e-20)
    for i in range(0, len(points), block_size):
        if check is not None:
            check()
        block = points[i:i + block_size]
        if kernel is not None:
            xyz = np.ascontiguousarray(block.T, np.float64)
            distance, owner = kernel(xyz, joints, start, length2)
            distances.append(distance)
            owners.append(owner)
            continue
        d2 = cdist(joints, block, "sqeuclidean")
        segment = d2[start]
        twice_dot = segment + length2
        twice_dot -= d2[1:]
        t = twice_dot * .5
        t /= denom
        np.clip(t, 0, 1, out=t)
        segment += t * (t * length2 - twice_dot)
        segment[length2[:, 0] == 0] = np.inf
        best = segment.argmin(axis=0)
        distances.append(np.sqrt(np.maximum(segment[best, np.arange(len(block))], 0)))
        owners.append(best + 1)
    return np.concatenate(distances), np.concatenate(owners)


def _sample(vertices, faces, points, ids):
    a, b, c = vertices[faces[ids]].transpose(1, 0, 2)
    normals = unit(np.cross(b - a, c - a))

    # Give small disconnected parts a modest boost. UV seams can also split
    # components, so never let a single small island dominate the ranking.
    graph = csr_matrix((np.ones(len(faces) * 2, bool),
                        (faces[:, :2].ravel(), faces[:, 1:].ravel())),
                       shape=(len(vertices), len(vertices)))
    _, labels = connected_components(graph, directed=False)
    parts = labels[faces[ids, 0]]
    fractions = np.bincount(parts)[parts] / len(ids)
    return points, normals, np.clip((0.1 / fractions) ** 0.5, 1, 2)


class Surface:
    def __init__(self, mesh, *, species=None):
        self.region = None
        tags = {tag.strip().casefold() for tag in (species or "").split(",")}
        self.fluttering = tags == {"winged", "fluttering"}
        vertices = np.ascontiguousarray(mesh.vertices, np.float32)
        faces = np.ascontiguousarray(mesh.faces, np.int32)
        extent = np.ptp(vertices, axis=0)
        self.scale = float(extent.max()) or 1.0
        self.center = (vertices.min(0) + vertices.max(0)) / 2
        self.axis = None
        self.volume_confidence = 0.
        self.wall_limit = .005 * self.scale
        self.thin_shell = False
        self.faces = faces
        self.scene = None
        samples = (getattr(mesh, "meta", None) or {}).get("surface_samples")
        if samples is None:
            probes = area_probes(vertices, faces)
            self.appendages, _ = detect(vertices, faces, probes, trace=True)
            if probes is None:
                self.points = vertices[:4096]
                self.radius = np.full(len(self.points), self.scale * 0.04)
                self.weights = np.ones(len(self.points))
                return
            points, ids, _ = probes
        else:
            points, ids, self.appendages = samples

        self.points, normals, weights = _sample(vertices, faces, points, ids)
        self.scene = EmbreeScene()
        self.triangles = TriangleMesh(self.scene, vertices, faces)
        # Cast from just inside the surface. A trustworthy opposite wall
        # faces away from us and has no nearby layer on the exterior side.
        eps = self.scale * 1e-5
        dist, facing = self.cast(self.points - eps * normals, -normals)
        exterior, _ = self.cast(self.points + eps * normals, normals)
        # Estimate typical wall thickness by area. Allow thicker folds on
        # a shell, but never bridge a gap over one percent of the extent.
        # A few thin details alone cannot pass the coverage test.
        self.wall_limit = float(np.clip(2 * np.median(dist), self.wall_limit, .01 * self.scale))
        self.thin_shell = self.wall_hits(dist, facing).mean() > .8
        reliable = ((dist > self.scale * .006) & (dist < self.scale)
                    & (facing > .25) & (exterior > dist))
        self.volume_confidence = float(reliable.mean())
        # The obliqueness correction limits overestimates on grazing rays.
        radius = dist[reliable] * np.sqrt(facing[reliable]) / 2
        default = np.median(radius) if self.volume_confidence >= .15 else self.scale * .04
        self.radius = np.full(len(dist), default)
        self.radius[reliable] = radius
        self.radius = self.radius.clip(.012 * self.scale, .25 * self.scale)
        self.weights = weights / np.sqrt(self.radius)
        self._find_symmetry(extent, normals)
        self._inside = {}

    def wall_hits(self, distance, facing):
        return (distance < self.wall_limit) & (facing > .8)

    def cast(self, points, directions):
        distance, facing, _ = self.cast_faces(points, directions)
        return distance, facing

    def cast_faces(self, points, directions):
        points = np.ascontiguousarray(points, np.float32)
        rays = np.ascontiguousarray(directions, np.float32)
        tfar = np.empty(len(points), np.float32)
        prim = np.empty(len(points), np.int32)
        normal = np.empty((len(points), 3), np.float32)

        # Embree releases the GIL. Each ray is traced independently.
        def trace(rows):
            hits = self.scene.run(points[rows], rays[rows], output=1)
            tfar[rows], prim[rows], normal[rows] = hits["tfar"], hits["primID"], hits["Ng"]

        parallel_rows(trace, len(points), min_chunk=4096)
        normal[prim < 0] = 0
        facing = (unit(normal) * directions).sum(axis=1)
        return tfar, facing, prim

    def _find_symmetry(self, extent, normals):
        # Check the reflected surface itself, before looking at any bones.
        best = .9
        eps = self.scale * .008
        for axis in range(3):
            if extent[axis] < .08 * self.scale:
                continue
            p, n = self.points[::4].copy(), normals[::4].copy()
            p[:, axis] = 2 * self.center[axis] - p[:, axis]
            n[:, axis] *= -1
            distance, facing = self.cast(p + eps * n, -n)
            match = ((distance < 2 * eps) & (facing < -.75)).mean()
            if match > best:
                self.axis, best = axis, match

    def occupied(self, points):
        """Sparse voxel occupancy from first-exit votes along six directions."""
        cell = self.scale / 256
        keys = [tuple(k) for k in np.rint(points / cell).astype(int)]
        missing = list(dict.fromkeys(k for k in keys if k not in self._inside))
        if missing:
            origins = np.repeat(np.array(missing) * cell, 6, axis=0)
            axes = np.tile(np.vstack([np.eye(3), -np.eye(3)]), (len(missing), 1))
            _, sign = self.cast(origins, axes)
            votes = (sign.reshape(-1, 6) > 0).sum(axis=1)
            self._inside.update(zip(missing, votes >= 4))
        return np.array([self._inside[k] for k in keys])

    def sections(self, points, along):
        """Opposing rays across the bone give an offset to the section center."""
        normal = np.eye(3)[np.abs(along).argmin(axis=1)]
        x = unit(np.cross(normal, along))
        y = np.cross(along, x)
        axes = np.stack([x, y, -x, -y], axis=1)
        distances, facing = self.cast(points.repeat(4, axis=0), axes.reshape(-1, 3))
        d = distances.reshape(-1, 4)
        valid = ((facing.reshape(-1, 4) > .1).all(1) & (d.max(1) < self.scale * .4)
                 & self.occupied(points))
        d = np.where(valid[:, None], d, 0.)
        width = d[:, :2] + d[:, 2:]
        offset = ((d[:, :2] - d[:, 2:])[:, :, None] * axes[:, :2]).sum(1) / 2
        return offset, width.min(1) / 2, valid

    def volume(self, edges):
        if self.volume_confidence < .15:
            return None
        starts = edges[:, 0]
        vectors = edges[:, 1] - starts
        points = (starts[:, None] + vectors[:, None] * np.array([.2, .5, .8])[:, None])
        points = points.reshape(-1, 3)
        offset, radius, valid = self.sections(points, unit(vectors).repeat(3, axis=0))
        penalty = np.minimum(1, norm(offset) / np.maximum(radius, self.scale * .01))
        fit = np.where(valid, 1 - penalty * .5, self.occupied(points) * .75)
        return float(np.average(fit, weights=norm(vectors).repeat(3)))
