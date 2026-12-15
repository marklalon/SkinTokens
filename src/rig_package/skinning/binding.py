"""Bone heat sources and transfer to detached or unreferenced geometry."""
import numpy as np
from scipy.spatial import cKDTree

from ..skeleton.geometry import nearest_bones, norm, unit


def sources(asset, mesh, surface, check):
    """A segment rotates with its parent. Give leaves a short outward segment."""
    joints, parents = asset.joints.astype(float), asset.parents
    leaves = np.flatnonzero(np.bincount(parents[1:], minlength=len(joints)) == 0)
    delta = joints[leaves] - joints[parents[leaves]]
    tips = joints[leaves] + unit(delta) * np.minimum(norm(delta) * .35, .04 * surface.scale)[:, None]
    heads, links = np.vstack((joints, tips)), np.r_[parents, leaves]
    points = mesh.vertices
    distance, ends = nearest_bones(points, heads, links, check)
    owners = links[ends]
    mass = np.bincount(mesh.faces.ravel(), weights=mesh.area.repeat(3) / 3,
                       minlength=len(points))
    # Integrated heat scales with local surface area, so increasing the
    # tessellation doesn't make joint transitions sharper.
    eps = surface.scale * 1e-5
    heat = np.minimum(50., 4 * mass / (distance**2 + eps**2))
    for start in range(0, len(points), 32768):
        check()
        s = slice(start, start + 32768)
        p = points[s]
        a = heads[owners[s]]
        d = unit(heads[ends[s]] - a)
        target = a + d * np.clip(((p - a) * d).sum(1), 0, norm(heads[ends[s]] - a))[:, None]
        ray = unit(target - p)
        if surface.scene is not None:
            hit, _ = surface.cast(p + eps * ray, ray)
            heat[s][hit < distance[s] - 2 * eps] = 0

    reach = np.zeros(len(joints))
    np.maximum.at(reach, links[1:], norm(heads[1:] - heads[links[1:]]))
    return owners, distance, heat, reach


def prune(skin, points, joints, distance, reach, scale):
    """A lower bound to distance from any segment owned by this joint."""
    for slot in range(4):
        ids = skin.ids[:, slot]
        far = norm(points - joints[ids]) - reach[ids] > 3 * distance + .06 * scale
        skin.weights[far, slot] = 0
    total = skin.weights.sum(1)
    skin.weights /= np.maximum(total, 1e-12)[:, None]
    return total < 1e-8


def _interpolate(points, mesh, faces, tree, skin):
    """Project onto nearby solved triangles and merge shared joint IDs."""
    from trimesh.triangles import closest_point, points_to_barycentric

    k = min(len(faces), 6)
    _, near = tree.query(points, k=k)
    triangles = faces[near.reshape(-1)]
    closest = closest_point(mesh.vertices[triangles], points.repeat(k, axis=0))
    dist = norm(closest.reshape(-1, k, 3) - points[:, None])
    best = dist.argmin(1) + np.arange(len(points)) * k
    tri = triangles[best]
    bary = points_to_barycentric(mesh.vertices[tri].astype(float), closest[best])
    bary = np.nan_to_num(bary, nan=0., posinf=0., neginf=0.).clip(0, 1)
    ids = skin.ids[tri].reshape(-1, 12)
    weights = (skin.weights[tri] * bary[:, :, None]).reshape(-1, 12)
    for i in range(1, 12):
        same = ids[:, :i] == ids[:, i:i + 1]
        rows = np.flatnonzero(same.any(1))
        weights[rows, same[rows].argmax(1)] += weights[rows, i]
        weights[rows, i] = 0
    order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    return (np.take_along_axis(ids, order, axis=1), np.take_along_axis(weights, order, axis=1),
            dist.min(1))


def transfer(mesh, skin, missing, labels, owners, distance, scale, check):
    """Prefer nearby body weights. Otherwise bind to the closest segment."""
    rows = np.flatnonzero(missing)
    if not len(rows):
        return
    skin.ids[rows] = 0
    skin.ids[rows, 0] = owners[rows]
    skin.weights[rows] = (1, 0, 0, 0)
    solved = ~missing[mesh.faces].any(1)
    # Small decorations and hair cards may have a single accidental source.
    # Prefer the underlying body to transferring those rigid weights to
    # adjacent decorations.
    parts = labels[mesh.faces[:, 0]]
    area = np.bincount(parts, weights=mesh.area * solved)
    faces = mesh.faces[solved & (area[parts] >= .005 * area.max())]
    if not len(faces):
        return
    tree = cKDTree(mesh.vertices[faces].mean(1))
    gaps = np.full(len(skin), np.inf)
    for start in range(0, len(rows), 4096):
        check()
        block = rows[start:start + 4096]
        ids, weights, gap = _interpolate(mesh.vertices[block], mesh, faces, tree, skin)
        total = weights.sum(1)
        local = (gap <= np.minimum(distance[block] + .01 * scale, .08 * scale)) & (total > 1e-8)
        gaps[block[local]] = gap[local]
        skin.ids[block[local]] = ids[local]
        skin.weights[block[local]] = weights[local] / total[local, None]

    # On a tiny detached piece, use the attachment point for the entire
    # piece. Sampling each tip independently can stretch a hair card across
    # several joints. Leave larger or partly solved components alone.
    size = np.bincount(labels)
    small = (size <= 32) & (size == np.bincount(labels[rows], minlength=len(size)))
    candidates = rows[small[labels[rows]] & np.isfinite(gaps[rows])]
    anchors = np.full(len(size), -1, np.int32)
    candidates = candidates[np.argsort(gaps[candidates])]
    _, first = np.unique(labels[candidates], return_index=True)
    anchors[labels[candidates[first]]] = candidates[first]
    attached = rows[anchors[labels[rows]] >= 0]
    extent = np.zeros(len(size))
    anchor = anchors[labels[attached]]
    np.maximum.at(extent, labels[attached], norm(mesh.vertices[attached] - mesh.vertices[anchor]))
    rigid = attached[extent[labels[attached]] < .05 * scale]
    skin.ids[rigid] = skin.ids[anchors[labels[rigid]]]
    skin.weights[rigid] = skin.weights[anchors[labels[rigid]]]
