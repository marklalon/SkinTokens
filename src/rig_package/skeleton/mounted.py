"""Separate a seated rider and a quadruped using whole mesh instances."""
from dataclasses import dataclass

import numpy as np

from src.errors import GenerationError
from ..info.asset import Asset
from .geometry import Surface, norm
from .regions import Supports, branches, has_area, paired_sections
from .repair import repair
from .scoring import rank


@dataclass(frozen=True)
class Mounted:
    supports: Supports
    rider: np.ndarray

    def views(self, mesh):
        for mask in (~self.rider, self.rider):
            vertices = mesh.vertices[mask]
            lower, upper = vertices.min(0), vertices.max(0)
            origin = (lower + upper) / 2
            scale = (upper - lower).max() / 2
            remap = np.cumsum(mask, dtype=np.int32) - 1
            faces = remap[mesh.faces[mask[mesh.faces[:, 0]]]]
            local = Asset.from_data(vertices=(vertices - origin) / scale, faces=faces,
                                    cls=mesh.cls, path=mesh.path)
            yield local, origin, scale


def detect(asset):
    """Require a tall, centered upper body straddling the back between four feet."""
    ends = asset.vertex_bias
    if ends is None or len(ends) < 2 or np.any(np.diff(ends, prepend=0) <= 0):
        return
    v = asset.vertices
    lo, hi = v.min(0), v.max(0)
    height = hi[2] - lo[2]
    if height <= 0 or hi[1] - lo[1] < .8 * height:
        return
    # A clear break in instance tops keeps the rider's feet and hanging
    # clothing with the torso even when they extend well below the saddle.
    tops = (np.maximum.reduceat(v[:, 2], np.r_[0, ends[:-1]]) - lo[2]) / height
    upper = tops > .75
    if upper.all() or tops[upper].min() - tops[~upper].max() < .2:
        return
    rider = np.repeat(upper, np.diff(np.r_[0, ends]))
    bottom, top = v[rider].min(0), v[rider].max(0)
    width, depth, tall = top - bottom
    base, back = v[~rider].min(0), v[~rider].max(0)
    center = (base[0] + back[0]) / 2
    if (base[2] != lo[2] or not .45 * height < back[2] - base[2] < .75 * height
            or not .55 * height < tall < .9 * height or max(width, depth) >= tall
            or width < .2 * height or abs((bottom[0] + top[0]) / 2 - center) > .06 * height):
        return
    # Higher sections can intersect the mount's muzzle or low ornaments.
    sections = paired_sections(asset, center, lo[2], height, (.03, .05), .06)
    if sections is None:
        return
    pairs, _ = sections
    if not pairs[0, 1] < (bottom[1] + top[1]) / 2 < pairs[1, 1]:
        return
    # A helmet or crest above the back cannot supply two suspended legs.
    low = v[rider & (v[:, 2] < back[2] - .2 * height)]
    low = low[(low[:, 1] > pairs[0, 1]) & (low[:, 1] < pairs[1, 1])]
    if any(np.sum(sign * (low[:, 0] - center) > pairs[:, 0].mean()) < 3 for sign in (-1, 1)):
        return
    on_rider = rider[asset.faces[:, 0]]
    if not has_area(v, asset.faces[on_rider]) or not has_area(v, asset.faces[~on_rider]):
        return
    return Mounted(Supports(pairs, center, lo[2], height, (back[0] - base[0]) / 2), rider)


@dataclass(frozen=True)
class Part:
    index: int
    asset: Asset
    surface: Surface
    scale: float
    joints: np.ndarray  # in the shared frame, asset stays in the local frame
    edits: list


def _anchor(supports, mount, rider):
    """Only attach to the central ancestry of the four leg forks."""
    j, p = mount.joints, mount.asset.parents
    legs = branches(supports, j, p)
    if len(legs) != 4:
        return
    spine = np.zeros(len(j), bool)
    for ids in legs.values():
        i = p[ids[0]]
        while i >= 0 and not spine[i]:
            spine[i] = True
            i = p[i]
    root = rider.joints[0]
    h = supports.height
    # Require a pelvis between the supports, a rising trunk and legs on
    # opposite sides. A local decode of an accessory alone cannot qualify.
    if (not supports.pairs[0, 1] < root[1] < supports.pairs[1, 1]
            or abs(root[0] - supports.center) > .06 * h
            or rider.joints[:, 2].max() < root[2] + .2 * h):
        return
    feet = rider.joints[rider.joints[:, 2] < root[2] - .15 * h, 0] - supports.center
    if any(not np.any(sign * feet > .06 * h) for sign in (-1, 1)):
        return
    spine &= (abs(j[:, 0] - supports.center) < .04 * h) & (j[:, 2] < root[2])
    distance = np.where(spine, norm(j - root), np.inf)
    if distance.min() <= .25 * h:
        return int(distance.argmin())


def _parts(view, rows, check):
    local, origin, scale = view
    try:
        surface, ranked, _ = rank(local, rows, check)
    except GenerationError:
        return
    for original in ranked:
        result, edits = repair(surface, original, ranked, check)
        joints = result.asset.joints * scale + origin
        yield Part(result.index, result.asset, surface, scale, joints, edits)


def assemble(layout, mesh, rows, check):
    """Row 0 is the full fallback, row 1 the mount, remaining rows the rider."""
    lower, upper = layout.views(mesh)
    mount = next(_parts(lower, [r for r in rows if r.index == 1], check), None)
    if mount is None:
        return
    for rider in _parts(upper, [r for r in rows if r.index >= 2], check):
        anchor = _anchor(layout.supports, mount, rider)
        if anchor is None:
            continue
        parents = np.r_[mount.asset.parents, anchor, rider.asset.parents[1:] + mount.asset.J]
        names = [f"mount_{n}" for n in mount.asset.joint_names] + [
            f"rider_{n}" for n in rider.asset.joint_names]
        joints = np.vstack((mount.joints, rider.joints))
        yield rider.index, joints, parents, names, (mount, rider)
