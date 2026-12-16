"""Contact-based attachment of disconnected parts around articulated joints."""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..skeleton.geometry import nearest_bones, norm, unit
from . import kernels
from .binding import _terminal_chains, _vertex_area


def _edge_keys(faces, count):
    other = faces[:, [1, 2, 0]]
    return np.minimum(faces, other).astype(np.int64) * count + np.maximum(faces, other)


def _joint_shells(mesh, components, joints, check):
    """Find compact, separate solids centered on joint pivots."""
    labels, size = components.labels, components.size
    faces = np.bincount(components.parts, minlength=len(size))
    solid = (size >= 4) & (faces >= 2 * size - 4) & (components.area > 0)
    if solid.sum() < 2:
        return
    mass = _vertex_area(mesh)
    centers = np.column_stack([np.bincount(labels, weights=mass * x) for x in mesh.vertices.T])
    centers /= np.where(components.area > 0, components.area, 1)[:, None]
    radius = np.zeros(len(size))
    for start in range(0, len(labels), 32768):
        check()
        rows = slice(start, start + 32768)
        np.maximum.at(radius, labels[rows], norm(mesh.vertices[rows] - centers[labels[rows]]))
    # Reject slender pieces whose centers happen to be close to a pivot.
    parts = np.flatnonzero(solid & (components.area >= 2 * radius**2))
    if len(parts) < 2:
        return
    gap, idx = cKDTree(centers[parts]).query(joints)
    match = parts[idx]
    match[gap > radius[match] / 3] = -1
    candidates = np.unique(match[match >= 0])
    if len(candidates) < 2:
        return
    # Face counts alone can accept open or non-manifold meshes. Only
    # inspect edges of parts that actually matched a pivot.
    check()
    tri = mesh.faces[np.isin(components.parts, candidates)]
    keys = _edge_keys(tri, len(labels)).ravel()
    grouped = kernels.group_rows(keys[:, None])
    if grouped is None:
        edges, incidence = np.unique(keys, return_counts=True)
    else:
        _, incidence, first, _ = grouped
        edges = keys[first]
    invalid = labels[edges[incidence != 2] // len(labels)]
    match[np.isin(match, invalid)] = -1
    return match, centers, radius, mass


def _contacts(mesh, components, gap, check):
    """A sparse graph of the shortest surface gaps between mesh islands."""
    x, faces = mesh.vertices, mesh.faces
    labels, count = components.labels, len(components.size)
    # Sample edge and face interiors as well as vertices. Nearby parts
    # need not share a vertex, a material or the same tessellation.
    edges = np.unique(_edge_keys(faces, len(x)))
    i, j = np.divmod(edges, len(x))
    samples = np.vstack([x, (x[i] + x[j]) / 2, x[faces].mean(1)])
    parts = np.r_[labels, labels[i], components.parts]
    check()
    tree = cKDTree(samples)
    pairs, costs = [], []
    for start in range(0, len(samples), 8192):
        check()
        block = slice(start, start + 8192)
        # Retain at most one cross-part contact per sample.
        dist, idx = tree.query(samples[block], k=8, distance_upper_bound=gap)
        idx[~np.isfinite(dist)] = 0
        dist[parts[idx] == parts[block, None]] = np.inf
        row = np.flatnonzero(np.isfinite(dist.min(1)))
        col = dist[row].argmin(1)
        u, v = parts[start + row], parts[idx[row, col]]
        pairs.append(np.minimum(u, v).astype(np.int64) * count + np.maximum(u, v))
        costs.append(dist[row, col])
    keys, inverse = np.unique(np.concatenate(pairs), return_inverse=True)
    cost = np.full(len(keys), np.inf)
    np.minimum.at(cost, inverse, np.concatenate(costs))
    return coo_matrix((cost, np.divmod(keys, count)), shape=(count, count))


def _pairs(parents, joints, chain, degree, match, centers, radius):
    roots = (parents >= 0) & (degree == 1) & (degree[parents] > 1) & (match >= 0)
    for root in np.flatnonzero(roots):
        # Coincident helpers share a pivot. Use the first actual segment
        # between two separate housings, even if it ends at another fork.
        a = match[root]
        steps = np.flatnonzero((chain == root) & (match != a))
        if not len(steps):
            continue
        end = steps[0]
        b = match[end]
        if b < 0 or norm(joints[root] - joints[parents[root]]) < 2 * radius[a]:
            continue
        if norm(centers[b] - centers[a]) >= max(radius[a], radius[b]):
            yield root, end


def _eligible_parts(mesh, components, parents, joints, owners, heat, mass, root, end, check):
    fork = parents[root]
    labels, n = components.labels, len(components.size)
    # The same parent owns every outgoing connector. A nearby sibling
    # must not be pulled into this assembly just because their IDs agree.
    children = np.flatnonzero(parents == fork)
    star = joints[np.r_[fork, children[children != root], root]]
    links = np.r_[-1, np.zeros(len(children), int)]
    branch = np.zeros(len(parents), bool)
    joint = end
    while joint != fork:
        branch[joint] = True
        joint = parents[joint]
    local = branch[owners]
    connector = np.flatnonzero(owners == fork)
    if len(connector):
        _, edge = nearest_bones(mesh.vertices[connector], star, links, check)
        local[connector] = edge == len(star) - 1
    eligible = (components.area > 0) & ~components.independent
    # Surface area votes tolerate a few occluded corners that happen
    # to be closer to another chain. Visible foreign support is a veto.
    votes = np.bincount(labels, weights=mass * local, minlength=n)
    eligible &= votes > components.area / 2
    eligible[labels[(heat > 0) & ~local]] = False
    return eligible


def _claims(components, joints, owners, heat, graph, shells, pair, eligible, check):
    match, centers, radius = shells
    fork, root, end = pair
    a, b = match[root], match[end]
    labels, n = components.labels, len(components.size)
    # Anchor the stationary side with visible pieces on the incoming edge.
    # An exposed cap beyond the pivot can see the parent through the joint.
    limit = max(radius[a], radius[b])
    active = heat > 0
    visible = np.bincount(labels[active], minlength=n) > 0
    offset = centers - centers[a]
    incoming = offset @ unit(joints[fork] - centers[a])
    outgoing = offset @ unit(centers[b] - centers[a])
    # Compare projections from the same origin. If both closest points
    # are the pivot, let contact decide instead of breaking a distance tie.
    large = radius > limit
    base = (visible | large) & (incoming > outgoing.clip(min=0))
    base[labels[active & (owners != fork)]] = False
    # Preserve existing blends on surfaces spanning multiple housings.
    eligible &= ~(large & visible & ~base)
    base[[a, b]] = False
    # Limit individual jumps as well as the accumulated gap. A small
    # per-contact cost prevents arbitrarily long chains of touching parts.
    gap = limit / 4
    keep = eligible[graph.row] & eligible[graph.col] & (graph.data < gap)
    graph = csr_matrix((graph.data[keep] + gap / 10, (graph.row[keep], graph.col[keep])),
                       shape=graph.shape)
    check()
    reach, _, pivot = dijkstra(graph, directed=False, indices=[a, b], min_only=True,
                               return_predecessors=True, limit=limit)
    take = eligible & np.isfinite(reach)
    # Flood from the solved sides of the articulation. Use the closest
    # housing by contact distance to distinguish the two moving joints.
    anchored = base | visible
    anchored[[a, b]] = True
    _, _, source = dijkstra(graph, directed=False, indices=np.flatnonzero(anchored & take),
                            min_only=True, return_predecessors=True, limit=limit)
    moving = take.copy()
    moving[take] = ~base[source[take]]
    target = np.full(n, -1, np.int32)
    target[take] = fork
    target[moving & (pivot == a)] = root
    target[moving & (pivot == b)] = end
    return target


def assembly_sources(mesh, components, parents, joints, owners, heat, check):
    """Constrain existing heat owners and return fixed attachments for unheated parts."""
    joints = joints.astype(float)
    degree = np.bincount(parents[1:], minlength=len(parents))
    if not (degree > 1).any():
        return
    geometry = _joint_shells(mesh, components, joints, check)
    if geometry is None:
        return
    match, centers, radius, mass = geometry
    shells = match, centers, radius
    chain, _ = _terminal_chains(parents, degree)
    pairs = list(_pairs(parents, joints, chain, degree, *shells))
    if not pairs:
        return
    gap = max(radius[match[joint]] for pair in pairs for joint in pair) / 4
    graph = _contacts(mesh, components, gap, check)
    labels = components.labels
    target = np.full(len(components.size), -1, np.int32)
    for root, end in pairs:
        check()
        eligible = _eligible_parts(mesh, components, parents, joints, owners, heat, mass, root, end, check)
        if not (eligible[match[root]] and eligible[match[end]]):
            continue
        pair = parents[root], root, end
        claim = _claims(components, joints, owners, heat, graph, shells, pair, eligible, check)
        take = claim >= 0
        # Conflicting claims from different articulations are left to transfer.
        target[take] = np.where(target[take] == -1, claim[take], -2)

    # The pivot housing follows the first joint even when a coincident
    # helper owns the outgoing segment. Preserve all other local sources
    # so the diffusion solve can blend them across the articulation.
    attachment = target[labels]
    for root, end in pairs:
        check()
        at_pivot = attachment == root
        owners[at_pivot & ((owners == parents[root]) | (owners == parents[end]))] = root
        owners[(attachment == end) & (owners == parents[root])] = parents[end]

    # Do not invent visibility for hidden parts. They have one contact
    # attachment and need neither a solve nor another projection.
    hidden = np.bincount(labels[heat > 0], minlength=len(target)) == 0
    fixed = (target >= 0) & hidden
    components.independent |= fixed | ((target >= 0) & components.sheets)
    return np.where(fixed, target, -1)
