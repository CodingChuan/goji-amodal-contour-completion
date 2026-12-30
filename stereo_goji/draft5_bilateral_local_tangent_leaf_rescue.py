"""Complete a short leaf-interrupted fruit edge from its two visible tangents."""

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicHermiteSpline


def _edge_sections(signed_distance, rows, columns, across):
    values = ndimage.map_coordinates(signed_distance, (rows, columns), order=1, mode='constant', cval=-1)
    positive = values > 0
    available = positive.any(axis=1)
    first = positive.argmax(axis=1)
    last = positive.shape[1] - 1 - positive[:, ::-1].argmax(axis=1)
    available &= (first > 0) & (last < len(across) - 1)
    index = np.flatnonzero(available)
    edges = np.full((2, len(rows)), np.nan)
    for i, (outer, inner) in enumerate(((first - 1, first), (last + 1, last))):
        a, b = outer[index], inner[index]
        y_a, y_b = values[index, a], values[index, b]
        edges[i, index] = across[a] - y_a * (across[b] - across[a]) / (y_b - y_a)
    return edges


def _supported_arcs(along, edge, touches, flank, width, outward):
    labels, count = ndimage.label(touches)
    window = max(5, round(flank / 0.5))
    for segment in range(1, count + 1):
        ids = np.flatnonzero(labels == segment)
        start, end = int(ids[0]), int(ids[-1]) + 1
        if start < window or end + window > len(along):
            continue
        if along[end] - along[start - 1] > 0.55 * (along[-1] - along[0]):
            continue
        before = slice(start - window, start)
        after = slice(end, end + window)
        if touches[before].any() or touches[after].any():
            continue
        if not np.isfinite(edge[before]).all() or not np.isfinite(edge[after]).all():
            continue
        ends = [along[start - 1], along[end]]
        left, right = (np.polyfit(along[flank_slice], edge[flank_slice], 1) for flank_slice in (before, after))
        curve = CubicHermiteSpline(ends, [np.polyval(left, ends[0]), np.polyval(right, ends[1])],
                                   [left[0], right[0]], extrapolate=False)
        depth = outward * (curve(along[ids]) - edge[ids])
        if np.median(depth) >= 1.5 and depth.max() <= 0.30 * width:
            yield curve


def complete_side_arcs(seen, leaf):
    """Add leaf-supported, four-connected pixels to either fruit side.

    The inputs are registered binary masks. The leaf mask can come from a
    predictor or from the location of a synthetic occluder in a controlled test.
    """
    return _complete_side_arcs(seen, leaf, _supported_arcs)


def _complete_side_arcs(seen, leaf, arc_fitter):
    seen = np.asarray(seen, dtype=bool)
    leaf = np.asarray(leaf, dtype=bool)
    if seen.ndim != 2 or seen.shape != leaf.shape:
        raise ValueError('expected registered two-dimensional masks')
    leaf = leaf & ~seen
    if not leaf.any() or ndimage.label(seen)[1] != 1:
        return seen.copy()

    points = np.argwhere(seen).astype(float)
    center = points.mean(axis=0)
    points -= center
    values, axes = np.linalg.eigh(points.T @ points)
    if values[0] <= 1e-8:
        return seen.copy()
    axial = axes[:, 1]
    if axial[0] < 0:
        axial = -axial
    lateral = np.array([-axial[1], axial[0]])
    s, t = points @ axial, points @ lateral
    width = float(np.diff(np.percentile(t, [5, 95]))[0])
    along = np.arange(np.ceil(2 * s.min()) / 2, s.max() + 1e-9, 0.5)
    across = np.arange(np.floor(t.min()) - 2, np.ceil(t.max()) + 2.5, 0.5)
    sample = center[:, None, None] + axial[:, None, None] * along[:, None] + lateral[:, None, None] * across
    signed = ndimage.distance_transform_edt(seen) - ndimage.distance_transform_edt(~seen)
    edges = _edge_sections(signed, *sample, across)
    distance = ndimage.distance_transform_edt(~leaf)
    candidate_points = np.argwhere(leaf).astype(float) - center
    u, v = candidate_points @ axial, candidate_points @ lateral
    added = np.zeros(len(candidate_points), dtype=bool)
    for edge, outward in zip(edges, (-1, 1)):
        valid = np.flatnonzero(np.isfinite(edge))
        at_edge = center[:, None] + axial[:, None] * along[valid] + lateral[:, None] * edge[valid]
        touches = np.zeros(len(along), dtype=bool)
        touches[valid] = ndimage.map_coordinates(distance, at_edge, order=1, mode='constant', cval=10) <= 1.5
        for curve in arc_fitter(along, edge, touches, 0.14 * width, width, outward):
            lower, upper = curve.x
            chosen = (u >= lower) & (u <= upper)
            boundary = curve(u[chosen])
            # Reject pixels beyond the new arc and pixels on the opposite side.
            original = np.interp(u[chosen], along[valid], edge[valid])
            added[chosen] |= (outward * (v[chosen] - boundary) <= 0) & (outward * (v[chosen] - original) >= -0.75)
    result = seen.copy()
    result[leaf] = added
    labels, _ = ndimage.label(result)
    result = labels == labels[seen][0]
    if np.count_nonzero(result & ~seen) > 0.20 * result.sum():
        return seen.copy()
    return result
