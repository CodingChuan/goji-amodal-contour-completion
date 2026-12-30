"""Build a side-repair cubic only where the visible edge shows an inward cut."""

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_local_smooth_arc import _bezier
from stereo_goji.draft5_bilateral_local_tangent_leaf_rescue import _complete_side_arcs


class _Curve:
    def __init__(self, points, start, end):
        self.points = points
        self.x = (start, end)

    def __call__(self, along):
        return np.interp(along, self.points[:, 0], self.points[:, 1])


def bounded_arcs(along, edge, touches, flank, width, outward):
    """Yield supported cubic graphs over locally interrupted side edges."""
    labels, count = ndimage.label(touches)
    window = max(5, round(flank / 0.5))
    for segment in range(1, count + 1):
        ids = np.flatnonzero(labels == segment)
        start, end = int(ids[0]), int(ids[-1]) + 1
        if end - start < window or start < window or end + window > len(along):
            continue
        before = slice(start - window, start)
        after = slice(end, end + window)
        if touches[before].any() or touches[after].any():
            continue
        sections = before, slice(start, start + window), slice(end - window, end), after
        if not all(np.isfinite(edge[section]).all() for section in sections):
            continue
        incoming, inside_start, inside_end, outgoing = (
            np.polyfit(along[section], edge[section], 1) for section in sections
        )
        drop_at_start = outward * (incoming[0] - inside_start[0])
        rise_at_end = outward * (outgoing[0] - inside_end[0])
        if flank * max(drop_at_start, rise_at_end) < 1.5:
            continue

        low, high = along[start - 1], along[end]
        first = np.array([low, np.polyval(incoming, low)])
        last = np.array([high, np.polyval(outgoing, high)])
        handle = min(flank, (high - low) / 3)
        start_tangent = np.array([1, incoming[0]]) / np.hypot(1, incoming[0])
        end_tangent = np.array([1, outgoing[0]]) / np.hypot(1, outgoing[0])
        points = _bezier(np.stack((first, first + handle * start_tangent, last - handle * end_tangent, last)), 257)
        curve = _Curve(points, low, high)
        depth = outward * (curve(along[ids]) - edge[ids])
        if np.median(depth) >= 1.5 and depth.max() <= 0.30 * width:
            yield curve


def complete_side_arcs(seen, leaf):
    """Complete either side using bounded cubic handles and inward edge evidence."""
    return _complete_side_arcs(seen, leaf, bounded_arcs)
