"""Restore visible red evidence around the already associated fruit."""

import numpy as np
from scipy import ndimage

from stereo_goji.goji_visible_enclosing_ellipse import enclosing_ellipse
from stereo_goji.natural_goji_leaf_rim_repair import _source_masks
from stereo_goji.natural_goji_visible_support_fallback import select_visible_support


def expand_visible_evidence(rgb, associated, current, roi):
    """Grow established fruit components through source-red interior pixels."""
    source = _source_masks(rgb, current, roi)
    if source is None or not associated.any() or np.count_nonzero(current) < 40:
        return associated
    red, _ = source
    interior = ndimage.binary_erosion(red)
    labels, count = ndimage.label(interior)
    seeds = np.bincount(labels[interior & associated], minlength=count+1)
    chosen = seeds >= 18
    chosen[0] = False
    seed = chosen[labels] & associated
    if not seed.any():
        return associated
    points = np.argwhere(current).astype(float)
    _, axes = np.linalg.eigh(np.cov(points.T))
    width = np.ptp(points @ axes[:, 0])
    radius = max(3., .22 * width)
    close = ndimage.distance_transform_edt(~seed) <= radius
    reached = ndimage.binary_dilation(seed, structure=np.ones((3, 3), dtype=bool),
                                      iterations=int(np.ceil(radius)), mask=interior & close)
    addition = reached & ~associated
    if np.count_nonzero(addition & ~current) < 18:
        return associated
    return associated | (ndimage.binary_dilation(addition) & red & close)


def refit_connected_visible(rgb, associated, current, roi):
    """Run the established contour guards using additional visible evidence."""
    expanded = expand_visible_evidence(rgb, associated, current, roi)
    if expanded is associated:
        return current, {'reason': 'no_missing_connected_source'}
    ellipse, _ = enclosing_ellipse(expanded)
    return select_visible_support(rgb, expanded, current, ellipse, roi)
