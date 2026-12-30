"""Limit distal shape anchors to the strong red core of a leaf-separated tip."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_leaf_split_recovery import _hull
from stereo_goji.natural_goji_distal_lobe import fit_tip_curve, visible_distal_lobe
from stereo_goji.natural_goji_leaf_rim_repair import _source_masks
from stereo_goji.natural_goji_rgb_edge_anchors import _leaf_crossing

NEIGHBORS = np.ones((3, 3), dtype=bool)


def supported_tip(strong_red, proposed_tip):
    """Retain one clear source core and at most its immediate color transition."""
    labels, count = ndimage.label(strong_red & proposed_tip, structure=NEIGHBORS)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    largest = int(sizes.argmax())
    if sizes[largest] < 18:
        return None
    core = labels == largest
    return proposed_tip & ndimage.binary_dilation(core, structure=NEIGHBORS, iterations=2)


def refit_visible_tip(rgb, base, fallback, roi, *, aspect):
    """Refit only when supported tip tissue bounds both shape and leaf crossing."""
    candidates, observed = visible_distal_lobe(rgb, base, roi)
    if candidates is None:
        return fallback, observed
    old_body, old_tip, _, _, _ = candidates
    strong, leaf = _source_masks(rgb, base, roi)
    tip = supported_tip(strong, old_tip)
    if tip is None:
        return fallback, {'reason': 'no_strong_distal_core'}
    body = old_body & ndimage.binary_dilation(old_body & strong, structure=NEIGHBORS, iterations=2)
    if body.sum() < 50:
        return fallback, {'reason': 'no_strong_body_core'}
    distance, nearest = ndimage.distance_transform_edt(~body, return_indices=True)
    leaf &= ~(body | tip)
    gap = _hull(body | tip) & ~(body | tip)
    labels, _ = ndimage.label(gap & leaf, structure=NEIGHBORS)
    contacts = np.intersect1d(labels[ndimage.binary_dilation(body, structure=NEIGHBORS, iterations=2)],
                             labels[ndimage.binary_dilation(tip, structure=NEIGHBORS, iterations=2)])
    bridge = np.isin(labels, contacts[contacts > 0])
    if bridge.sum() < .34 * gap.sum() or _leaf_crossing(tip, distance, nearest, leaf) < .55:
        return fallback, {'reason': 'strong_core_not_connected_by_leaf'}
    fitted = fit_tip_curve(body, tip, base, leaf, aspect)
    if fitted is None:
        return fallback, {'reason': 'strong_core_curve_failed'}
    mask, details = fitted

    # Regions with no current red edge can grow only through foliage or a
    # short transition around confirmed tissue. Fruit-tip evidence bounds y.
    y, x = np.indices(base.shape)
    x0, y0, x1, y1 = map(int, roi)
    width = float(np.ptp(x[body | tip]))
    far_tip = y > y[tip].max() + max(3., .10 * width)
    outside = (x < x0 - 2) | (x >= x1 + 2) | (y < y0 - 2) | (y >= y1 + 2)
    near = ndimage.binary_dilation(body | tip, structure=NEIGHBORS, iterations=3)
    new = mask & ~base
    unsupported = new & ~ndimage.binary_dilation(leaf | near, iterations=2)
    core = ndimage.binary_erosion(base & strong, iterations=2)
    if (np.count_nonzero(mask & far_tip) > .015 * mask.sum()
            or np.count_nonzero(mask & outside) > .01 * mask.sum()
            or np.count_nonzero(core & ~mask) > .03 * core.sum()
            or np.count_nonzero(tip & mask) < .9 * tip.sum()
            or np.count_nonzero(unsupported) > .06 * mask.sum()
            or np.count_nonzero(new & strong & ~near) > .02 * mask.sum()
            or ndimage.label(mask)[1] != 1 or not np.array_equal(mask, ndimage.binary_fill_holes(mask))):
        return fallback, {'reason': 'strong_core_geometry_guard',
                          'far_tip': int((mask & far_tip).sum()), 'out': int((mask & outside).sum()),
                          'lost_core': int((core & ~mask).sum()), 'unsupported': int(unsupported.sum()),
                          'distal_core': int(tip.sum())}
    return mask, {'reason': 'strong_core_recovered', 'distal_core': int(tip.sum()), 'fit': details}
