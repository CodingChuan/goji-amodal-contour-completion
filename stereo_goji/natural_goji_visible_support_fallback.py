"""Offer a closed alternative when the local contour omits associated fruit."""

import numpy as np
from scipy import ndimage

from stereo_goji.natural_goji_leaf_rim_repair import _source_masks


def _unsupported_axial_extension(current, observed, ellipse):
    points = np.argwhere(current).astype(float)
    _, axes = np.linalg.eigh(np.cov(points.T))
    width = np.ptp(points @ axes[:, 0])
    axis = axes[:, 1]
    supported = np.argwhere(current | observed) @ axis
    fitted = np.argwhere(ellipse) @ axis
    extension = max(supported.min() - fitted.min(), fitted.max() - supported.max())
    return extension > max(3., .10 * width) + np.sqrt(2)


def select_visible_support(rgb, associated, current, ellipse, roi):
    """Require visible evidence for replacement and check where new area lands."""
    if ellipse is None or not current.any():
        return current, {'reason': 'missing_closed_candidate'}
    source = _source_masks(rgb, current, roi)
    if source is None:
        return current, {'reason': 'no_visible_color_reference'}
    red, leaf = source
    core = ndimage.binary_erosion(associated & red)
    missing = int(np.count_nonzero(core & ~current))
    if missing < 18 or (core & ~ellipse).any():
        return current, {'reason': 'no_missing_associated_core', 'missing': missing}
    if _unsupported_axial_extension(current, associated & red, ellipse):
        return current, {'reason': 'unsupported_axial_extension', 'missing': missing}
    added = ellipse & ~current
    close = ndimage.binary_dilation(associated, iterations=2)
    unexplained = ellipse & ~ndimage.binary_dilation(red | leaf, iterations=2)
    foreign_red = added & red & ~close
    components, _ = ndimage.label(red, structure=np.ones((3, 3), dtype=bool))
    attached = np.unique(components[associated & red])
    separate = red & ~np.isin(components, attached)
    competing_core = ndimage.binary_erosion(separate) & added
    background = int(np.count_nonzero(unexplained & added))
    if (competing_core.any() or (foreign_red.sum() > .02 * current.sum())
            or (background > .15 * added.sum())
            or (unexplained.sum() > .05 * ellipse.sum())
            or ((ellipse ^ current).sum() > .38 * max(ellipse.sum(), current.sum()))
            or ndimage.label(ellipse)[1] != 1
            or not np.array_equal(ellipse, ndimage.binary_fill_holes(ellipse))):
        return current, {'reason': 'replacement_exceeds_source_evidence',
                         'missing': missing, 'background': background,
                         'foreign_red': int(foreign_red.sum())}
    return ellipse, {'reason': 'associated_core_recovered', 'recovered': missing,
                     'changed': int((ellipse ^ current).sum())}
