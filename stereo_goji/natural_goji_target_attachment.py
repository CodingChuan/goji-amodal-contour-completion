"""Remove a thin axial attachment from a newly recovered two-part fruit."""

import numpy as np
from scipy import ndimage


def prune_upper_attachment(original, joined):
    """A recovered lower part establishes the direction of the main fruit axis."""
    primary = original & joined
    fragment = joined & ~original
    if not primary.any() or not fragment.any():
        return joined, 0
    depth = ndimage.distance_transform_edt(primary)
    radius = .30 * depth.max()
    labels, _ = ndimage.label(depth >= radius)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    core = np.argwhere(labels == sizes.argmax())
    center = core.mean(axis=0)
    axis = np.argwhere(fragment).mean(axis=0) - center
    if np.linalg.norm(axis) <= radius:
        return joined, 0
    axis /= np.linalg.norm(axis)
    core_start = np.min((core-center) @ axis)
    pixels = np.argwhere(primary)
    along = (pixels-center) @ axis
    if along.min() >= core_start - 2.5*radius:
        return joined, 0
    # Retain the shoulder between the center of the core and its natural edge.
    cut = pixels[along < core_start - radius]
    result = joined.copy()
    result[tuple(cut.T)] = False
    if ndimage.label(result)[1] != ndimage.label(joined)[1]:
        return joined, 0
    return result, len(cut)
