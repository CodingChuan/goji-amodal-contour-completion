"""Separate a thin attachment after recovering an opposite visible fragment."""

import numpy as np
from scipy import ndimage

from stereo_goji.natural_goji_target_attachment import prune_upper_attachment


def separate_target_core(original, joined):
    primary = original & joined
    fragment = joined & ~original
    if not primary.any() or not fragment.any():
        return joined, 0
    depth = ndimage.distance_transform_edt(primary)
    radius = .20 * depth.max()
    labels, count = ndimage.label(depth >= radius)
    if count <= 1:
        return prune_upper_attachment(original, joined)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = int(sizes.argmax())
    center = np.argwhere(labels==main).mean(axis=0)
    axis = np.argwhere(fragment).mean(axis=0) - center
    if np.linalg.norm(axis) <= radius:
        return joined, 0
    axis /= np.linalg.norm(axis)
    front = np.min((np.argwhere(labels==main)-center) @ axis)
    foreign = []
    for label in range(1,count+1):
        core = labels==label
        if depth[core].max() > .33 * depth.max() or label == main:
            continue
        position = (np.argwhere(core)-center) @ axis
        if position.max() < front:
            foreign.append(label)
    if not foreign:
        return prune_upper_attachment(original, joined)
    indices = ndimage.distance_transform_edt(labels==0, return_distances=False, return_indices=True)
    rejected = primary & np.isin(labels[tuple(indices)],foreign)
    result = joined & ~rejected
    if ndimage.label(result)[1] != ndimage.label(joined)[1]:
        return prune_upper_attachment(original, joined)
    return result, int(rejected.sum())
