"""Account for a thin attachment lying beside the fruit's upper shoulder."""

import numpy as np
from scipy import ndimage

from stereo_goji.natural_goji_target_core import separate_target_core


def separate_target_core_lateral(original, joined):
    primary = original & joined
    fragment = joined & ~original
    if not primary.any() or not fragment.any():
        return joined, 0
    depth = ndimage.distance_transform_edt(primary)
    labels, count = ndimage.label(depth >= .20 * depth.max())
    if count <= 1:
        return separate_target_core(original, joined)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = int(sizes.argmax())
    core = np.argwhere(labels==main)
    center = core.mean(axis=0)
    axis = np.argwhere(fragment).mean(axis=0) - center
    if np.linalg.norm(axis) == 0:
        return separate_target_core(original, joined)
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1],axis[0]])
    lateral = (core-center) @ normal
    front = ((core-center) @ axis).min()
    foreign = []
    for index in range(1,count+1):
        if index == main:
            continue
        part = labels==index
        if depth[part].max() > .33 * depth.max():
            continue
        pixels = np.argwhere(part)-center
        along = pixels @ axis
        across = pixels @ normal
        beyond_shoulder = across.max() < lateral.min() or across.min() > lateral.max()
        if along.max() < front or (along.max()<0 and beyond_shoulder):
            foreign.append(index)
    if not foreign:
        return separate_target_core(original, joined)
    nearest = ndimage.distance_transform_edt(labels==0,return_indices=True,return_distances=False)
    rejected = primary & np.isin(labels[tuple(nearest)],foreign)
    result = joined & ~rejected
    if ndimage.label(result)[1] != ndimage.label(joined)[1]:
        return separate_target_core(original, joined)
    return result, int(rejected.sum())
