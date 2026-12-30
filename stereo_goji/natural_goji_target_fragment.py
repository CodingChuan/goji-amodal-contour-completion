"""Associate a target fragment when RGB shows a continuous intervening leaf."""

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_leaf_split_recovery import _hull


def _trim_thin_branches(primary):
    depth = ndimage.distance_transform_edt(primary)
    core, count = ndimage.label(depth >= 0.30 * depth.max())
    if count <= 1:
        return primary
    sizes = np.bincount(core.ravel())
    sizes[0] = 0
    chosen = int(sizes.argmax())
    owners = ndimage.distance_transform_edt(core == 0, return_distances=False, return_indices=True)
    return primary & (core[tuple(owners)] == chosen)


def associate_across_rgb_leaf(rgb, raw, seen, roi_xyxy):
    """Keep existing association unless a unique visible part shares a leaf corridor."""
    if ndimage.label(seen)[1] != 1:
        return seen, None
    labels, count = ndimage.label(raw)
    if count <= 1:
        return seen, None
    primary = _trim_thin_branches(seen)
    pixels = np.argwhere(primary).astype(float)
    if len(pixels) < 3:
        return seen, None
    centered = pixels - pixels.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    if values[0] <= 0:
        return seen, None
    width = float(np.ptp(np.percentile(centered @ vectors[:, 0], [5, 95])))
    l, t, r, b = roi_xyxy
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    fruit = (red - green >= 18) & (red - blue >= 10)
    olive = (2 * green > red + blue) & (green - blue >= 8) & ~fruit
    distance = ndimage.distance_transform_edt(~primary)
    possible = []
    for index in np.unique(labels[raw & ~seen]):
        part = labels == index
        area = np.count_nonzero(part)
        if area < .06 * len(pixels) or distance[part].min() > width or fruit[part].mean() <= .5:
            continue
        if part[t:b, l:r].sum() <= .5 * area:
            continue
        joined = primary | part
        gap = _hull(joined) & ~raw
        if not gap.any() or gap.sum() >= joined.sum():
            continue
        path, _ = ndimage.label(olive & gap)
        other_distance = ndimage.distance_transform_edt(~part)
        contacts = np.intersect1d(path[distance <= 2], path[other_distance <= 2])
        shared = np.isin(path, contacts[contacts > 0])
        if shared.sum() <= .5 * gap.sum():
            continue
        possible.append((joined, {'route': 'rgb_leaf_corridor', 'fragment_pixels': int(area),
                                   'trimmed_primary_pixels': int((seen & ~primary).sum()),
                                   'corridor_pixels': int(shared.sum())}))
    if len(possible) != 1:
        return seen, None
    return possible[0]
