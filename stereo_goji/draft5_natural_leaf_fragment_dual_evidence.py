"""Preserve an observed red fragment when both ends share leaf evidence."""

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_leaf_split_recovery import _hull, recover_leaf_split_fruit
from stereo_goji.draft5_natural_leaf_fragment import associate_visible_fragments


def associate_with_dual_evidence(rgb, raw, leaf_probability, existing=None):
    association = recover_leaf_split_fruit(rgb, raw) if existing is None else existing
    seen = associate_visible_fragments(rgb, raw, leaf_probability, association)
    if ndimage.label(seen)[1] != 1 or association.status == 'ambiguous_fragment':
        return seen

    points = np.argwhere(seen).astype(float)
    points -= points.mean(axis=0)
    values, axes = np.linalg.eigh(points.T @ points)
    if values[0] <= 1e-8:
        return seen
    width = float(np.diff(np.percentile(points @ axes[:, 0], [5, 95]))[0])

    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    fruit_red = (red - green >= 18) & (red - blue >= 10)
    olive = (2 * green > red + blue) & (green - blue >= 8) & ~fruit_red
    learned_leaf = leaf_probability >= 0.50
    raw_labels, _ = ndimage.label(raw)
    seen_contact = ndimage.binary_dilation(seen)
    to_seen = ndimage.distance_transform_edt(~seen)
    candidates = []
    for record in association.candidates:
        part = raw_labels == record['component']
        if np.any(seen & part) or to_seen[part].min() > 0.65 * width or fruit_red[part].mean() <= 0.50:
            continue
        path, _ = ndimage.label((learned_leaf | olive) & ~raw & _hull(seen | part))
        a = np.unique(path[seen_contact])
        b = np.unique(path[ndimage.binary_dilation(part)])
        to_part = ndimage.distance_transform_edt(~part)
        for index in np.intersect1d(a[a != 0], b[b != 0]):
            evidence = (path == index) & learned_leaf
            if np.any(evidence & (to_seen <= 3)) and np.any(evidence & (to_part <= 3)):
                candidates.append(part)
                break
    return seen | candidates[0] if len(candidates) == 1 else seen
