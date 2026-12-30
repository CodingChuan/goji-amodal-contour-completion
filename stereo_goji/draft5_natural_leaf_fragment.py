"""Associate a visible fragment across a detected natural leaf."""

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_leaf_split_recovery import _hull, recover_leaf_split_fruit


def associate_visible_fragments(rgb, raw, leaf_probability, existing=None):
    """Return existing observed fruit and a uniquely supported visible fragment."""
    association = recover_leaf_split_fruit(rgb, raw) if existing is None else existing
    seen = association.visible
    if not seen.any() or ndimage.label(seen)[1] != 1 or association.status == 'ambiguous_fragment':
        return seen.copy()

    raw_labels, _ = ndimage.label(raw)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    fruit_red = (red - green >= 18) & (red - blue >= 10)
    leaf = (leaf_probability >= 0.50) & ~raw
    accepted = []
    seen_contact = ndimage.binary_dilation(seen)
    for record in association.candidates:
        if record['status'] != 'insufficient_leaf_support':
            continue
        part = raw_labels == record['component']
        if fruit_red[part].mean() <= 0.50:
            continue
        path, _ = ndimage.label(leaf & _hull(seen | part))
        a = np.unique(path[seen_contact])
        b = np.unique(path[ndimage.binary_dilation(part)])
        if np.intersect1d(a[a != 0], b[b != 0]).size:
            accepted.append(part)
    if len(accepted) == 1:
        return seen | accepted[0]
    return seen.copy()
