"""Protect each leaf-covered fruit flank independently."""

import numpy as np


def keep_nonleaf_seams(baseline, fitted, tracks):
    """Use the accepted fitted flank only when its seam is unlikely to be leaf."""
    nonleaf = {track['side_sign'] for track in tracks
               if np.median([row['gap_leaf_probability_mean'] for row in track['seed_rows']]) < .5}
    if len(nonleaf) != 1:
        return None
    if baseline.shape != fitted.shape or len(fitted) % 2:
        raise ValueError('both contours must share the paired flank grid')
    half = len(fitted) // 2 + 1
    keep = slice(0, half) if -1 in nonleaf else slice(half, None)
    updated = baseline.copy()
    updated[keep] = fitted[keep]
    return updated
