"""Smooth an accepted leaf bridge while preserving the observed fruit."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_automatic_contour import complete_fruit_contour
from stereo_goji.draft5_leaf_split_recovery import _hull
from stereo_goji.draft5_shoulder_tangent_cap import reconstruct_shoulder_cap


@dataclass(frozen=True)
class LeafFinish:
    silhouette: np.ndarray
    seam_additions: np.ndarray
    cap_additions: np.ndarray


def finish_leaf_split(visible, bridge):
    original = visible | bridge
    empty = np.zeros_like(original)
    if not bridge.any() or ndimage.label(original)[1] != 1:
        raise ValueError('an accepted connected bridge is required')
    envelope = _hull(visible)
    closed = complete_fruit_contour(original.astype(np.uint8)*255).silhouette
    components, _ = ndimage.label(closed & envelope & ~original)
    touches = np.unique(components[ndimage.binary_dilation(bridge)])
    seam = np.isin(components, touches[touches != 0])
    combined = original | seam
    try:
        cap = reconstruct_shoulder_cap(combined.astype(np.uint8)*255).added & envelope
    except ValueError:
        cap = empty
    result = combined | cap
    if ndimage.label(result)[1] != 1 or (result & ~visible).sum()/result.sum() > 0.25:
        return LeafFinish(original, empty, empty)
    return LeafFinish(result, seam, cap)
