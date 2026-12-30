"""Verify that a leaf-separated rim is a small shoulder of the target fruit."""

import numpy as np
from scipy import ndimage

from stereo_goji.natural_goji_leaf_rim_repair import _source_masks, repair_leaf_rim as propose_rim


def assess_shoulder(rgb, current, candidate, roi):
    """Check source components against the upper end and width of the target."""
    current = np.asarray(current, dtype=bool)
    yx = np.argwhere(current)
    if len(yx) < 40:
        return False, {'reason': 'no_body_frame'}
    xy = yx[:, ::-1].astype(float)
    center = xy.mean(axis=0)
    centered = xy - center
    values, axes = np.linalg.eigh(centered.T @ centered)
    axis = axes[:, 1].copy()
    if axis[1] < 0:
        axis *= -1
    if values[1] < 1.4 * values[0] or axis[1] < .5:
        return False, {'reason': 'no_stable_upright_axis'}
    normal = np.array([-axis[1], axis[0]])
    upper_length = -float(np.min(centered @ axis))
    width = float(np.ptp(centered @ normal))
    if width < 12 or upper_length < 10:
        return False, {'reason': 'small_body_frame'}

    x0, y0, x1, y1 = map(int, roi)
    masks = _source_masks(rgb, current, (x0-10, y0-10, x1+10, y1+10))
    if masks is None:
        return False, {'reason': 'no_ripe_body_core'}
    ripe, _ = masks
    supported = ripe & candidate & ~current
    labels, count = ndimage.label(ripe, structure=np.ones((3, 3), dtype=bool))
    added_counts = np.bincount(labels[supported], minlength=count + 1)
    component_ids = np.flatnonzero(added_counts[1:] >= 8) + 1
    if not len(component_ids):
        return False, {'reason': 'no_substantial_ripe_shoulder'}

    accepted = []
    for label in component_ids:
        component = labels == label
        added = supported & component
        offset = np.argwhere(added)[:, ::-1] - center
        top = float(np.median(offset @ axis) / upper_length)
        lateral = float(np.median(np.abs(offset @ normal)) / width)
        independent = int((component & current).sum()) < .05 * int(component.sum())
        area_fraction = float(component.sum() / len(xy))
        depth_fraction = float(ndimage.distance_transform_edt(component).max() / width)
        evidence = dict(pixels=int(added.sum()), axial_position=top, lateral_position=lateral,
                        independent=independent, area_fraction=area_fraction, depth_fraction=depth_fraction)
        if top > -.5 or lateral > .55:
            return False, {'reason': 'outside_upper_shoulder', 'component': evidence}
        if independent and (area_fraction > .04 or depth_fraction > .08):
            return False, {'reason': 'independent_red_body', 'component': evidence}
        accepted.append(evidence)
    if np.isin(labels[supported], component_ids).sum() < .90 * supported.sum():
        return False, {'reason': 'other_unresolved_red_components'}
    return True, {'reason': 'source_supported_upper_shoulder', 'components': accepted}


def repair_leaf_rim(rgb, current, roi):
    """Apply the rounded rim only when the proposed source tissue is the shoulder."""
    candidate, action = propose_rim(rgb, current, roi)
    if action['route'] != 'leaf_supported_rim':
        return current, action
    accepted, evidence = assess_shoulder(rgb, current, candidate, roi)
    if not accepted:
        return current, {'route': 'unchanged', 'ownership': evidence}
    return candidate, {**action, 'ownership': evidence}
