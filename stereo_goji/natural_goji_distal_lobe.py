"""Recover a visible distal fruit lobe separated from the main body by a leaf."""

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_leaf_split_recovery import _hull
from stereo_goji.natural_goji_convex_curve import fit_rounded_curve
from stereo_goji.natural_goji_shoulder_occlusion import rasterize
from stereo_goji.natural_goji_leaf_rim_repair import _source_masks
from stereo_goji.natural_goji_rgb_edge_anchors import _leaf_crossing

_NEIGHBORS = np.ones((3, 3), dtype=bool)


def visible_distal_lobe(rgb, current, roi):
    """Require a well-supported, unique second red lobe on the far side of foliage."""
    source = _source_masks(rgb, current, roi)
    if source is None:
        return None, {'reason': 'no_supported_primary'}
    strict, leaf = source
    x0, y0, x1, y1 = (int(value) for value in roi)
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    yy, xx = np.indices(current.shape)
    region = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    dark_red = (red >= 35) & (red - green >= 10) & (red >= 1.32 * green) & (red >= 1.16 * blue)
    ripe = (strict | dark_red) & region
    leaf &= ~ripe
    labels, count = ndimage.label(ripe, structure=_NEIGHBORS)
    deep = ndimage.binary_erosion(current, iterations=2)
    overlap = np.bincount(labels[deep], minlength=count + 1)
    overlap[0] = 0
    if not overlap.max():
        return None, {'reason': 'no_primary_component'}
    main = int(overlap.argmax())
    body = labels == main
    body_points = np.argwhere(body)
    center = body_points.mean(axis=0)
    observed_width = float(np.ptp(body_points[:, 1]))
    low = float(yy[current].max())
    height = float(np.ptp(yy[current]))
    distance, nearest = ndimage.distance_transform_edt(~body, return_indices=True)
    options = []
    for component in range(1, count + 1):
        if component == main:
            continue
        part = labels == component
        area = int(part.sum())
        if area < max(18, .015 * body.sum()) or (part & ~current).sum() < .65 * area:
            continue
        if yy[part].max() <= low + max(4, .06 * height) or np.median(yy[part]) < low - .15 * height:
            continue
        if abs(xx[part].mean() - .5 * (x0 + x1)) > .35 * (x1 - x0):
            continue
        if abs(xx[part].mean() - center[1]) > .85 * (x1 - x0) or distance[part].min() > 1.3 * observed_width:
            continue
        corridor = _hull(body | part) & ~(body | part)
        contact, _ = ndimage.label(corridor & leaf, structure=_NEIGHBORS)
        near_body = ndimage.binary_dilation(body, structure=_NEIGHBORS, iterations=2)
        near_part = ndimage.binary_dilation(part, structure=_NEIGHBORS, iterations=2)
        shared = np.intersect1d(contact[near_body], contact[near_part])
        bridge = np.isin(contact, shared[shared > 0])
        crossing = _leaf_crossing(part, distance, nearest, leaf)
        if bridge.sum() < .34 * corridor.sum() or crossing < .55:
            continue
        options.append((area, part, bridge, crossing))
    options.sort(key=lambda item: item[0], reverse=True)
    if not options or (len(options) > 1 and options[1][0] >= .40 * options[0][0]):
        return None, {'reason': 'no_unique_leaf_separated_tip', 'options': [row[0] for row in options]}
    area, part, bridge, crossing = options[0]
    return (body, part, leaf, ripe, bridge), {'tip_pixels': area, 'leaf_crossing': crossing}


def fit_tip_curve(body, tip, current, leaf, aspect):
    """Fit a convex boundary even when the visible tip is a narrow rim."""
    points = np.argwhere(body | tip)[:, ::-1].astype(float)
    center = points.mean(axis=0)
    _, basis = np.linalg.eigh(np.cov(points.T))
    projections = (points - center) @ basis
    left, right = projections.min(axis=0), projections.max(axis=0)
    center = center + basis @ (.5 * (left + right))
    axes = .5 * (right - left + 1.)
    axes[0] = max(axes[0], axes[1] / aspect)
    if min(axes) < 4:
        return None
    angle = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    ellipse = 1. / np.linalg.norm((direction @ basis) / axes, axis=1)
    radii = np.arange(int(np.hypot(*current.shape)))
    rays = center + direction[:, None, :] * radii[None, :, None]
    coordinates = rays[..., 1], rays[..., 0]

    def sample(mask):
        return ndimage.map_coordinates(mask, coordinates, order=0, mode='constant', cval=0)

    known = sample(body | tip)
    outside_leaf = sample(leaf)
    tip_rays = sample(tip)
    observed = np.where(known, radii, 0).max(axis=1)
    old_edge = np.where(sample(current), radii, 0).max(axis=1)
    index = np.arange(len(direction))
    clear = ~outside_leaf[index[:, None], np.minimum(observed[:, None] + np.arange(1, 4), len(radii) - 1)].any(axis=1)
    width = 2 * axes[0]
    trusted = (observed >= 3) & clear & (np.abs(observed + .5 - ellipse) <= .30 * width)
    near_tip = tip_rays[index, observed] & (direction[:, 1] > .25)
    if np.count_nonzero(trusted) < 20 or np.count_nonzero(near_tip) < 3:
        return None
    observations = trusted | near_tip
    target = np.where(observations, observed + .5, ellipse)
    previous = np.where((old_edge > 0) & (abs(old_edge - ellipse) < .10 * width), old_edge + .5, ellipse)
    protected = ndimage.binary_erosion(body) | tip
    curve = fit_rounded_curve(center, direction, ellipse, target, previous, observations, width,
                              protected=np.argwhere(protected)[:, ::-1])
    if curve is None or np.any(curve < 0) or np.any(curve >= np.array(current.shape[::-1])):
        return None
    mask = rasterize(current.shape, curve)
    extra = mask & ~current
    unsupported = extra & ~ndimage.binary_dilation(leaf | body | tip, iterations=2)
    if unsupported.sum() > .08 * mask.sum():
        return None
    return mask, dict(anchors=int(trusted.sum()), distal_anchors=int(near_tip.sum()),
                      unverified_addition_px=int(unsupported.sum()))


def complete_distal_lobe(rgb, current, roi, *, joint_fit, sparse_fit, aspect):
    """Fit a smooth contour from two directly observed regions."""
    source, evidence = visible_distal_lobe(rgb, current, roi)
    if source is None:
        return current, evidence
    body, part, leaf, ripe, bridge = source
    fitted = joint_fit(body, part, leaf)
    if fitted is None:
        fitted = sparse_fit(body, part, leaf, aspect)
    if fitted is None:
        fitted = fit_tip_curve(body, part, current, leaf, aspect)
    if fitted is None:
        return current, {**evidence, 'reason': 'no_stable_two_lobe_fit'}
    mask, geometry = fitted
    close = ndimage.binary_dilation(body | part, iterations=2)
    prior_core = ndimage.binary_erosion(current & ripe, iterations=2)
    old_area = int(current.sum())
    added = mask & ~current
    foreign = added & ripe & ~close
    x0, y0, x1, y1 = roi
    y, x = np.indices(current.shape)
    out_of_bounds = (x < x0 - 2) | (x >= x1 + 2) | (y < y0 - 2) | (y >= y1 + 2)
    if ((part & mask).sum() < .85 * part.sum()
            or (prior_core & ~mask).sum() > .03 * prior_core.sum()
            or added.sum() > .65 * mask.sum() or foreign.sum() > .02 * old_area
            or (mask & out_of_bounds).sum() > .01 * mask.sum()
            or ndimage.label(mask)[1] != 1 or not np.array_equal(mask, ndimage.binary_fill_holes(mask))):
        return current, {**evidence, 'reason': 'fit_exceeded_source_guards',
                         'part_coverage': float((part & mask).sum()/part.sum()),
                         'lost_core': int((prior_core & ~mask).sum()), 'foreign': int(foreign.sum()),
                         'added': int(added.sum()), 'out_of_bounds': int((mask & out_of_bounds).sum())}
    return mask, {**evidence, 'reason': 'distal_lobe_recovered', 'geometry': geometry}
