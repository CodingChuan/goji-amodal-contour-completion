"""Extend a local fruit boundary across foliage to directly visible fruit tissue."""

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_leaf_split_recovery import _hull
from stereo_goji.natural_goji_convex_curve import fit_rounded_curve
from stereo_goji.natural_goji_shoulder_occlusion import rasterize
from stereo_goji.natural_goji_rgb_edge_anchors import _leaf_color

_NEIGHBORS = np.ones((3, 3), dtype=bool)
_DIRECTIONS = 360


def _source_masks(rgb, current, roi):
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    chroma = red - np.maximum(green, blue)
    hue = (green - blue) / np.maximum(1, red - np.minimum(green, blue))
    depth = ndimage.distance_transform_edt(current)
    core = (depth >= .5 * depth.max()) & (chroma >= 18)
    if not core.any():
        return None
    ripe = (chroma >= max(18., .24 * np.median(chroma[core])))
    ripe &= hue <= np.quantile(hue[core], .90) + .14
    x0, y0, x1, y1 = map(int, roi)
    region = np.zeros_like(current)
    region[max(0, y0):y1, max(0, x0):x1] = True
    return ripe & region, _leaf_color(red, green, blue) & ~ripe


def _ray_geometry(current):
    points = np.argwhere(current)[:, ::-1]
    origin = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(points.T))
    width = float(np.ptp(points @ axes[:, 0]))
    angle = np.arange(_DIRECTIONS) * (2 * np.pi / _DIRECTIONS)
    directions = np.column_stack((np.cos(angle), np.sin(angle)))
    radii = np.arange(int(np.hypot(*current.shape)))
    xy = origin + directions[:, None, :] * radii[None, :, None]
    coordinates = xy[..., 1], xy[..., 0]
    old = np.max(np.where(_sample(current, coordinates), radii, 0), axis=1)
    return origin, width, radii, coordinates, old


def _sample(mask, coordinates):
    return ndimage.map_coordinates(mask, coordinates, order=0, mode='constant', cval=0)


def _crossings(ripe, leaf, radii, old, width):
    stops = np.zeros(len(old), dtype=int)
    for i, edge in enumerate(old):
        rim = np.flatnonzero(ripe[i] & (radii > edge) & (radii <= edge + .38 * width))
        inner = np.flatnonzero(ripe[i, :edge + 1])
        if not len(rim) or not len(inner):
            continue
        start = rim[0]
        breaks = np.flatnonzero(~ripe[i, start:])
        if not len(breaks):
            continue
        stop = start + breaks[0] - 1
        gap = leaf[i, inner[-1] + 1:start]
        if (stop - start >= 1 and stop >= edge + 2 and stop <= edge + .40 * width
                and 3 <= len(gap) <= .80 * width and gap.mean() >= .56
                and np.convolve(gap.astype(int), [1, 1, 1], mode='valid').max() == 3):
            stops[i] = stop
    return stops


def repair_leaf_rim(rgb, current, roi):
    """Conservatively add a supported rim while retaining the other contour sectors."""
    current = np.asarray(current, dtype=bool)
    fallback = {'route': 'unchanged'}
    if current.sum() < 40 or ndimage.label(current)[1] != 1:
        return current, fallback
    x0, y0, x1, y1 = map(int, roi)
    source = _source_masks(rgb, current, (x0-10, y0-10, x1+10, y1+10))
    if source is None:
        return current, fallback
    ripe, leaf = source
    origin, width, radii, coordinates, old = _ray_geometry(current)
    if width < 12 or old.min() < 4:
        return current, fallback
    stops = _crossings(_sample(ripe, coordinates), _sample(leaf, coordinates), radii, old, width)
    supported = stops > 0
    if supported.sum() < 4:
        return current, {**fallback, 'supported_rays': int(supported.sum())}

    # A ray must end on the same exterior RGB component as the rest of its arc.
    labels, _ = ndimage.label(ripe, structure=_NEIGHBORS)
    exterior_labels = _sample(labels, coordinates)[np.arange(_DIRECTIONS), stops]
    present, votes = np.unique(exterior_labels[supported], return_counts=True)
    candidate_ids = present[(present > 0) & (votes >= 4)]
    tight = np.zeros_like(current)
    tight[max(0, y0):y1, max(0, x0):x1] = True
    near = ndimage.distance_transform_edt(~current) <= .42 * width
    selected = np.zeros_like(current)
    accepted_ids = []
    for label_id in candidate_ids:
        piece = (labels == label_id) & ~current & near
        if piece.sum() >= 8 and tight[piece].mean() >= .90:
            selected |= piece
            accepted_ids.append(label_id)
    source_rays = supported & np.isin(exterior_labels, accepted_ids)
    if not source_rays.any():
        return current, {**fallback, 'rejected_by_target_box': int(len(candidate_ids))}
    directions = np.flatnonzero(source_rays)
    span = _DIRECTIONS - np.diff(np.r_[directions, directions[0]+_DIRECTIONS]).max()
    if len(accepted_ids) > 1 and span > 65:
        return current, {**fallback, 'ambiguous_arc_span': int(span)}

    hull = _hull(current | selected)
    difference = hull & ~current
    sector_labels, _ = ndimage.label(difference, structure=_NEIGHBORS)
    active_labels = np.unique(sector_labels[selected & difference])
    sector = np.isin(sector_labels, active_labels[active_labels > 0])
    extended = current | sector
    reference = np.max(np.where(_sample(extended, coordinates), radii, 0), axis=1) + .5
    angle = np.arange(_DIRECTIONS) * (2 * np.pi / _DIRECTIONS)
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    protected = ndimage.binary_erosion(current, iterations=2) | selected
    curve = fit_rounded_curve(
        origin, direction, reference, reference, old + .5, reference > old + 1.5, width,
        protected=np.argwhere(protected)[:, ::-1],
    )
    if curve is None or (curve < 0).any() or (curve >= current.shape[::-1]).any():
        return current, {**fallback, 'curve_rejected': True}
    rounded = rasterize(current.shape, curve)
    round_radius = np.max(np.where(_sample(rounded, coordinates), radii, 0), axis=1)
    steps = np.arange(_DIRECTIONS)
    distance = np.abs(steps[:, None] - directions)
    distance = np.minimum(distance, _DIRECTIONS - distance).min(axis=1)
    fade = np.clip((distance - 18) / 44, 0., 1.)
    weight = 1. - fade**3 * (10. - 15. * fade + 6. * fade**2)
    boundary = old + .5 + weight * np.maximum(0., round_radius - old)
    y, x = np.indices(current.shape)
    angular = np.arctan2(y - origin[1], x - origin[0]) * _DIRECTIONS / (2 * np.pi)
    pixel_radius = np.hypot(x - origin[0], y - origin[1])
    supported_radius = np.interp(angular, steps, boundary, period=_DIRECTIONS)
    active = np.interp(angular, steps, weight, period=_DIRECTIONS) > .001
    result = ndimage.binary_fill_holes(current | (rounded & active & (pixel_radius <= supported_radius)))
    additions = result & ~current
    if not additions.any():
        return current, fallback
    unsupported = additions & ~ndimage.binary_dilation(leaf | selected | current, iterations=2)
    outside_red = additions & ripe & ~selected
    retained = (result & selected).sum() / selected.sum()
    if (retained < .65 or unsupported.sum() > .28 * additions.sum()
            or outside_red.sum() > .08 * additions.sum() or additions.sum() > .30 * current.sum()
            or ndimage.label(result)[1] != 1):
        return current, {**fallback, 'retained': float(retained),
                         'unsupported': int(unsupported.sum()), 'outside_red': int(outside_red.sum()),
                         'proposed': int(additions.sum()), 'supported_rays': int(source_rays.sum())}
    return result, {'route': 'leaf_supported_rim', 'added': int(additions.sum()),
                    'retained': float(retained), 'supported_rays': int(source_rays.sum())}
