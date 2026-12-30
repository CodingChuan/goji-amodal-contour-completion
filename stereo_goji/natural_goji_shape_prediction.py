"""Infer a hidden fruit contour from visible edge anchors and local leaf evidence."""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from stereo_goji.natural_goji_convex_curve import fit_rounded_curve
from stereo_goji.natural_goji_instance_ownership import foreign_fruit_evidence, removes_supported_core
from stereo_goji.natural_goji_rgb_edge_anchors import (
    associate_source_visible_flesh,
    connected_occluder,
    mixed_occlusion_boundary,
    source_profile_excess,
    source_ray_evidence,
)
from stereo_goji.natural_goji_shoulder_occlusion import rasterize


def _supported_angles(mask):
    locations = np.flatnonzero(mask)
    return (len(locations) >= .40 * len(mask)
            and np.max(np.diff(np.r_[locations, locations[0] + len(mask)])) <= .43 * len(mask))


def _polar_inputs(rgb, seen, probability, previous, roi):
    depth = ndimage.distance_transform_edt(seen)
    ys, xs = np.indices(seen.shape)
    x0, y0, x1, y1 = roi
    size = np.array([x1 - x0, y1 - y0])
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    if min(size) < 8:
        return None
    location = ((xs - center[0]) / size[0]) ** 2 + ((ys - center[1]) / size[1]) ** 2
    eligible = ((xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1) & previous)
    y, x = np.unravel_index(np.argmax(np.where(eligible, depth / (1 + 2 * location), 0)), seen.shape)
    origin = np.array([x, y], dtype=float)
    core_depth = depth[y, x]
    if core_depth < 4 or not eligible[y, x]:
        return None

    angles = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    distance = np.arange(int(np.hypot(*size) * .90))
    points = origin + direction[:, None, :] * distance[None, :, None]
    coordinates = points[..., 1], points[..., 0]
    red, green, blue = [
        ndimage.map_coordinates(channel.astype(float), coordinates, order=1)
        for channel in rgb.transpose(2, 0, 1)
    ]
    p = ndimage.map_coordinates(probability, coordinates, order=1)
    current = ndimage.map_coordinates(previous.astype(float), coordinates, order=1) > .5
    chroma = rgb[..., 0].astype(float) - np.maximum(rgb[..., 1], rgb[..., 2])
    strength = np.median(chroma[depth >= .50 * core_depth])
    ripe = (red - np.maximum(green, blue)) >= max(16, .31 * strength)
    ripe = ndimage.binary_closing(ripe, structure=np.ones((1, 3)), border_value=1)
    ripe[:, 0] = True
    olive = (2 * green > red + blue) & (green - blue >= 8) & (green >= red - 10) & ~ripe
    learned = (p >= .5) & ~ripe
    has_edge = (~ripe).any(axis=1)
    first = np.where(has_edge, np.argmax(~ripe, axis=1) - 1, len(distance) - 1)
    before = (current * distance).max(axis=1).astype(float) + .5
    window = distance[None, :] - first[:, None]
    neighborhood = (window >= 1) & (window <= 5)
    beside_leaf = (learned & neighborhood).sum(axis=1) >= 2
    leaf_gap = ((olive & (window >= 1) & (window <= 6)).sum(axis=1) >= 2
                ) & (ripe & (window >= 4) & (window <= 14)).any(axis=1)
    trusted = (first >= .50 * core_depth) & (first < len(distance) - 6) & ~beside_leaf & ~leaf_gap
    crossed_hole = (~current & (distance[None, :] < before[:, None] - 1)).any(axis=1)
    return origin, direction, ripe, olive, learned, first, before, trusted, core_depth, crossed_hole


def _ellipse_radius(origin, direction, core_depth, boundary, anchors):
    if not _supported_angles(anchors):
        return None
    samples = origin + direction[anchors] * boundary[anchors, None]
    centered = samples - origin
    _, vectors = np.linalg.eigh(centered.T @ centered)
    angle = np.arctan2(vectors[1, 1], vectors[0, 1])
    scale = np.linalg.norm(centered, axis=1)
    max_axis = max(2 * core_depth, 1.3 * np.max(scale))
    lower = [*(origin - core_depth), .8 * core_depth, .65 * core_depth, angle - np.pi / 2]
    upper = [*(origin + core_depth), max_axis, max_axis, angle + np.pi / 2]
    initial = [*samples.mean(axis=0), np.percentile(scale, 85),
               max(core_depth, np.percentile(scale, 30)), angle]
    initial = np.clip(initial, np.array(lower) + .001, np.array(upper) - .001)

    def transform(ellipse):
        _, _, major, minor, angle = ellipse
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c / major, s / major], [-s / minor, c / minor]])

    def residual(ellipse):
        points = (samples - ellipse[:2]) @ transform(ellipse).T
        return (np.linalg.norm(points, axis=1) - 1) * min(ellipse[2:4])

    fit = least_squares(residual, initial, bounds=(lower, upper),
                        loss='soft_l1', f_scale=1.5, max_nfev=90)
    if not fit.success:
        return None
    width = 2 * min(fit.x[2:4])
    error = float(np.median(np.abs(residual(fit.x))))
    if error > max(2.5, .07 * width):
        return None
    matrix = transform(fit.x)
    center = (origin - fit.x[:2]) @ matrix.T
    directions = direction @ matrix.T
    a = np.sum(directions**2, axis=1)
    b = 2 * (directions @ center)
    c = center @ center - 1
    if c >= 0:
        return None
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a), width, error


def _clear_outside(red, leaf, source, previous, expected, width):
    """A missing red edge at a leaf is never evidence for trimming the fruit."""
    distances = np.arange(red.shape[1])
    safe = np.zeros(len(source), dtype=bool)
    for i in np.flatnonzero(np.isfinite(source) & (source + 2 < previous)):
        start = int(source[i]) + 1
        end = min(red.shape[1], int(previous[i]) + 1)
        if end - start < 3:
            continue
        color, cover = red[i, start:end], leaf[i, start:end]
        safe[i] = (color.mean() <= .15 and cover.mean() <= .15)
        if safe[i]:
            continue
        red_positions = distances[start:end][color]
        if len(red_positions):
            foreign_start = red_positions[0]
            safe[i] = (foreign_start - start >= 3
                       and foreign_start > expected[i] + max(2, .06 * width)
                       and not leaf[i, start:foreign_start].any())
    return safe


def separated_rival_candidates(rgb, raw, visible, roi):
    """Identify an independent red body beyond the target's supported profile."""
    rejected = np.zeros_like(raw)
    labels, count = ndimage.label(raw)
    if count <= 1:
        return rejected
    support = np.bincount(labels[visible], minlength=count + 1)
    support[0] = 0
    primary = support.argmax()
    if not primary:
        return rejected
    body = labels == primary
    body_depth = ndimage.distance_transform_edt(body).max()
    plausible = []
    for label in range(1, count + 1):
        part = labels == label
        if label != primary and ndimage.distance_transform_edt(part).max() > .33 * body_depth:
            plausible.append(part)
    if not plausible:
        return rejected

    samples = _polar_inputs(rgb, body, np.zeros(raw.shape), body, roi)
    if samples is None:
        return rejected
    origin, direction, _, _, _, first, _, trusted, depth, _ = samples
    if trusted.mean() < .75:
        return rejected
    fit = _ellipse_radius(origin, direction, depth, first + .5, trusted)
    if fit is None:
        return rejected
    expected, width, _ = fit
    excess = source_profile_excess(raw.shape, origin, direction, expected)
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    red_pixels = (red - green >= 18) & (red - blue >= 10)
    ripe_labels, _ = ndimage.label(red_pixels, structure=np.ones((3, 3)))
    body_labels = np.unique(ripe_labels[body & red_pixels])
    for part in plausible:
        part_labels = np.unique(ripe_labels[part & red_pixels])
        if (np.all(excess[part] > max(3, .36 * width)) and red_pixels[part].mean() > .5
            and not np.intersect1d(part_labels, body_labels).size):
            rejected |= part
    # The geometric veto can stop a later heuristic association. It cannot
    # overturn a fragment already linked by the earlier dual-stream stage.
    if np.any(rejected & visible):
        return np.zeros_like(raw)
    return rejected


def _refit_visible_outline(origin, direction, red, first, previous, trusted,
                           expected, width, current, protected, missing, excess):
    """Refit a directly visible body when the old outline contradicts its RGB edge."""
    radii = np.arange(red.shape[1])
    far = radii > (expected + max(3, .36 * width))[:, None]
    inside = radii <= previous[:, None]
    detached = red & far & inside
    separated = first < expected + max(3, .14 * width)
    detached_sectors = separated & detached.any(axis=1)
    competing = ndimage.minimum_filter1d(detached_sectors, 5, mode='wrap').any()
    if not competing and not ndimage.binary_erosion(missing).any():
        return None

    edge = first + .5
    observed = trusted & (np.abs(edge - expected) <= max(3, .16 * width))
    rejected = np.zeros_like(protected)
    if competing:
        # A thin red connection near a confirmed rival is not an interior
        # fruit witness. Keep the main body's thick support and other flanks.
        margin = max(2, .06 * width)
        interior = ndimage.distance_transform_edt(protected) > margin
        supported = ndimage.distance_transform_edt(~interior) <= margin
        yy, xx = np.indices(current.shape)
        angles = np.arctan2(yy - origin[1], xx - origin[0])
        sector = np.rint(angles * len(direction) / (2 * np.pi)).astype(int) % len(direction)
        conflict = ndimage.maximum_filter1d(detached_sectors, 21, mode='wrap')
        rejected = protected & conflict[sector] & (excess > 1) & ~supported
        if rejected.any():
            components, _ = ndimage.label(protected & ~rejected)
            touching = np.unique(components[ndimage.binary_dilation(rejected)])
            witnessed = np.unique(components[supported | (excess <= 1)])
            detached_components = np.setdiff1d(touching[touching > 0], witnessed)
            rejected |= np.isin(components, detached_components)
        protected = protected & ~rejected
        unsupported_angles = np.bincount(sector[rejected], minlength=len(direction)) > 0
        unsupported_angles = ndimage.maximum_filter1d(unsupported_angles, 5, mode='wrap')
        observed &= ~(unsupported_angles & (edge > expected))
    indices = np.flatnonzero(observed)
    if len(indices) < .75 * len(edge):
        return None
    if np.diff(np.r_[indices, indices[0] + len(edge)]).max() > .20 * len(edge):
        return None

    target = np.where(observed, edge, expected)
    points = fit_rounded_curve(
        origin, direction, expected, target, expected, observed, width,
        protected=np.argwhere(protected)[:, ::-1],
    )
    if points is None or np.any(points < 0) or np.any(points >= current.shape[::-1]):
        return None
    proposed = rasterize(current.shape, points)
    if (np.any(protected & ~proposed) or ndimage.label(proposed)[1] != 1
        or np.any(proposed & ~current & (excess > max(3, .16 * width)) & ~protected)):
        return None
    if competing:
        locations = origin + direction[:, None, :] * radii[None, :, None]
        included = ndimage.map_coordinates(
            proposed.astype(float), (locations[..., 1], locations[..., 0]), order=1,
        ) > .5
        if np.any(included & detached & detached_sectors[:, None]):
            return None
    if np.array_equal(proposed, current):
        return None
    return proposed, points, {
        'route': 'direct_visible_outline',
        'recovered_visible_px': int(missing.sum()),
        'separated_outlying_fruit': bool(competing),
        'rejected_attachment_px': int(rejected.sum()),
    }


def predict_occluded_contour(rgb, visible, leaf_probability, current, roi, *, raw=None,
                             check_ownership=True):
    """Revise supported sectors while preserving the remainder of the input mask."""
    unchanged = current, None, None
    if roi is None or not visible.any() or not current.any():
        return unchanged
    data = _polar_inputs(rgb, visible, leaf_probability, current, roi)
    if data is None:
        return unchanged
    visible_mask = visible
    origin, direction, red, green, learned, first, previous, trusted, depth, crossed_hole = data
    fit = _ellipse_radius(origin, direction, depth, first + .5, trusted)
    if fit is None:
        return unchanged
    expected, width, residual = fit
    excess = source_profile_excess(current.shape, origin, direction, expected)
    foreign = (foreign_fruit_evidence(rgb, visible_mask, roi, excess, width)
               if check_ownership else np.zeros_like(current))
    foreign_overlap = foreign & current
    sample_radii = np.arange(red.shape[1])
    ray_points = origin + direction[:, None, :] * sample_radii[None, :, None]
    foreign_sector = np.zeros(len(direction), dtype=bool)
    if foreign_overlap.any():
        foreign_rays = ndimage.map_coordinates(
            foreign.astype(float), (ray_points[..., 1], ray_points[..., 0]), order=1
        ) > .5
        foreign_start = np.where(foreign_rays, sample_radii, np.inf).min(axis=1)
        foreign_sector = foreign_start < previous
        red &= ~foreign_rays
        first = np.minimum(first, foreign_start - 1).astype(int)
        unchanged = current, None, {
            'route': 'competing_fruit_not_separated',
            'foreign_px': int(foreign_overlap.sum()),
        }
    protected, fragments = associate_source_visible_flesh(
        rgb, visible_mask & ~foreign, current, leaf_probability, roi, origin, direction, expected, width,
        foreign=foreign, excess=excess,
    )
    # Disagreement within one raster pixel does not by itself justify refitting
    # an otherwise stable contour.
    if not np.any(fragments & ~current):
        protected &= current | (ndimage.distance_transform_edt(~current) > 1)
    missing = protected & ~current
    yy, xx = np.nonzero(missing)
    missing_angle = np.arctan2(yy - origin[1], xx - origin[0])
    missing_bins = np.rint(missing_angle * len(direction) / (2 * np.pi)).astype(int) % len(direction)
    flesh_radius = np.zeros(len(direction))
    np.maximum.at(flesh_radius, missing_bins, np.hypot(xx - origin[0], yy - origin[1]))
    missing_sector = flesh_radius > 0
    if missing.any() and not foreign_overlap.any():
        unchanged = current, None, {
            'route': 'visible_flesh_not_enclosed',
            'missing_visible_px': int(missing.sum()),
            'associated_fragment_px': int(fragments.sum()),
        }
    source, hidden = source_ray_evidence(red, green, learned, expected, first,
                                        tolerance=max(3, .14 * width),
                                        max_gap=max(8, round(.32 * width)))
    visible = np.isfinite(source) & (np.abs(source - expected) <= max(3, .16 * width))
    if not _supported_angles(visible):
        return unchanged
    indices = np.arange(len(direction))
    deviations = np.interp(indices, indices[visible], (source - expected)[visible],
                           period=len(indices))
    hidden_radius = expected + ndimage.gaussian_filter1d(deviations, 3, mode='wrap')
    recovered = np.zeros(len(direction), dtype=bool)
    if raw is not None:
        missing_candidate = raw & ~visible_mask
        if missing_candidate.any():
            extended, _ = source_ray_evidence(red, green, learned, np.maximum(expected, previous),
                                              first, tolerance=max(3, .14 * width),
                                              max_gap=max(8, round(.45 * width)))
            radii = np.arange(red.shape[1])
            candidate = ndimage.map_coordinates(
                missing_candidate.astype(float), (ray_points[..., 1], ray_points[..., 0]), order=1
            ) > .5
            red_end = ((radii[None, :] > first[:, None] + 2)
                       & (radii[None, :] <= extended[:, None]))
            recovered = ((extended > previous + 2) & ((candidate & red_end).sum(axis=1) >= 2))
            source[recovered] = extended[recovered]
            visible |= recovered
    at_old_edge = np.abs(sample_radii[None, :] - previous[:, None]) <= max(3, .07 * width)
    leaf_contact = (learned & at_old_edge).sum(axis=1) >= 2
    hidden &= leaf_contact
    if not (hidden.any() or fragments.any() or foreign_overlap.any()):
        refit = _refit_visible_outline(
            origin, direction, red, first, previous, trusted,
            expected, width, current, protected, missing, excess,
        )
        if refit is not None:
            return refit
    # A radius outside the fitted fruit is only trusted when the candidate
    # mask independently records a leaf-separated visible fragment.
    visible &= (source <= expected + max(3, .12 * width)) | recovered
    support = visible | hidden
    # A partly visible calyx can terminate red rays well inside the fruit cap.
    # Bound inward changes by the fitted body as well as the colour transition.
    source_target = np.maximum(source + .5, np.minimum(previous, expected - max(2, .03 * width)))
    target = np.where(visible, source_target, hidden_radius)
    # A hidden boundary is predicted only across a leaf, beyond the fruit
    # already observed on the near side of that leaf.
    target = np.where(hidden & ~visible, np.clip(target, previous, previous + .25 * width), target)
    displacement = target - previous
    contraction = _clear_outside(red, green | learned, source, previous, expected, width)
    support &= (displacement >= 0) | contraction
    bridging = crossed_hole & (hidden | (visible & (source >= first + 3)))
    material = support & ((np.abs(displacement) >= max(2.5, .065 * width)) | bridging)
    sustained = ndimage.minimum_filter1d(material, size=5, mode='wrap')
    if not sustained.any() and not missing.any() and not foreign_sector.any():
        return unchanged
    sector = ndimage.maximum_filter1d(sustained, size=15, mode='wrap') & support
    target[missing_sector] = np.maximum(
        np.where(sector[missing_sector], target[missing_sector], previous[missing_sector]),
        flesh_radius[missing_sector] + 1,
    )
    sector |= missing_sector
    if foreign_sector.any():
        target[foreign_sector] = np.minimum(expected[foreign_sector], foreign_start[foreign_sector] - 1)
        sector |= foreign_sector
    protected_points = np.argwhere(protected)[:, ::-1]
    points = fit_rounded_curve(
        origin, direction, expected, target, previous, sector, width, protected=protected_points,
    )
    if points is None or np.any(points < 0) or np.any(points >= current.shape[::-1]):
        return unchanged
    proposed = rasterize(current.shape, points)

    yy, xx = np.indices(current.shape)
    angle = np.arctan2(yy - origin[1], xx - origin[0]) % (2 * np.pi)
    azimuth = np.rint(angle * len(direction) / (2 * np.pi)).astype(int) % len(direction)
    affected = ndimage.maximum_filter1d(sector, size=21, mode='wrap') | bridging
    affected |= ndimage.maximum_filter1d(missing_sector, size=41, mode='wrap')
    far = ndimage.distance_transform_edt(~current) > max(2, .06 * width)
    outside = far & proposed & ~current & ~affected[azimuth]
    outside_limit = max(3, .0015 * current.sum())
    if outside.sum() > outside_limit:
        occluder = connected_occluder(rgb, leaf_probability, current & proposed)
        unsupported = outside & ~occluder
        if unsupported.sum() > outside_limit:
            if not missing.any():
                return unchanged
            leaf_interior = ndimage.binary_erosion(occluder, structure=np.ones((3, 3)))
            interface = mixed_occlusion_boundary(rgb, protected, leaf_interior, unsupported)
            if (unsupported & ~interface).sum() > outside_limit:
                return unchanged
    labels, _ = ndimage.label(proposed)
    center_label = labels[int(origin[1]), int(origin[0])]
    if not center_label or np.count_nonzero(proposed & (labels != center_label)) > 3:
        return unchanged
    solid = ndimage.binary_fill_holes(labels == center_label)
    supported_core = ndimage.binary_erosion(visible_mask & current & ~foreign)
    if (np.any(protected & ~solid)
        or np.count_nonzero(supported_core & ~solid) > .035 * supported_core.sum()
        or np.count_nonzero((solid != current) & ~foreign) > .38 * max(solid.sum(), current.sum())
        or np.count_nonzero(solid & foreign) > .25 * foreign_overlap.sum()
        or np.array_equal(solid, current)):
        return unchanged
    removed_foreign = foreign_overlap & ~solid
    if removed_foreign.any() and removes_supported_core(visible_mask, removed_foreign):
        result, outline, action = predict_occluded_contour(
            rgb, visible_mask, leaf_probability, current, roi, raw=raw, check_ownership=False,
        )
        return result, outline, {**(action or {}), 'ownership_veto': 'supported_visible_core'}
    return solid, points, {
        'route': 'visible_edge_and_hidden_shape',
        'visible_anchors': int(visible.sum()), 'hidden_sectors': int((sector & hidden).sum()),
        'updated_sectors': int(sector.sum()), 'shape_residual_px': residual,
        'recovered_fragment_sectors': int((sector & recovered).sum()),
        'protected_visible_px': int(protected.sum()),
        'recovered_visible_px': int(missing.sum()),
        'associated_fragment_px': int(fragments.sum()),
        'foreign_px_removed': int(removed_foreign.sum()),
    }
