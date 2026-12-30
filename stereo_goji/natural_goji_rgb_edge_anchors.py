"""Read visible red edges and leaf-supported hidden spans along radial rays."""

import numpy as np
from scipy import ndimage


_MIN_HIDDEN_SPAN_PX = 3.0
_MIN_HIDDEN_LEAF_RUN = 3
_SHORT_GAP_PX = 8


def _longest_true_run(values):
    """Return the longest contiguous true-run length in a one-dimensional mask."""
    padded = np.r_[False, values, False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    if not len(changes):
        return 0
    return int(np.max(changes[1::2] - changes[::2]))


def source_ray_evidence(
    red,
    green_leaf,
    learned_leaf,
    predicted_radius,
    first_red_end,
    *,
    tolerance=4.0,
    max_gap=_SHORT_GAP_PX,
):
    """Return source-supported radii and leaf-hidden flags for radial rays.

    ``red``, ``green_leaf`` and ``learned_leaf`` are boolean arrays with shape
    ``(directions, radial_samples)``. ``first_red_end`` gives the inclusive
    endpoint of the first red run on each ray; ``-1`` means there is no usable
    first run. A resumed red run is accepted only across a short gap with
    majority leaf evidence, with at least three red samples, a visible outer
    red-to-nonred transition, and an outer endpoint close to the predicted
    radius. Green and learned leaf evidence are combined, so RGB continuity
    can support a gap even where the learned signal is weak.

    If no resumed run qualifies, a continuous leaf run of at least three
    samples inside a predicted span of at least three pixels marks the ray as
    hidden. Otherwise a visible first red transition is retained, including
    when leaf evidence occurs only beyond the predicted shape. Unsupported
    radii are NaN. ``tolerance`` is measured in radial pixels and ``max_gap``
    bounds the number of samples between the first and resumed red runs.
    """
    red = np.asarray(red)
    green_leaf = np.asarray(green_leaf)
    learned_leaf = np.asarray(learned_leaf)
    if red.ndim != 2 or green_leaf.shape != red.shape or learned_leaf.shape != red.shape:
        raise ValueError("red, green_leaf and learned_leaf must have the same shape")
    if any(array.dtype != np.bool_ for array in (red, green_leaf, learned_leaf)):
        raise TypeError("red, green_leaf and learned_leaf must be boolean arrays")

    directions, samples = red.shape
    predicted_radius = np.asarray(predicted_radius, dtype=float)
    first_red_end = np.asarray(first_red_end)
    if predicted_radius.shape != (directions,) or first_red_end.shape != (directions,):
        raise ValueError("predicted_radius and first_red_end must have one value per ray")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative pixel distance")
    if not isinstance(max_gap, (int, np.integer)) or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer")

    visible_radius = np.full(directions, np.nan, dtype=float)
    hidden = np.zeros(directions, dtype=bool)
    leaf = green_leaf | learned_leaf

    for direction in range(directions):
        end_value = first_red_end[direction]
        if not np.issubdtype(first_red_end.dtype, np.integer):
            try:
                numeric_end = float(end_value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(numeric_end) or not numeric_end.is_integer():
                continue
            end = int(numeric_end)
        else:
            end = int(end_value)
        if end < 0 or end >= samples or not red[direction, end]:
            continue

        predicted = predicted_radius[direction]
        predicted_is_valid = np.isfinite(predicted)
        predicted_end = int(np.floor(predicted)) if predicted_is_valid else end
        predicted_end = min(predicted_end, samples - 1)

        # The first subsequent red run is the only allowable continuation.
        # Skipping a non-leaf red island could attach a neighboring fruit.
        later = np.flatnonzero(red[direction, end + 1:])
        if len(later):
            start = end + 1 + int(later[0])
            gap_start, gap_end = end + 1, start
            gap_length = gap_end - gap_start
            gap_leaf = leaf[direction, gap_start:gap_end]
            gap_supported = (
                0 < gap_length <= max_gap
                and np.count_nonzero(gap_leaf) * 2 >= gap_length
            )

            stop = start
            while stop + 1 < samples and red[direction, stop + 1]:
                stop += 1
            run_length = stop - start + 1
            has_outer_transition = stop + 1 < samples and not red[direction, stop + 1]
            near_prediction = predicted_is_valid and abs(stop - predicted) <= tolerance
            if (gap_supported and run_length >= 3 and has_outer_transition
                    and near_prediction):
                visible_radius[direction] = float(stop)
                continue

        predicted_span = predicted - end if predicted_is_valid else 0.0
        if predicted_span >= _MIN_HIDDEN_SPAN_PX and predicted_end > end:
            inside_shape = leaf[direction, end + 1:predicted_end + 1]
            if _longest_true_run(inside_shape) >= _MIN_HIDDEN_LEAF_RUN:
                hidden[direction] = True
                continue

        # A red-to-nonred transition at the supplied first endpoint is an
        # observable boundary when no material leaf run continues inside the
        # predicted shape. A nearby isolated leaf cue does not erase it.
        if end + 1 < samples and not red[direction, end + 1]:
            visible_radius[direction] = float(end)

    return visible_radius, hidden


def _leaf_color(red, green, blue):
    return (2 * green > red + blue) & (green - blue >= 8) & (green >= red - 10)


def connected_occluder(rgb, leaf_probability, overlap):
    """Locate leaves connected to learned occluder pixels inside the fruit."""
    learned = leaf_probability >= .5
    seeds = learned & overlap
    if not seeds.any():
        return seeds
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    neighbors = np.ones((3, 3))
    leaf = ndimage.binary_propagation(
        seeds, structure=neighbors, mask=learned | _leaf_color(red, green, blue),
    )
    return ndimage.binary_dilation(leaf, structure=neighbors)


def mixed_occlusion_boundary(rgb, fruit, leaf, candidates):
    """Recognize short color transitions between the target and its occluder."""
    mixed = np.zeros_like(candidates)
    if not fruit.any() or not leaf.any() or not candidates.any():
        return mixed
    fruit_dist, fruit_index = ndimage.distance_transform_edt(~fruit, return_indices=True)
    leaf_dist, leaf_index = ndimage.distance_transform_edt(~leaf, return_indices=True)
    candidates = candidates & (fruit_dist + leaf_dist <= _SHORT_GAP_PX)
    start = fruit_index[:, candidates]
    end = leaf_index[:, candidates]
    direct = np.linalg.norm(end - start, axis=0)
    along_interface = fruit_dist[candidates] + leaf_dist[candidates] <= direct + 1

    first = rgb[tuple(start)].astype(float)
    delta = rgb[tuple(end)].astype(float) - first
    actual = rgb[candidates].astype(float) - first
    contrast = np.linalg.norm(delta, axis=1)
    alpha = (actual * delta).sum(axis=1) / np.maximum(1., contrast**2)
    transverse = np.linalg.norm(actual - alpha[:, None] * delta, axis=1)
    nearest = np.minimum(alpha, 1 - alpha) * contrast
    mixed[candidates] = along_interface & (alpha > 0) & (alpha < 1) & (transverse <= nearest)
    return mixed


def _leaf_crossing(part, distance, nearest, leaf):
    """Measure parallel leaf crossings, ignoring their mixed-color endpoints."""
    points = np.argwhere(part)
    closest = np.argsort(distance[part])[:max(5, len(points) // 2)]
    near = points[closest]
    far = nearest[:, near[:, 0], near[:, 1]].T
    positions = np.linspace(.10, .90, 17)[None, :, None]
    lines = near[:, None] + positions * (far - near)[:, None]
    samples = ndimage.map_coordinates(leaf.astype(float), lines.transpose(2, 0, 1), order=1)
    return float(np.median(samples.mean(axis=1)))


def source_profile_excess(shape, origin, direction, expected):
    """Signed radial distance from the reference, in registered pixels."""
    yy, xx = np.indices(shape)
    angles = np.arctan2(yy - origin[1], xx - origin[0])
    ray_angles = np.arctan2(direction[:, 1], direction[:, 0])
    prediction = np.interp(angles.ravel(), ray_angles, expected, period=2 * np.pi).reshape(shape)
    return np.hypot(xx - origin[0], yy - origin[1]) - prediction


def associate_source_visible_flesh(rgb, seen, current, leaf_probability, roi, origin, direction,
                                   expected, width, *, foreign=None, excess=None):
    """Associate visible red flesh with the seeded target before contour fitting."""

    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    chroma = red - np.maximum(green, blue)
    seed = ndimage.distance_transform_edt(seen)
    empty = np.zeros_like(seen)
    if seed.max() < 4:
        return empty, empty
    deep = seed >= .5 * seed.max()
    threshold = max(18, .22 * np.median(chroma[deep]))
    yy, xx = np.indices(seen.shape)
    x0, y0, x1, y1 = roi
    pad = max(2, round(.08 * width))
    region = ((xx >= x0 - pad) & (xx < x1 + pad) & (yy >= y0 - pad) & (yy < y1 + pad))
    if foreign is not None:
        region &= ~foreign
    hue = (green - blue) / np.maximum(1., red - np.minimum(green, blue))
    red_hue = hue <= np.quantile(hue[deep], .90) + .14
    ripe = (chroma >= threshold) & red_hue & region
    labels, count = ndimage.label(ripe, structure=np.ones((3, 3)))
    if not count:
        return empty, empty
    seed_support = np.bincount(labels[seen], weights=seed[seen] ** 2, minlength=count + 1)
    seed_support[0] = 0
    if seed_support.max() <= 0:
        return empty, empty
    main = labels == np.argmax(seed_support)
    body = main & seen
    coordinates = np.argwhere(body)
    if len(coordinates) < 30:
        return empty, empty

    if excess is None:
        excess = source_profile_excess(seen.shape, origin, direction, expected)
    # The prior can disambiguate a detached component. The directly connected
    # main fruit is an observation and must not be truncated to fit the prior.
    primary = ndimage.binary_erosion(main)
    leaf_color = _leaf_color(red, green, blue)
    leaf = leaf_color | (leaf_probability >= .5)
    leaf_rim = ndimage.binary_dilation(leaf, structure=np.ones((3, 3)))
    # Use the same relative chroma in shadow, but only to grow an observed
    # component locally. Weak pixels cannot create new fruit identities.
    shadow_scale = np.minimum(1., red / max(1., np.median(red[deep])))
    weak_red = (chroma >= threshold * shadow_scale) & red_hue & region & ~leaf_color
    distance, nearest = ndimage.distance_transform_edt(~main, return_indices=True)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    fragments = []
    candidates = np.flatnonzero((sizes >= 8)
                                & (sizes <= .20 * len(coordinates)))
    for label in candidates[candidates > 0]:
        part = labels == label
        if np.any(part & main):
            continue
        gap = distance[part].min()
        if not 3 <= gap <= .52 * width:
            continue
        displacement = np.median(excess[part])
        if displacement > max(4, .36 * width):
            continue
        crossed = _leaf_crossing(part, distance, nearest, leaf) >= .80
        if not crossed and abs(displacement) <= max(3, .14 * width):
            crossed = _leaf_crossing(part, distance, nearest, leaf_rim) >= .80
        if not crossed:
            continue
        local = ndimage.distance_transform_edt(~part) <= max(2, .06 * width)
        extent = ndimage.binary_propagation(
            part, structure=np.ones((3, 3)), mask=part | (local & weak_red),
        )
        depth = ndimage.distance_transform_edt(extent)
        ridge = extent & (depth == ndimage.maximum_filter(depth, size=3))
        fragment_core = part | ndimage.binary_erosion(extent) | ridge
        if np.any(fragment_core & ~current):
            fragments.append(fragment_core)
    # Competing detached candidates have no independent identity evidence.
    recovered = fragments[0] if len(fragments) == 1 else empty
    return primary | recovered, recovered
