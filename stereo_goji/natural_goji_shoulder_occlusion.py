"""Extend a connected leaf occlusion towards the fruit shoulder."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import LinearConstraint, minimize


def rasterize(shape, outline):
    image = Image.new("L", shape[::-1])
    ImageDraw.Draw(image).polygon([tuple(p) for p in outline], fill=255)
    return np.asarray(image) > 0


def _sample(array, points):
    return ndimage.map_coordinates(array, (points[..., 1], points[..., 0]), order=1)


def _visible_edge(redness, distance, probability, edge, outward):
    inner, outer = edge - 2 * outward, edge + 2 * outward
    inside, outside = _sample(redness, inner), _sample(redness, outer)
    return ((_sample(distance, inner) < .5) & (_sample(distance, edge) <= 1.5)
            & (_sample(distance, outer) >= 1) & (_sample(probability, edge) < .5)
            & (inside >= 18) & (outside <= .5 * inside))


def _fit_ellipse(t, active, opposite, active_clear, opposite_clear):
    """Fit tilted bilateral ellipse widths using only available support."""
    if active_clear.sum() < 8 or opposite_clear.sum() < 12:
        return None
    cap = np.sqrt(t * (1 - t))
    columns = np.column_stack((np.ones_like(t), t, cap))
    other_columns = columns * (1, 1, -1)
    design = np.vstack((columns[active_clear], other_columns[opposite_clear]))
    value = np.r_[active[active_clear], opposite[opposite_clear]]
    fit, _, rank, _ = np.linalg.lstsq(design, value, rcond=None)
    if rank != 3 or fit[2] <= 0:
        return None
    return columns @ fit


def _bow(profile, samples, desired, end, limit):
    """Fit an outward bow with no new inward curvature and a smooth join."""
    knots = [0, 0, 0, 0, .15, .35, .55, .75, .9, 1, 1, 1, 1]
    basis = BSpline(knots, np.eye(len(knots) - 4), 3)

    def design(z):
        return np.sqrt(z)[:, None] * basis(z)[:, :-3]

    z = np.linspace(.002, 1, 201)
    root = np.sqrt(z)[:, None]
    curvature = (-basis(z)[:, :-3] / (4 * root**3)
                 + basis.derivative()(z)[:, :-3] / root
                 + basis.derivative(2)(z)[:, :-3] * root)
    # For an already convex profile, keep the corrected profile convex.
    # Where the prior bends inward, forbid increasing that inward curvature.
    ceiling = np.maximum(-profile(end * z, 2) * end**2, 0)
    matrix = design(samples / end)

    def objective(coefficients):
        residual = matrix @ coefficients - desired
        return residual @ residual / len(residual), 2 * matrix.T @ residual / len(residual)

    result = minimize(
        objective, np.zeros(matrix.shape[1]), jac=True, method="SLSQP",
        bounds=[(0, 2 * limit)] * matrix.shape[1],
        constraints=[LinearConstraint(curvature, -np.inf, ceiling),
                     LinearConstraint(design(z), 0, limit)],
        options={"ftol": 1e-8, "maxiter": 100},
    )
    if not result.success or np.max(curvature @ result.x - ceiling) > 1e-5:
        return None
    return lambda u: design(u / end) @ result.x


def complete_leaf_hidden_shoulder(rgb, seen, probability, mask, outline, side, contact_rows):
    """Extend a confirmed broad leaf contact using image evidence and a local arc."""
    unchanged = mask, outline, None
    tip = int(np.argmax(outline[:, 1]))
    if not 6 < tip < len(outline) - 6:
        return unchanged
    sides = [outline[:tip + 1], np.vstack((outline[tip:], outline[:1]))[::-1]]
    active, opposite = sides[side], sides[1 - side]
    origin = active[0]
    direction = active[-1] - origin
    span = np.linalg.norm(direction)
    if span < 20:
        return unchanged
    axis = direction / span
    normal = np.array([-axis[1], axis[0]])
    if np.median((active - origin) @ normal) < 0:
        normal = -normal
    projected = [(points - origin) @ axis / span for points in (active, opposite)]
    profiles = []
    for points, u in zip((active, opposite), projected):
        if np.min(np.diff(u)) < -.02:
            return unchanged
        distinct, index = np.unique(u, return_index=True)
        profiles.append(CubicSpline(distinct, (points[index] - origin) @ normal))
    active_profile, opposite_profile = profiles
    vertical_order = np.argsort(active[:, 1])
    first, last = np.interp(contact_rows, active[vertical_order, 1], projected[0][vertical_order])
    if not .04 <= first <= .25 or last - first < .23:
        return unchanged

    t = np.linspace(.03, .97, 95)
    active_width, opposite_width = active_profile(t), opposite_profile(t)
    width = float(np.max(active_width - opposite_width))
    if width < 10:
        return unchanged
    centerline = origin + span * t[:, None] * axis
    offsets = np.linspace(0, .24 * width, max(5, round(.24 * width) + 1))
    ribbon = centerline[:, None, :] + (active_width[:, None] + offsets)[:, :, None] * normal
    q = _sample(probability, ribbon)
    r, g, b = [_sample(channel.astype(float), ribbon) for channel in rgb.transpose(2, 0, 1)]
    leaf_color = (2 * g > r + b) & (g - b >= 8) & ((r - g < 18) | (r - b < 10))
    learned = q >= .5
    labels, _ = ndimage.label(learned | leaf_color, structure=np.ones((3, 3)))
    in_contact = (t >= first) & (t <= min(last, first + .15))
    contact_labels = np.unique(labels[in_contact[:, None] & learned])
    if not len(contact_labels):
        return unchanged
    connected = np.isin(labels, contact_labels)
    supported = (connected & learned).any(axis=1)
    earlier = supported & (t <= first - max(.02, 2 / span))
    if earlier.sum() < 2:
        return unchanged

    redness = rgb[..., 0].astype(float) - rgb[..., 1]
    distance = ndimage.distance_transform_edt(~seen)
    active_edge = centerline + active_width[:, None] * normal
    opposite_edge = centerline + opposite_width[:, None] * normal
    active_visible = _visible_edge(redness, distance, probability, active_edge, normal)
    opposite_visible = _visible_edge(redness, distance, probability, opposite_edge, -normal)
    opposite_ribbon = opposite_edge[:, None, :] - offsets[None, :, None] * normal
    opposite_clear = opposite_visible | (_sample(probability, opposite_ribbon) < .5).all(axis=1)
    leaf_start = float(t[np.flatnonzero(earlier)[0]])
    active_clear = ((t < leaf_start - .03) & active_visible
                    | (t > last + .03) & ~supported
                    | (t > .50) & active_visible)
    fit = _fit_ellipse(t, active_width, opposite_width, active_clear, opposite_clear)
    if fit is None:
        return unchanged

    end = min(.50, float(last))
    use = t < end
    # Preserve supported edge samples. Infer the uncertain cap just above the
    # first connected leaf evidence, where the estimated ellipse meets the tip.
    uncertainty = (t >= leaf_start - .08) & ~active_clear
    desired = np.where(uncertainty, np.maximum(fit - active_width, 0), 0)[use]
    if desired.max() < 1 or np.max(desired[t[use] < first]) < 1:
        return unchanged
    bow = _bow(active_profile, t[use], desired, end, .20 * width)
    if bow is None:
        return unchanged
    affected = (projected[0] > 0) & (projected[0] < end)
    displacement = bow(projected[0][affected])
    if displacement.max() < 1:
        return unchanged
    adjusted = active.copy()
    adjusted[affected] += displacement[:, None] * normal
    sides[side] = adjusted
    points = np.concatenate((sides[0], sides[1][-2:0:-1]))
    if (np.min(points) < 0 or np.any(points[:, 0] >= mask.shape[1])
        or np.any(points[:, 1] >= mask.shape[0])):
        return unchanged
    result = rasterize(mask.shape, points)
    if (not np.any(result & ~mask) or np.any((mask & ndimage.binary_erosion(seen)) & ~result)
        or np.any(ndimage.binary_erosion(mask) & ~result) or ndimage.label(result)[1] != 1
        or not np.array_equal(result, ndimage.binary_fill_holes(result))):
        return unchanged
    return result, points, {
        "route": "connected_leaf_shoulder_arc", "side": int(side),
        "leaf_start_fraction": leaf_start, "prior_contact_fraction": float(first),
        "join_fraction": end, "peak_outward_pixels": float(displacement.max()),
    }
