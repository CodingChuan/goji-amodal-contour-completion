"""Fit a rounded closed fruit contour directly in support-function coordinates."""

import numpy as np
from scipy import ndimage
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import ConvexHull


def _fourier(angles, order):
    harmonics = np.arange(1, order + 1)
    phase = angles[:, None] * harmonics
    cos, sin = np.cos(phase), np.sin(phase)
    zeros, ones = np.zeros(len(angles)), np.ones(len(angles))
    basis = np.column_stack((ones, cos, sin))
    derivative = np.column_stack((zeros, -sin * harmonics, cos * harmonics))
    curvature = np.column_stack((ones, cos * (1 - harmonics**2), sin * (1 - harmonics**2)))
    return basis, derivative, curvature


def fit_rounded_curve(origin, rays, reference, target, previous, revised, width, *, protected=None):
    """Minimize edge mismatch subject to curvature and visible-flesh inclusion."""
    order = 5
    ellipse = rays * reference[:, None]
    tangents = np.roll(ellipse, -1, axis=0) - np.roll(ellipse, 1, axis=0)
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    angles = np.arctan2(normals[:, 1], normals[:, 0])
    basis, _, _ = _fourier(angles, order)
    direction_weight = (normals * rays).sum(axis=1)
    reference_support = reference * direction_weight
    stable = ndimage.gaussian_filter1d(previous, 2.5, mode='wrap')
    desired = np.where(revised, target, stable) * direction_weight
    # The ellipse is the prior; nearby measured fruit edges update its support.
    weight = np.where(revised, 2., 3.)
    regularization = np.r_[0, np.tile(np.arange(1, order+1) / order, 2)] * .25
    reference_coefficients, *_ = np.linalg.lstsq(basis, reference_support, rcond=None)
    dense_angle = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    dense, derivative, curvature = _fourier(dense_angle, order)
    minimum_radius = max(.75, .025 * width)
    n = np.column_stack((np.cos(dense_angle), np.sin(dense_angle)))
    constraints = [LinearConstraint(curvature, minimum_radius, np.inf)]
    if protected is not None and len(protected):
        relative = protected - origin
        if len(relative) >= 3 and np.linalg.matrix_rank(relative - relative[0]) == 2:
            relative = relative[ConvexHull(relative).vertices]
        # A subpixel raster margin preserves the centers of protected pixels
        # when the continuous boundary is drawn with integer polygon coordinates.
        required = (n @ relative.T).max(axis=1) + .55
        constraints.append(LinearConstraint(dense, required, np.inf))

    def loss(coefficients):
        error = basis @ coefficients - desired
        penalty = regularization * (coefficients - reference_coefficients)
        return (
            np.mean(weight * error**2) + penalty @ penalty,
            2 * basis.T @ (weight * error) / len(angles) + 2 * regularization * penalty,
        )

    estimate = minimize(loss, reference_coefficients, jac=True, method='SLSQP',
                        constraints=constraints,
                        options={'maxiter': 80, 'ftol': 1e-9})
    if not estimate.success or np.min(curvature @ estimate.x) < minimum_radius - 1e-5:
        return None
    t = np.column_stack((-n[:, 1], n[:, 0]))
    return origin + (dense @ estimate.x)[:, None] * n + (derivative @ estimate.x)[:, None] * t
