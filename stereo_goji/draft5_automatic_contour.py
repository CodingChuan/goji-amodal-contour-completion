"""Estimate a connected fruit silhouette from an existing weak mask."""

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull


_FOUR_NEIGHBORS = ndimage.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class ContourEstimate:
    silhouette: np.ndarray
    observed_body: np.ndarray
    added: np.ndarray
    excluded: np.ndarray
    radius_px: int


def complete_fruit_contour(mask: np.ndarray) -> ContourEstimate:
    """Close local concavities at a fixed fraction of the observed fruit width."""
    source = np.asarray(mask)
    if source.ndim != 2 or not np.isin(source, (0, 1, 255)).all() or not source.any():
        raise ValueError('expected a nonempty binary mask')
    foreground = source != 0
    labels, count = ndimage.label(foreground, structure=_FOUR_NEIGHBORS)
    sizes = np.bincount(labels[foreground], minlength=count + 1)
    winners = np.flatnonzero(sizes == sizes.max())
    if len(winners) != 1:
        raise ValueError('no unique largest fruit component')
    body = labels == winners[0]
    points = np.argwhere(body).astype(float)
    centered = points - points.mean(axis=0)
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered)
    if eigenvalues[0] <= 1e-8:
        raise ValueError('fruit component has no two-dimensional extent')
    low, high = np.percentile(centered @ axes[:, 0], [5, 95])
    radius = max(1, math.ceil(0.20 * (high - low)))

    padded = np.pad(body, radius + 1)
    dilation = ndimage.distance_transform_edt(~padded) <= radius
    closing = ndimage.distance_transform_edt(dilation) > radius
    pad = radius + 1
    closed = ndimage.binary_fill_holes(closing)[pad:-pad, pad:-pad]

    hull = ConvexHull(points)
    y, x = np.ogrid[:body.shape[0], :body.shape[1]]
    inside_hull = np.ones(body.shape, dtype=bool)
    for ny, nx, offset in hull.equations:
        inside_hull &= ny * y + nx * x + offset <= 1e-8
    silhouette = body | (closed & inside_hull)
    # Keep additions attached to the selected fruit in the source pixel grid.
    joined, _ = ndimage.label(silhouette, structure=_FOUR_NEIGHBORS)
    silhouette = joined == joined[body][0]
    return ContourEstimate(silhouette, body, silhouette & ~foreground,
                           foreground & ~silhouette, radius)
