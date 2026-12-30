"""Reconstruct a bounded fruit cap tangent to the measured shoulders."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from stereo_goji.draft5_automatic_contour import complete_fruit_contour


@dataclass(frozen=True)
class ShoulderCap:
    silhouette: np.ndarray
    curve_xy: np.ndarray
    shoulders_xy: np.ndarray
    shoulder_slopes: np.ndarray
    cap_region: np.ndarray
    added: np.ndarray
    removed_from_cap: np.ndarray
    excluded_fragments: np.ndarray


def _section_edges(field, center, lateral, axial, s, coordinates):
    samples = center[:, None] + lateral[:, None] * coordinates + axial[:, None] * s
    values = ndimage.map_coordinates(field, samples, order=1, mode='constant', cval=-1)
    occupied = np.flatnonzero(values > 0)
    if len(occupied) < 2 or occupied[0] == 0 or occupied[-1] == len(values) - 1:
        raise ValueError('insufficient shoulder cross-section')
    left, right = occupied[0], occupied[-1]
    return (
        np.interp(0, values[left-1:left+1], coordinates[left-1:left+1]),
        np.interp(0, values[right:right+2][::-1], coordinates[right:right+2][::-1]),
    )


def _curve(controls):
    t = np.linspace(0, 1, 257)[:, None]
    return ((1-t)**3 * controls[0] + 3*(1-t)**2*t * controls[1]
            + 3*(1-t)*t**2 * controls[2] + t**3 * controls[3])


def reconstruct_shoulder_cap(mask: np.ndarray) -> ShoulderCap:
    """Replace the upper weak-mask outline using tangent directions on both shoulders."""
    observed = complete_fruit_contour(mask).observed_body
    points = np.argwhere(observed).astype(float)
    center = points.mean(axis=0)
    centered = points - center
    _, axes = np.linalg.eigh(centered.T @ centered)
    axial = axes[:, 1] * (-1 if axes[0, 1] > 0 else 1)
    lateral = np.array([axial[1], -axial[0]])
    across, along = centered @ lateral, centered @ axial
    low, high = np.percentile(across, [5, 95])
    width = float(high - low)
    apex = min(float(np.percentile(along, 99.5) + 0.05 * width), float(along.max()) + 1)
    seam = apex - 0.32 * width
    height = apex - seam
    sample_heights = np.linspace(seam - 0.24 * width, seam, 9)
    coordinates = np.arange(np.floor(across.min())-2, np.ceil(across.max())+2, 0.25)
    field = ndimage.distance_transform_edt(observed) - ndimage.distance_transform_edt(~observed)
    edges = np.array([_section_edges(field, center, lateral, axial, s, coordinates) for s in sample_heights])
    slopes = np.clip(np.polyfit(sample_heights, edges, 1)[0], -1.5, 1.5)
    left, right = edges[-1]
    apex_x = (left + right) / 2
    arm = 0.60 * height
    peak_arm = 0.20 * (right - left)
    curves = []
    for edge, slope, tip_x in zip((left, right), slopes, (apex_x-peak_arm, apex_x+peak_arm)):
        controls = np.array([[edge, seam], [edge + slope * arm, seam + arm],
                             [tip_x, apex], [apex_x, apex]])
        curves.append(_curve(controls))
    if np.any(curves[0][:-1, 0] >= curves[1][:-1, 0]):
        raise ValueError('fitted shoulder arcs cross')

    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    dy, dx = y - center[0], x - center[1]
    u = dy * axial[0] + dx * axial[1]
    v = dy * lateral[0] + dx * lateral[1]
    cap = u > seam
    xmin, xmax = [np.interp(u, arc[:, 1], arc[:, 0]) for arc in curves]
    silhouette = (observed & ~cap) | (cap & (u <= apex) & (v >= xmin) & (v <= xmax))
    if ndimage.label(silhouette)[1] != 1:
        raise ValueError('reconstructed cap is disconnected')
    trace = np.concatenate((curves[0], curves[1][-2::-1]))
    trace_yx = center + trace[:, :1] * lateral + trace[:, 1:] * axial
    return ShoulderCap(silhouette, trace_yx[:, ::-1], trace_yx[[0, -1], ::-1], slopes, cap,
                       silhouette & ~(mask > 0), observed & ~silhouette,
                       (mask > 0) & ~observed & ~silhouette)
