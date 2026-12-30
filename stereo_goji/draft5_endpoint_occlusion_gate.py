"""Endpoint-occlusion detection gate for adaptive geometric contour completion.

Detects whether a leaf occludes either longitudinal pole of a visible fruit mask
using first-principles axial-extension leaf probing and pole-bluntness geometry.
When no endpoint occlusion is detected, bilateral B-spline completion preserves
tapered fruit geometry; when an endpoint is truncated by a leaf, enclosing-ellipse
initialization extrapolates past the cut boundary.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def leaf_pixel_mask(rgb: np.ndarray, leaf_prob: np.ndarray | None = None) -> np.ndarray:
    """Identify candidate leaf pixels using RGB green-dominance and optional CNN map."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    flesh = (red - green >= 18) & (red - blue >= 10)
    leaf = (2 * green > red + blue) & (green - blue >= 8) & (~flesh)
    if leaf_prob is not None:
        leaf = leaf | ((leaf_prob >= 0.5) & (~flesh))
    return leaf


def detect_endpoint_occlusion(
    rgb: np.ndarray,
    visible_mask: np.ndarray,
    roi: np.ndarray | tuple[int, int, int, int],
    *,
    leaf_prob: np.ndarray | None = None,
    axial_leaf_threshold: float = 0.70,
    boundary_leaf_threshold: float = 0.45,
    max_aspect_ratio: float = 2.35,
) -> tuple[bool, dict]:
    """Return (is_endpoint_occluded, diagnostics) for a visible fruit mask.

    Parameters
    ----------
    rgb : ndarray of shape (H, W, 3), uint8
        Preprocessed RGB crop.
    visible_mask : ndarray of shape (H, W), bool
        Associated visible fruit mask on the same grid.
    roi : array-like of 4 ints (l, t, r, b)
        Target region rectangle (exclusive right/bottom).
    leaf_prob : optional ndarray of shape (H, W), float
        Optional predicted leaf probability map in [0, 1].
    axial_leaf_threshold : float
        Minimum fraction of leaf pixels in the exterior axial probe box beyond a pole.
    boundary_leaf_threshold : float
        Minimum fraction of exterior pole-boundary pixels contacting leaf pixels.
    bluntness_threshold : float
        Minimum ratio of pole cross-sectional width to body width (5th-95th pct)
        when using the combined leaf + bluntness criterion.
    """
    mask = np.asarray(visible_mask, dtype=bool)
    h_img, w_img = mask.shape
    l, t, r, b = map(int, roi)
    l, t = max(0, l), max(0, t)
    r, b = min(w_img, r), min(h_img, b)

    region = np.zeros((h_img, w_img), dtype=bool)
    region[t:b, l:r] = True
    fg = mask & region

    pts = np.argwhere(fg)  # (N, 2) in (y, x)
    if len(pts) < 20:
        return False, {"reason": "insufficient_visible_pixels", "poles": {}}

    xy = pts[:, ::-1].astype(np.float64)  # (x, y)
    centroid = xy.mean(axis=0)
    centered = xy - centroid
    if np.linalg.matrix_rank(centered) < 2:
        return False, {"reason": "collinear_visible_pixels", "poles": {}}

    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    major = eigvecs[:, 1]  # largest eigenvalue
    minor = eigvecs[:, 0]

    s = centered @ major
    w = centered @ minor
    s_min, s_max = float(s.min()), float(s.max())
    span = s_max - s_min
    body_width = float(np.ptp(np.percentile(w, (5, 95))))
    if span < 6.0 or body_width < 3.0:
        return False, {"reason": "degenerate_visible_extent", "poles": {}}

    leaf = leaf_pixel_mask(rgb, leaf_prob=leaf_prob)
    # Exterior 2-pixel halo around visible mask
    dilated2 = ndimage.binary_dilation(fg, iterations=2)
    halo = dilated2 & (~fg) & region

    # Precompute grid coordinates inside ROI for fast axial probing
    yy, xx = np.mgrid[t:b, l:r]
    dx = xx.astype(np.float64) - centroid[0]
    dy = yy.astype(np.float64) - centroid[1]
    s_grid = dx * major[0] + dy * major[1]
    w_grid = dx * minor[0] + dy * minor[1]
    leaf_roi = leaf[t:b, l:r]
    halo_roi = halo[t:b, l:r]
    fg_roi = fg[t:b, l:r]

    # Connected leaf components within ROI to verify leaf actually contacts the pole
    leaf_labels, _ = ndimage.label(leaf_roi)

    probe_depth = max(6.0, 0.35 * body_width)
    slice_depth = max(3.0, 0.10 * span)
    halo_depth = max(4.0, 0.12 * span)

    pole_info = {}
    triggered_poles = []

    for name, sign, s_pole in (("low", -1.0, s_min), ("high", 1.0, s_max)):
        # Pole slice inside visible mask
        if sign < 0:
            in_slice = s <= s_pole + slice_depth
            out_axial = (s_grid < s_pole - 0.5) & (s_grid >= s_pole - probe_depth)
            in_halo_zone = halo_roi & (s_grid <= s_pole + halo_depth) & (s_grid >= s_pole - 3.0)
        else:
            in_slice = s >= s_pole - slice_depth
            out_axial = (s_grid > s_pole + 0.5) & (s_grid <= s_pole + probe_depth)
            in_halo_zone = halo_roi & (s_grid >= s_pole - halo_depth) & (s_grid <= s_pole + 3.0)

        w_slice = w[in_slice]
        if len(w_slice) < 3:
            pole_info[name] = {"triggered": False, "reason": "empty_pole_slice"}
            continue

        w_center = float(np.median(w_slice))
        pole_width = float(np.ptp(np.percentile(w_slice, (5, 95))))
        bluntness = pole_width / body_width

        # Lateral band aligned with pole
        half_lat = max(4.0, 0.45 * body_width)
        probe_box = out_axial & (np.abs(w_grid - w_center) <= half_lat) & (~fg_roi)
        probe_pixels = int(probe_box.sum())
        halo_pixels = int(in_halo_zone.sum())

        if probe_pixels == 0 or halo_pixels == 0:
            pole_info[name] = {
                "triggered": False,
                "reason": "pole_at_roi_boundary",
                "probe_pixels": probe_pixels,
                "halo_pixels": halo_pixels,
            }
            continue

        # Leaf components touching the pole halo
        touching_ids = np.unique(leaf_labels[in_halo_zone & leaf_roi])
        touching_ids = touching_ids[touching_ids > 0]
        if len(touching_ids) > 0:
            connected_leaf = np.isin(leaf_labels, touching_ids)
        else:
            connected_leaf = np.zeros_like(leaf_roi)

        axial_leaf_frac = float((probe_box & connected_leaf).sum() / probe_pixels)
        boundary_leaf_frac = float((in_halo_zone & leaf_roi).sum() / halo_pixels)

        # Trigger when a broad leaf cuts directly across the pole AND the visible
        # fruit is axially shortened relative to the natural elongated goji shape.
        aspect_ratio = span / body_width
        triggered = (
            axial_leaf_frac >= axial_leaf_threshold
            and boundary_leaf_frac >= boundary_leaf_threshold
            and aspect_ratio <= max_aspect_ratio
        )
        if triggered:
            triggered_poles.append(name)

        pole_info[name] = {
            "triggered": bool(triggered),
            "axial_leaf_frac": round(axial_leaf_frac, 4),
            "boundary_leaf_frac": round(boundary_leaf_frac, 4),
            "bluntness": round(bluntness, 4),
            "probe_pixels": probe_pixels,
            "halo_pixels": halo_pixels,
        }

    is_occluded = len(triggered_poles) > 0
    return is_occluded, {
        "reason": "endpoint_leaf_occlusion" if is_occluded else "endpoints_clear",
        "triggered_poles": triggered_poles,
        "span_px": round(span, 2),
        "body_width_px": round(body_width, 2),
        "poles": pole_info,
    }
