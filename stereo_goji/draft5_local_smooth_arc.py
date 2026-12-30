"""Bounded local two-arc cap geometry for contour-completion development."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class SmoothCapGeometry:
    seam_left: np.ndarray
    seam_right: np.ndarray
    apex: np.ndarray
    normal: np.ndarray
    tangent_axis: np.ndarray
    width: float
    height: float
    left_controls: np.ndarray
    right_controls: np.ndarray
    left_curve: np.ndarray
    right_curve: np.ndarray


def _point(value: tuple[float, float], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain two finite coordinates")
    return result


def _unit(value: tuple[float, float], name: str) -> np.ndarray:
    result = _point(value, name)
    norm = float(np.linalg.norm(result))
    if norm <= 1e-12:
        raise ValueError(f"{name} must have nonzero length")
    return result / norm


def _bezier(controls: np.ndarray, samples: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, samples, dtype=np.float64)[:, None]
    s = 1.0 - t
    return s**3 * controls[0] + 3 * s**2 * t * controls[1] + 3 * s * t**2 * controls[2] + t**3 * controls[3]


def build_smooth_cap_geometry(
    *,
    seam_left: tuple[float, float],
    seam_right: tuple[float, float],
    outward_normal: tuple[float, float],
    tangent_left: tuple[float, float],
    tangent_right: tuple[float, float],
    samples_per_half: int = 65,
) -> SmoothCapGeometry:
    """Build a fixed-height, C1 two-cubic cap from explicit local geometry.

    The caller supplies seam points and tangent directions; this function does
    not locate them in an image. The cap height is frozen at 0.20 times seam
    width and is hard-limited to 0.25 times seam width.
    """
    if samples_per_half < 2:
        raise ValueError("samples_per_half must be at least two")

    left = _point(seam_left, "seam_left")
    right = _point(seam_right, "seam_right")
    chord = right - left
    width = float(np.linalg.norm(chord))
    if width <= 1e-9:
        raise ValueError("seam endpoints must be distinct")
    axis = chord / width
    perpendicular = np.array([-axis[1], axis[0]], dtype=np.float64)
    requested_normal = _unit(outward_normal, "outward_normal")
    alignment = float(np.dot(requested_normal, perpendicular))
    if abs(alignment) < 0.999:
        raise ValueError("outward_normal must be perpendicular to the seam")
    normal = perpendicular if alignment > 0 else -perpendicular

    left_tangent = _unit(tangent_left, "tangent_left")
    right_tangent = _unit(tangent_right, "tangent_right")
    if float(np.dot(left_tangent, normal)) <= 0:
        raise ValueError("tangent_left must point from the body toward the cap")
    if float(np.dot(right_tangent, -normal)) <= 0:
        raise ValueError("tangent_right must point from the cap into the body")

    height = 0.20 * width
    if height > 0.25 * width:
        raise ValueError("cap exceeds the fixed hard extension bound")
    apex = (left + right) / 2.0 + height * normal
    handle_left = float(np.linalg.norm(apex - left)) / 3.0
    handle_right = float(np.linalg.norm(right - apex)) / 3.0
    handle_apex = min(handle_left, handle_right)

    left_controls = np.stack(
        (
            left,
            left + handle_left * left_tangent,
            apex - handle_apex * axis,
            apex,
        )
    )
    right_controls = np.stack(
        (
            apex,
            apex + handle_apex * axis,
            right - handle_right * right_tangent,
            right,
        )
    )

    def inside_cap_envelope(points: np.ndarray) -> bool:
        relative = points - left
        across = relative @ axis
        outward = relative @ normal
        return bool(
            np.all(across >= -1e-8)
            and np.all(across <= width + 1e-8)
            and np.all(outward >= -1e-8)
            and np.all(outward <= height + 1e-8)
        )

    if not inside_cap_envelope(left_controls) or not inside_cap_envelope(right_controls):
        raise ValueError("side tangents would make the cap protrude beyond its local envelope")

    return SmoothCapGeometry(
        seam_left=left,
        seam_right=right,
        apex=apex,
        normal=normal,
        tangent_axis=axis,
        width=width,
        height=height,
        left_controls=left_controls,
        right_controls=right_controls,
        left_curve=_bezier(left_controls, samples_per_half),
        right_curve=_bezier(right_controls, samples_per_half),
    )


def add_smooth_cap(mask: np.ndarray, geometry: SmoothCapGeometry) -> np.ndarray:
    """Union only the bounded cap patch with a source-sized binary mask."""
    source = np.asarray(mask)
    if source.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    height, width = source.shape
    base = source > 0
    points = np.vstack((geometry.left_curve, geometry.right_curve))
    if (
        not np.isfinite(points).all()
        or points[:, 0].min() < 0
        or points[:, 0].max() >= width
        or points[:, 1].min() < 0
        or points[:, 1].max() >= height
    ):
        raise ValueError("cap geometry lies outside the image")

    for anchor in (geometry.seam_left, geometry.seam_right):
        x, y = np.rint(anchor).astype(int)
        if not (0 <= x < width and 0 <= y < height and base[y, x]):
            raise ValueError("both seam endpoints must lie on existing foreground")

    patch_image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(patch_image)
    polygon = np.rint(points).astype(int).tolist()
    draw.polygon(polygon, fill=255)
    patch = np.asarray(patch_image) > 0

    yy, xx = np.ogrid[:height, :width]
    relative_x = xx - geometry.seam_left[0]
    relative_y = yy - geometry.seam_left[1]
    across = relative_x * geometry.tangent_axis[0] + relative_y * geometry.tangent_axis[1]
    outward = relative_x * geometry.normal[0] + relative_y * geometry.normal[1]
    local_envelope = (
        (across >= -1e-9)
        & (across <= geometry.width + 1e-9)
        & (outward >= -1e-9)
        & (outward <= geometry.height + 1e-9)
    )
    patch &= local_envelope
    pixel_center_tolerance = np.sqrt(2.0) / 2.0
    protrusion_inspection = (
        (across >= 0.0)
        & (across <= geometry.width)
        & (outward > pixel_center_tolerance)
    )
    if np.any(base & protrusion_inspection & ~patch):
        raise ValueError("existing foreground protrudes beyond the proposed local cap")
    return (base | patch).astype(np.uint8) * 255
