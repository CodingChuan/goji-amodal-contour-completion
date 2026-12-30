"""Source-bound RGB geometry expansion for artifact-mask unions.

This module is deliberately independent of v6 preparation. Callers bind each
observed polyline to the source file SHA-256 and pass the verified source RGB
and existing artifact mask. It does not read or use weak targets.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import cv2
except ModuleNotFoundError as error:  # pragma: no cover - host-specific dependency path
    if error.name != "cv2":
        raise
    _opencv_deps = Path(__file__).resolve().parents[1] / "work/draft5_evidence_review_20261105/test_deps"
    if not _opencv_deps.is_dir():
        raise
    sys.path.append(str(_opencv_deps))
    import cv2


SIGNED_RED_RULE = "int16 R-G>=30 and R-B>=30"
COORDINATE_UNCERTAINTY_PX = 6.0
DILATION_KERNEL_SIZE = 5
DILATION_ITERATIONS = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ArtifactGeometryError(ValueError):
    """Raised when a source-bound artifact geometry input is malformed."""


def _sha256_value(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ArtifactGeometryError(f"{field} must be a lowercase source SHA-256 string")
    normalized = value.lower()
    if _SHA256_RE.fullmatch(normalized) is None:
        raise ArtifactGeometryError(f"{field} must be a 64-character SHA-256 hex digest")
    return normalized


def _round_half_up(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ArtifactGeometryError(f"{field} coordinates must be finite real numbers")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ArtifactGeometryError(f"{field} coordinates must be finite real numbers") from error
    if not math.isfinite(number):
        raise ArtifactGeometryError(f"{field} coordinates must be finite real numbers")
    return math.floor(number + 0.5)


def union_source_bound_artifact_geometry(
    source_rgb: np.ndarray,
    original_artifact_mask: np.ndarray,
    source_bound_polylines: Sequence[Mapping[str, Any]],
    stroke_width_px: float,
    *,
    source_image_sha256: str,
    coordinate_uncertainty_px: float = COORDINATE_UNCERTAINTY_PX,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rasterize observed source-frame strokes and OR them with the old mask.

    Each polyline record must contain ``source_image_sha256`` and
    ``points_source_xy``. Coordinates are source-image pixel-index centers and
    are rounded half upward before rasterization. All records must be bound to
    the caller-supplied file SHA-256. The caller is responsible for verifying
    that digest against the file decoded into ``source_rgb``.

    The supplied uncertainty is frozen at 6 source pixels. Each polyline is
    drawn with ``ceil(stroke_width_px + 2 * uncertainty)`` pixels of geometry,
    intersected with signed-RGB red pixels, dilated once with a 5x5 kernel,
    and unioned with the existing artifact mask. Neither input array is mutated.
    """
    if not isinstance(source_rgb, np.ndarray) or source_rgb.dtype != np.uint8 or source_rgb.ndim != 3 or source_rgb.shape[2] != 3:
        raise ArtifactGeometryError("source_rgb must be a uint8 HWC RGB array")
    if not isinstance(original_artifact_mask, np.ndarray) or original_artifact_mask.dtype != np.uint8 or original_artifact_mask.ndim != 2:
        raise ArtifactGeometryError("original_artifact_mask must be a uint8 HW array")
    height, width = source_rgb.shape[:2]
    if original_artifact_mask.shape != (height, width):
        raise ArtifactGeometryError("original artifact mask dimensions differ from source RGB")
    if not np.isin(np.unique(original_artifact_mask), (0, 255)).all():
        raise ArtifactGeometryError("original artifact mask must be binary 0/255")

    expected_hash = _sha256_value(source_image_sha256, "source_image_sha256")
    try:
        stroke_width = float(stroke_width_px)
        uncertainty = float(coordinate_uncertainty_px)
    except (TypeError, ValueError, OverflowError) as error:
        raise ArtifactGeometryError("stroke width and uncertainty must be finite real numbers") from error
    if not math.isfinite(stroke_width) or stroke_width <= 0:
        raise ArtifactGeometryError("stroke_width_px must be finite and positive")
    if not math.isfinite(uncertainty) or uncertainty != COORDINATE_UNCERTAINTY_PX:
        raise ArtifactGeometryError("coordinate_uncertainty_px is frozen at 6 source pixels")
    thickness = int(math.ceil(stroke_width + 2.0 * uncertainty))

    if isinstance(source_bound_polylines, (str, bytes)) or not isinstance(source_bound_polylines, Sequence):
        raise ArtifactGeometryError("source_bound_polylines must be a sequence of source-bound records")

    signed = source_rgb.astype(np.int16)
    observed_red = ((signed[:, :, 0] - signed[:, :, 1]) >= 30) & ((signed[:, :, 0] - signed[:, :, 2]) >= 30)
    kernel = np.ones((DILATION_KERNEL_SIZE, DILATION_KERNEL_SIZE), dtype=np.uint8)
    union = original_artifact_mask.copy()
    original = original_artifact_mask != 0
    per_polyline: list[dict[str, Any]] = []

    for index, record in enumerate(source_bound_polylines):
        if not isinstance(record, Mapping):
            raise ArtifactGeometryError(f"source-bound polyline {index} must be a mapping")
        record_hash = _sha256_value(record.get("source_image_sha256"), f"polyline[{index}].source_image_sha256")
        if record_hash != expected_hash:
            raise ArtifactGeometryError(f"source-image SHA mismatch for polyline {index}")
        points_raw = record.get("points_source_xy")
        if not isinstance(points_raw, (list, tuple)) or len(points_raw) < 2:
            raise ArtifactGeometryError(f"polyline {index} needs at least two source-coordinate points")

        points: list[tuple[int, int]] = []
        for point_index, point in enumerate(points_raw):
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ArtifactGeometryError(f"polyline {index} point {point_index} must be [x, y]")
            x_value, y_value = point
            try:
                x_float, y_float = float(x_value), float(y_value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ArtifactGeometryError(f"polyline {index} coordinates must be finite real numbers") from error
            if not math.isfinite(x_float) or not math.isfinite(y_float):
                raise ArtifactGeometryError(f"polyline {index} coordinates must be finite real numbers")
            if not (0.0 <= x_float <= width - 1 and 0.0 <= y_float <= height - 1):
                raise ArtifactGeometryError(f"polyline {index} point {point_index} is outside source RGB")
            x = _round_half_up(x_float, field=f"polyline[{index}].x")
            y = _round_half_up(y_float, field=f"polyline[{index}].y")
            if not (0 <= x < width and 0 <= y < height):
                raise ArtifactGeometryError(f"rounded polyline {index} point {point_index} is outside source RGB")
            points.append((x, y))

        geometry = np.zeros((height, width), dtype=np.uint8)
        for start, end in zip(points, points[1:]):
            cv2.line(geometry, start, end, 255, thickness=thickness, lineType=cv2.LINE_8)
        supported = ((geometry > 0) & observed_red).astype(np.uint8) * 255
        supported_count = int(np.count_nonzero(supported))
        dilated = cv2.dilate(supported, kernel, iterations=DILATION_ITERATIONS)
        dilated_bool = dilated != 0
        before_union = union != 0
        new_vs_original = int(np.count_nonzero(dilated_bool & ~original))
        incremental_new = int(np.count_nonzero(dilated_bool & ~before_union))
        union[dilated_bool] = 255

        per_polyline.append({
            "polyline_id": str(record.get("polyline_id", f"polyline-{index + 1:04d}")),
            "source_image_sha256": record_hash,
            "points_source_xy_input": [[float(x), float(y)] for x, y in points_raw],
            "points_source_xy_rounded_half_up": [[x, y] for x, y in points],
            "raster_stroke_width_px": thickness,
            "geometry_band_pixel_count": int(np.count_nonzero(geometry)),
            "signed_rgb_supported_pixels_before_dilation": supported_count,
            "support_status": "supported" if supported_count else "no_signed_rgb_support",
            "dilated_pixel_count": int(np.count_nonzero(dilated_bool)),
            "new_pixels_vs_original_artifact_mask": new_vs_original,
            "incremental_new_pixels_in_union": incremental_new,
        })

    original_count = int(np.count_nonzero(original))
    union_count = int(np.count_nonzero(union))
    metadata = {
        "source_image_sha256": expected_hash,
        "source_identity_binding": "Every polyline SHA equals the caller-supplied source-file SHA; caller verifies that file SHA before decoding source_rgb.",
        "coordinate_space": "source RGB pixel-index centers",
        "coordinate_rounding": "round-half-up",
        "coordinate_uncertainty_px": COORDINATE_UNCERTAINTY_PX,
        "stroke_width_px": stroke_width,
        "raster_stroke_width_px": thickness,
        "signed_rgb_rule": SIGNED_RED_RULE,
        "dilation_kernel": [DILATION_KERNEL_SIZE, DILATION_KERNEL_SIZE],
        "dilation_iterations": DILATION_ITERATIONS,
        "original_artifact_mask_pixel_count": original_count,
        "union_artifact_mask_pixel_count": union_count,
        "new_pixels_added_to_original_artifact_mask": union_count - original_count,
        "old_artifact_mask_preserved": bool(np.all(union[original] == 255)),
        "weak_target_used": False,
        "per_polyline": per_polyline,
    }
    return union, metadata
