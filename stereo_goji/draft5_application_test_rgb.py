"""RGB-only, source-bound fixed-context preparation for the application test set.

This adapter intentionally accepts no weak mask or caliper target. It reuses
the frozen v6 artifact builders and pixel-center crop contract, with optional
v8 source-bound geometry for visually confirmed residual frame strokes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Mapping

import numpy as np
from PIL import Image

try:
    import cv2
except ModuleNotFoundError as error:  # pragma: no cover - host-specific dependency path
    if error.name != "cv2":
        raise
    from pathlib import Path
    import sys

    _opencv_deps = (
        Path(__file__).resolve().parents[1]
        / "work"
        / "draft5_evidence_review_20261105"
        / "test_deps"
    )
    if not _opencv_deps.is_dir():
        raise
    sys.path.append(str(_opencv_deps))
    import cv2

from stereo_goji.draft5_artifact_geometry import (
    ArtifactGeometryError,
    COORDINATE_UNCERTAINTY_PX,
    union_source_bound_artifact_geometry,
)
from stereo_goji.draft5_field_v6_data import (
    CONTEXT_SIZE,
    INPAINT_RADIUS,
    OUTPUT_SIZE,
    Draft5FieldV6DataError,
    _validate_bbox,
    build_artifact_mask,
    crop_zero_pad,
)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVIEWED_STATUSES = {"accepted", "accepted_after_primary_review", "corrected"}


class Draft5ApplicationTestRGBError(ValueError):
    """Raised when a source RGB, review annotation, or geometry binding is invalid."""


@dataclass(frozen=True)
class PreparedApplicationTestRGB:
    ready_rgb: np.ndarray
    artifact_mask: np.ndarray
    metadata: dict[str, Any]


def _require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise Draft5ApplicationTestRGBError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _annotation_source_hash(annotation: Mapping[str, Any]) -> str:
    source_hash = annotation.get("source_image_sha256")
    image_hash = annotation.get("image_sha256")
    if source_hash is not None and image_hash is not None and source_hash != image_hash:
        raise Draft5ApplicationTestRGBError("annotation source/image SHA fields disagree")
    return _require_sha256(
        source_hash if source_hash is not None else image_hash,
        "annotation source_image_sha256",
    )


def _artifact_branch(annotation: Mapping[str, Any]) -> str:
    status = annotation.get("review_status")
    if status == "automatic_rgb_supported":
        return "automatic_rgb_profile"
    if status in _REVIEWED_STATUSES:
        return "reviewed_bbox"
    raise Draft5ApplicationTestRGBError(
        f"review status {status!r} is unresolved or unsupported"
    )


def _apply_extra_geometry(
    source_rgb: np.ndarray,
    artifact_mask: np.ndarray,
    extra_geometry: Mapping[str, Any] | None,
    source_image_sha256: str,
    annotation: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any] | None]:
    if extra_geometry is None:
        return artifact_mask, None
    if not isinstance(extra_geometry, Mapping):
        raise Draft5ApplicationTestRGBError("extra_geometry must be a source-bound mapping")

    geometry_hash = _require_sha256(
        extra_geometry.get("source_image_sha256"), "extra_geometry.source_image_sha256"
    )
    if geometry_hash != source_image_sha256:
        raise Draft5ApplicationTestRGBError("extra geometry source SHA differs from source RGB")
    for field in ("fruit_id", "view", "split", "source_image_path"):
        geometry_value = extra_geometry.get(field)
        annotation_value = annotation.get(field)
        if geometry_value is not None and annotation_value is not None and geometry_value != annotation_value:
            raise Draft5ApplicationTestRGBError(
                f"extra geometry {field} differs from candidate annotation"
            )

    polylines = extra_geometry.get("polylines")
    if not isinstance(polylines, list) or not polylines:
        raise Draft5ApplicationTestRGBError("extra geometry requires observed source polylines")
    try:
        uncertainty = float(extra_geometry.get("coordinate_uncertainty_source_px"))
        stroke_width = float(extra_geometry.get("stroke_width_source_px"))
    except (TypeError, ValueError, OverflowError) as error:
        raise Draft5ApplicationTestRGBError("extra geometry stroke metadata is invalid") from error
    if not math.isfinite(uncertainty) or uncertainty != COORDINATE_UNCERTAINTY_PX:
        raise Draft5ApplicationTestRGBError(
            f"extra geometry uncertainty must be {COORDINATE_UNCERTAINTY_PX} source pixels"
        )
    if not math.isfinite(stroke_width) or stroke_width <= 0:
        raise Draft5ApplicationTestRGBError("extra geometry stroke width must be positive")

    try:
        union, geometry_info = union_source_bound_artifact_geometry(
            source_rgb,
            artifact_mask,
            polylines,
            stroke_width,
            source_image_sha256=source_image_sha256,
            coordinate_uncertainty_px=uncertainty,
        )
    except ArtifactGeometryError as error:
        raise Draft5ApplicationTestRGBError(str(error)) from error
    return union, geometry_info


def prepare_application_test_rgb(
    source_rgb: np.ndarray,
    annotation: Mapping[str, Any],
    *,
    source_image_sha256: str,
    extra_geometry: Mapping[str, Any] | None = None,
) -> PreparedApplicationTestRGB:
    """Build one clean RGB256 view from source RGB and reviewed annotation only.

    The caller verifies the encoded file SHA before decoding and supplies that
    digest here. The annotation SHA must bind to the same source file. No mask,
    weak target, length, or model prediction is accepted by this API.
    """
    if not isinstance(source_rgb, np.ndarray) or source_rgb.dtype != np.uint8 or source_rgb.ndim != 3 or source_rgb.shape[2] != 3:
        raise Draft5ApplicationTestRGBError("source_rgb must be uint8 HWC RGB")
    if not isinstance(annotation, Mapping):
        raise Draft5ApplicationTestRGBError("annotation must be a source-bound mapping")
    source_hash = _require_sha256(source_image_sha256, "source_image_sha256")
    if _annotation_source_hash(annotation) != source_hash:
        raise Draft5ApplicationTestRGBError("annotation source SHA differs from source RGB")

    status = annotation.get("review_status")
    if status == "unresolved":
        raise Draft5ApplicationTestRGBError("unresolved target identity cannot be prepared")
    branch = _artifact_branch(annotation)

    height, width = source_rgb.shape[:2]
    try:
        bbox = _validate_bbox(annotation["bbox_xyxy_exclusive"], width, height)
        artifact_mask, base_artifact_info = build_artifact_mask(source_rgb, dict(annotation))
    except (KeyError, Draft5FieldV6DataError) as error:
        raise Draft5ApplicationTestRGBError(str(error)) from error

    try:
        artifact_union, extra_geometry_info = _apply_extra_geometry(
            source_rgb,
            artifact_mask,
            extra_geometry,
            source_hash,
            annotation,
        )
        if artifact_union.shape != (height, width) or artifact_union.dtype != np.uint8:
            raise Draft5ApplicationTestRGBError("artifact union dimensions or dtype differ from source RGB")
        if not np.isin(np.unique(artifact_union), (0, 255)).all() or not np.any(artifact_union):
            raise Draft5ApplicationTestRGBError("artifact union must be nonempty binary 0/255")
        cleaned = cv2.inpaint(
            source_rgb,
            artifact_union,
            inpaintRadius=INPAINT_RADIUS,
            flags=cv2.INPAINT_TELEA,
        )
    except (ArtifactGeometryError, Draft5FieldV6DataError) as error:
        raise Draft5ApplicationTestRGBError(str(error)) from error

    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    left = center_x - CONTEXT_SIZE // 2
    top = center_y - CONTEXT_SIZE // 2
    rgb_crop, padding = crop_zero_pad(cleaned, left, top, CONTEXT_SIZE)
    ready_rgb = np.asarray(
        Image.fromarray(rgb_crop).resize(
            (OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )

    scale = OUTPUT_SIZE / CONTEXT_SIZE
    source_to_input = [
        [scale, 0.0, -left * scale + (scale - 1.0) / 2.0],
        [0.0, scale, -top * scale + (scale - 1.0) / 2.0],
        [0.0, 0.0, 1.0],
    ]
    input_to_source = [
        [1.0 / scale, 0.0, left + (1.0 / scale - 1.0) / 2.0],
        [0.0, 1.0 / scale, top + (1.0 / scale - 1.0) / 2.0],
        [0.0, 0.0, 1.0],
    ]
    preprocessing = {
        "source_size_wh": [width, height],
        "candidate_bbox_xyxy_exclusive": list(bbox),
        "crop_xyxy_source_pixels": [left, top, left + CONTEXT_SIZE, top + CONTEXT_SIZE],
        "padding_ltrb": padding,
        "context_size": CONTEXT_SIZE,
        "output_size": OUTPUT_SIZE,
        "rgb_resize": "PIL bilinear",
        "rgb_inpaint": {"method": "OpenCV Telea", "radius_px": INPAINT_RADIUS},
        "source_to_input_pixel_center": source_to_input,
        "input_to_source_pixel_center": input_to_source,
        "coordinate_space": "source cropped/screenshot RGB pixel grid; not calibrated camera coordinates",
    }
    metadata = {
        "schema_version": "draft5_application_test_rgb_view_v1",
        "fruit_id": annotation.get("fruit_id"),
        "view": annotation.get("view"),
        "split": annotation.get("split"),
        "review_token": annotation.get("review_token"),
        "source_image_path": annotation.get("source_image_path"),
        "source_image_sha256": source_hash,
        "annotation_review_status": status,
        "artifact_branch": branch,
        "artifact": base_artifact_info,
        "extra_geometry": extra_geometry_info,
        "artifact_mask_pixels_sha256": hashlib.sha256(artifact_union.tobytes()).hexdigest(),
        "artifact_mask_nonzero_pixels": int(np.count_nonzero(artifact_union)),
        "preprocessing": preprocessing,
        "ready_rgb_pixels_sha256": hashlib.sha256(ready_rgb.tobytes()).hexdigest(),
    }
    return PreparedApplicationTestRGB(
        ready_rgb=ready_rgb,
        artifact_mask=artifact_union,
        metadata=metadata,
    )
