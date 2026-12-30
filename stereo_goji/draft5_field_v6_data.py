"""Deterministic preparation of reviewed weak-mask inputs for draft5 field v6."""

from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np
from PIL import Image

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


EXPECTED_VISIBLE_SOURCE_SHA256 = "76ef748cf8f53377048e48049bacddd0b0646ba980a6f07bc0697364ac05a17c"
EXPECTED_VISIBLE_FUNCTIONS_SNAPSHOT_SHA256 = "c4d7fe8eb14bb9050f4a908cd48c68d33046c8ce4bb04b0374496e2afc172208"
VISIBLE_FUNCTION_NAMES = (
    "_inpaint_annotation_frame",
    "_select_target_components",
    "_fill_small_highlight_holes",
    "generate_visible_fruit_mask",
)
CONTEXT_SIZE = 512
OUTPUT_SIZE = 256
INPAINT_RADIUS = 5
ARTIFACT_PROFILE_MARGIN = 2


class Draft5FieldV6DataError(ValueError):
    """Raised when a frozen input or prepared weak target is inconsistent."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_weak_generator(
    source_path: Path,
    *,
    expected_source_sha256: str = EXPECTED_VISIBLE_SOURCE_SHA256,
    expected_snapshot_sha256: str = EXPECTED_VISIBLE_FUNCTIONS_SNAPSHOT_SHA256,
) -> tuple[Callable, str, str, str]:
    """AST-load only the old numeric mask functions, with rectangle detection disabled."""
    source_path = Path(source_path)
    source_sha256 = sha256_file(source_path)
    if source_sha256 != expected_source_sha256:
        raise Draft5FieldV6DataError("legacy visible-mask source hash changed")
    parsed = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    selected = [
        node for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name in VISIBLE_FUNCTION_NAMES
    ]
    names = {node.name for node in selected}
    if names != set(VISIBLE_FUNCTION_NAMES):
        raise Draft5FieldV6DataError(f"legacy weak generator functions missing: {sorted(set(VISIBLE_FUNCTION_NAMES)-names)}")
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    snapshot = "from __future__ import annotations\n\n" + "\n\n".join(ast.unparse(node) for node in selected) + "\n"
    snapshot_sha256 = sha256_bytes(snapshot.encode("utf-8"))
    if snapshot_sha256 != expected_snapshot_sha256:
        raise Draft5FieldV6DataError("AST-extracted weak generator snapshot differs from audited source")

    def forbidden_detector(_image):
        raise Draft5FieldV6DataError("weak generator attempted automatic rectangle detection")

    namespace = {"np": np, "cv2": cv2, "Image": Image, "detect_annotation_rectangle": forbidden_detector}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace["generate_visible_fruit_mask"], source_sha256, snapshot, snapshot_sha256


def _validate_bbox(bbox: list[int] | tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    if len(bbox) != 4:
        raise Draft5FieldV6DataError("candidate bbox must have four coordinates")
    x1, y1, x2, y2 = (int(value) for value in bbox)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise Draft5FieldV6DataError(f"candidate bbox is outside source image: {bbox}")
    return x1, y1, x2, y2


def _profile_interval(profile: dict, side: str) -> tuple[int, int]:
    offsets = profile.get("support_offsets")
    coordinate = profile.get("detected_coordinate")
    if not isinstance(offsets, (list, tuple)) or len(offsets) != 2 or coordinate is None:
        raise Draft5FieldV6DataError(f"automatic {side} support interval is incomplete")
    if int(offsets[1]) < int(offsets[0]):
        raise Draft5FieldV6DataError(f"automatic {side} support interval is reversed")
    start = int(coordinate) + int(offsets[0]) - ARTIFACT_PROFILE_MARGIN
    end_inclusive = int(coordinate) + int(offsets[1]) + ARTIFACT_PROFILE_MARGIN
    return start, end_inclusive


def build_automatic_artifact_mask(
    shape_hw: tuple[int, int], annotation: dict
) -> tuple[np.ndarray, dict]:
    """Rasterize the four accepted absolute RGB profile bands with the fixed 2px margin."""
    height, width = (int(shape_hw[0]), int(shape_hw[1]))
    x1, y1, x2, y2 = _validate_bbox(annotation["bbox_xyxy_exclusive"], width, height)
    supports = annotation.get("rgb_profile_supports")
    expected_sides = {"top", "bottom", "left", "right"}
    if not isinstance(supports, dict) or set(supports) != expected_sides:
        raise Draft5FieldV6DataError("automatic view lacks all four frozen RGB profile supports")
    top0, top1 = _profile_interval(supports["top"], "top")
    bottom0, bottom1 = _profile_interval(supports["bottom"], "bottom")
    left0, left1 = _profile_interval(supports["left"], "left")
    right0, right1 = _profile_interval(supports["right"], "right")

    y_start = max(0, min(y1, top0))
    y_end = min(height - 1, max(y2 - 1, bottom1))
    x_start = max(0, min(x1, left0))
    x_end = min(width - 1, max(x2 - 1, right1))
    clipped = {
        "top": [max(0, top0), min(height - 1, top1)],
        "bottom": [max(0, bottom0), min(height - 1, bottom1)],
        "left": [max(0, left0), min(width - 1, left1)],
        "right": [max(0, right0), min(width - 1, right1)],
    }
    if any(bounds[1] < bounds[0] for bounds in clipped.values()):
        raise Draft5FieldV6DataError("automatic RGB profile band falls outside source image")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[clipped["top"][0] : clipped["top"][1] + 1, x_start : x_end + 1] = 255
    mask[clipped["bottom"][0] : clipped["bottom"][1] + 1, x_start : x_end + 1] = 255
    mask[y_start : y_end + 1, clipped["left"][0] : clipped["left"][1] + 1] = 255
    mask[y_start : y_end + 1, clipped["right"][0] : clipped["right"][1] + 1] = 255
    if not np.any(mask):
        raise Draft5FieldV6DataError("automatic artifact mask is empty")
    return mask, {
        "source": "accepted absolute RGB profile supports",
        "profile_supports": supports,
        "fixed_outer_margin_px": ARTIFACT_PROFILE_MARGIN,
        "rasterized_support_intervals_inclusive": clipped,
        "mask_nonzero_pixels": int(np.count_nonzero(mask)),
        "mask_selection_used_mask": False,
    }


def build_reviewed_artifact_mask(
    rgb: np.ndarray, annotation: dict
) -> tuple[np.ndarray, dict]:
    """Select red pixels inside reviewed ROI/cleanup geometry bands, then dilate once by 5x5."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise Draft5FieldV6DataError("reviewed artifact builder requires uint8 HWC RGB")
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = _validate_bbox(annotation["bbox_xyxy_exclusive"], width, height)
    width_estimate = float(annotation.get("stroke_width_px_estimate") or 0)
    uncertainty_raw = annotation.get("coordinate_uncertainty_px")
    if isinstance(uncertainty_raw, dict):
        uncertainty = max(float(value) for value in uncertainty_raw.values())
    else:
        uncertainty = float(uncertainty_raw or 0)
    if width_estimate <= 0 or uncertainty < 0:
        raise Draft5FieldV6DataError("reviewed artifact band lacks valid stroke width or coordinate uncertainty")
    thickness = max(1, int(math.ceil(width_estimate + 2.0 * uncertainty)))
    geometry = np.zeros((height, width), dtype=np.uint8)
    corners = ((x1, y1), (x2 - 1, y1), (x2 - 1, y2 - 1), (x1, y2 - 1))
    for index in range(4):
        cv2.line(geometry, corners[index], corners[(index + 1) % 4], 255, thickness=thickness, lineType=cv2.LINE_8)

    def add_polylines(polyline, label):
        if not isinstance(polyline, list) or len(polyline) < 2:
            raise Draft5FieldV6DataError(f"reviewed {label} polyline must have at least two points")
        points = [(int(point[0]), int(point[1])) for point in polyline]
        if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
            raise Draft5FieldV6DataError(f"reviewed {label} polyline leaves the source image")
        for first, second in zip(points, points[1:]):
            cv2.line(geometry, first, second, 255, thickness=thickness, lineType=cv2.LINE_8)

    polylines = annotation.get("artifact_polylines_if_fragmented") or []
    for polyline in polylines:
        add_polylines(polyline, "artifact")

    raw_cleanup_hints = annotation.get("cleanup_geometry_hints") or []
    cleanup_descriptions = []
    if isinstance(raw_cleanup_hints, str):
        cleanup_descriptions.append(raw_cleanup_hints)
        cleanup_hints = []
    elif isinstance(raw_cleanup_hints, list):
        cleanup_hints = []
        for hint in raw_cleanup_hints:
            if isinstance(hint, str):
                cleanup_descriptions.append(hint)
            else:
                cleanup_hints.append(hint)
    else:
        raise Draft5FieldV6DataError("cleanup_geometry_hints must be a description string or list of coordinate polylines")
    description_field = annotation.get("cleanup_geometry_status")
    if isinstance(description_field, str) and description_field:
        cleanup_descriptions.append(description_field)
    cleanup_polylines_used = []
    for hint in cleanup_hints:
        # Descriptive strings in older review records are provenance only, not geometry.
        add_polylines(hint, "cleanup geometry")
        cleanup_polylines_used.append(hint)

    signed = rgb.astype(np.int16)
    observed_red = ((signed[:, :, 0] - signed[:, :, 1]) >= 30) & ((signed[:, :, 0] - signed[:, :, 2]) >= 30)
    selected = ((geometry > 0) & observed_red).astype(np.uint8)
    selected_before_dilation = int(np.count_nonzero(selected))
    if selected_before_dilation == 0:
        raise Draft5FieldV6DataError("reviewed artifact geometry contains no signed-RGB red support")
    selected = cv2.dilate(selected, np.ones((5, 5), dtype=np.uint8), iterations=1)
    artifact = (selected * 255).astype(np.uint8)
    return artifact, {
        "source": "reviewed bbox and observed artifact polylines as geometry; signed-RGB red support",
        "geometry_style": annotation.get("source_visible_frame_style"),
        "bbox_xyxy_exclusive": [x1, y1, x2, y2],
        "artifact_polylines_if_fragmented": polylines,
        "cleanup_geometry_hints": raw_cleanup_hints,
        "cleanup_geometry_polylines_used": cleanup_polylines_used,
        "cleanup_geometry_description": " ".join(cleanup_descriptions),
        "cleanup_geometry_hint_semantics": "coordinate polylines expand search bands; text notes are provenance only",
        "visual_stroke_width_px_estimate": width_estimate,
        "coordinate_uncertainty_px": uncertainty_raw,
        "search_band_thickness_px": thickness,
        "signed_rgb_rule": "int16 R-G>=30 and R-B>=30",
        "selected_before_dilation_pixels": selected_before_dilation,
        "dilation_kernel": [5, 5],
        "dilation_iterations": 1,
        "mask_nonzero_pixels": int(np.count_nonzero(artifact)),
        "fragmented_unobserved_connections_filled": False,
        "mask_selection_used_mask": False,
    }


def build_artifact_mask(rgb: np.ndarray, annotation: dict) -> tuple[np.ndarray, dict]:
    if annotation.get("review_status") == "automatic_rgb_supported":
        return build_automatic_artifact_mask(rgb.shape[:2], annotation)
    if annotation.get("review_status") not in {"accepted", "accepted_after_primary_review", "corrected"}:
        raise Draft5FieldV6DataError(f"unresolved candidate annotation: {annotation.get('review_status')!r}")
    return build_reviewed_artifact_mask(rgb, annotation)


def crop_zero_pad(array: np.ndarray, left: int, top: int, size: int = CONTEXT_SIZE) -> tuple[np.ndarray, dict]:
    height, width = array.shape[:2]
    right = left + size
    bottom = top + size
    if array.ndim == 2:
        crop = np.zeros((size, size), dtype=array.dtype)
    else:
        crop = np.zeros((size, size, array.shape[2]), dtype=array.dtype)
    source_left = max(0, left)
    source_top = max(0, top)
    source_right = min(width, right)
    source_bottom = min(height, bottom)
    if source_right > source_left and source_bottom > source_top:
        dest_left = source_left - left
        dest_top = source_top - top
        crop[dest_top : dest_top + source_bottom - source_top, dest_left : dest_left + source_right - source_left] = array[
            source_top:source_bottom, source_left:source_right
        ]
    padding = {
        "left": max(0, -left),
        "top": max(0, -top),
        "right": max(0, right - width),
        "bottom": max(0, bottom - height),
    }
    return crop, padding


def prepare_ready_arrays(
    source_rgb: np.ndarray,
    weak_mask: np.ndarray,
    artifact_mask: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    """Apply artifact inpaint and the fixed 512-zero-pad/256 resize to RGB and target."""
    if source_rgb.dtype != np.uint8 or source_rgb.ndim != 3 or source_rgb.shape[2] != 3:
        raise Draft5FieldV6DataError("source RGB must be uint8 HWC")
    expected_hw = source_rgb.shape[:2]
    if weak_mask.shape != expected_hw or weak_mask.dtype != np.uint8:
        raise Draft5FieldV6DataError("weak target dimensions or dtype differ from source RGB")
    if artifact_mask.shape != expected_hw or artifact_mask.dtype != np.uint8:
        raise Draft5FieldV6DataError("artifact mask dimensions or dtype differ from source RGB")
    if not np.isin(np.unique(weak_mask), (0, 255)).all() or not np.any(weak_mask):
        raise Draft5FieldV6DataError("weak target must be nonempty binary 0/255")
    if not np.isin(np.unique(artifact_mask), (0, 255)).all() or not np.any(artifact_mask):
        raise Draft5FieldV6DataError("artifact mask must be nonempty binary 0/255")
    height, width = expected_hw
    x1, y1, x2, y2 = _validate_bbox(bbox, width, height)
    cleaned = cv2.inpaint(source_rgb, artifact_mask, inpaintRadius=INPAINT_RADIUS, flags=cv2.INPAINT_TELEA)
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    left = center_x - CONTEXT_SIZE // 2
    top = center_y - CONTEXT_SIZE // 2
    rgb_crop, padding = crop_zero_pad(cleaned, left, top, CONTEXT_SIZE)
    mask_crop, _ = crop_zero_pad(weak_mask, left, top, CONTEXT_SIZE)
    ready_rgb = np.asarray(Image.fromarray(rgb_crop).resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    ready_mask = np.asarray(Image.fromarray(mask_crop).resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.NEAREST), dtype=np.uint8)
    if not np.isin(np.unique(ready_mask), (0, 255)).all() or not np.any(ready_mask):
        raise Draft5FieldV6DataError("weak target is empty or nonbinary after fixed crop/resize")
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
    metadata = {
        "source_size_wh": [width, height],
        "candidate_bbox_xyxy_exclusive": [x1, y1, x2, y2],
        "crop_xyxy_source_pixels": [left, top, left + CONTEXT_SIZE, top + CONTEXT_SIZE],
        "padding_ltrb": padding,
        "context_size": CONTEXT_SIZE,
        "output_size": OUTPUT_SIZE,
        "rgb_resize": "PIL bilinear",
        "weak_mask_resize": "PIL nearest",
        "rgb_inpaint": {"method": "OpenCV Telea", "radius_px": INPAINT_RADIUS},
        "source_to_input_pixel_center": source_to_input,
        "input_to_source_pixel_center": input_to_source,
        "coordinate_space": "source cropped/screenshot RGB pixel grid; not calibrated camera coordinates",
    }
    return ready_rgb, ready_mask, metadata, cleaned
