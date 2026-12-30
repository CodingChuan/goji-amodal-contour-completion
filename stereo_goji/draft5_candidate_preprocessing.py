"""RGB-only fixed-context preprocessing for draft5 mask pretraining.

The rectangle detector is statically extracted from
``stereo_goji/occlusion_baseline.py`` (source SHA-256 recorded below). The
frame-removal mask estimates stroke support from RGB profiles along each long
edge, using fixed thresholds and limits. Telea inpainting remains at radius 5.
This module does not import the legacy module because it also loads
spreadsheet and pilot-analysis dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

# The project keeps the compatible OpenCV wheel in a local dependency folder.
# Import NumPy first so that its NumPy 2 wheel cannot shadow the system NumPy.
try:
    import cv2
except ModuleNotFoundError as error:  # pragma: no cover - depends on host setup
    if error.name != "cv2":
        raise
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

from PIL import Image


LEGACY_DETECTOR_SOURCE = "stereo_goji/occlusion_baseline.py"
LEGACY_DETECTOR_SOURCE_SHA256 = "75f3d6455d91792bc7c0e5c20787ecc110d56fb7add9463d6cb49b25b41170b7"
CONTEXT_SIZE = 512
OUTPUT_SIZE = 256
INPAINT_RADIUS = 5
FRAME_PROFILE_SEARCH_HALF_WIDTH = 24
FRAME_PROFILE_COVERAGE = 0.60
FRAME_PROFILE_MAX_COMPONENT_WIDTH = 24
FRAME_PROFILE_OUTER_MARGIN = 2
FRAME_PROFILE_RED_MINIMUM = 210
FRAME_PROFILE_RED_GREEN_DIFFERENCE = 100
FRAME_PROFILE_RED_BLUE_DIFFERENCE = 100


@dataclass(frozen=True)
class PreparedCandidate:
    rgb: np.ndarray
    mask: np.ndarray
    metadata: dict


def _group_axis_lines(lines: list[tuple[int, int, int]], tolerance: int = 6):
    groups: list[dict[str, float]] = []
    for position, start, end in sorted(lines):
        if not groups or position - groups[-1]["position_max"] > tolerance:
            groups.append(
                {
                    "position_sum": float(position),
                    "position_count": 1.0,
                    "position_max": float(position),
                    "start": float(start),
                    "end": float(end),
                }
            )
        else:
            group = groups[-1]
            group["position_sum"] += position
            group["position_count"] += 1
            group["position_max"] = position
            group["start"] = min(group["start"], start)
            group["end"] = max(group["end"], end)
    return [
        (
            int(round(group["position_sum"] / group["position_count"])),
            int(group["start"]),
            int(group["end"]),
        )
        for group in groups
    ]


def _select_parallel_pair(groups, minimum_separation: int):
    best = None
    best_score = -np.inf
    for first_index, first in enumerate(groups):
        for second in groups[first_index + 1 :]:
            separation = second[0] - first[0]
            if separation < minimum_separation:
                continue
            first_length = first[2] - first[1]
            second_length = second[2] - second[1]
            overlap = max(0, min(first[2], second[2]) - max(first[1], second[1]))
            overlap_ratio = overlap / max(1, min(first_length, second_length))
            if overlap_ratio < 0.55:
                continue
            score = min(first_length, second_length) + 0.1 * separation
            if score > best_score:
                best = (first, second)
                best_score = score
    return best


def _detect_rectangle_with_config(
    image: Image.Image,
    red_minimum: int,
    channel_difference: int,
    hough_threshold: int,
    minimum_line_length: int,
    maximum_line_gap: int,
    angle_tolerance: int,
    horizontal_separation: int,
    vertical_separation: int,
) -> tuple[int, int, int, int]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red = (
        (rgb[:, :, 0] >= red_minimum)
        & (rgb[:, :, 0] - rgb[:, :, 1] >= channel_difference)
        & (rgb[:, :, 0] - rgb[:, :, 2] >= channel_difference)
    ).astype(np.uint8)
    detected = cv2.HoughLinesP(
        red * 255,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=minimum_line_length,
        maxLineGap=maximum_line_gap,
    )
    horizontal = []
    vertical = []
    if detected is not None:
        for x_start, y_start, x_end, y_end in detected[:, 0]:
            if abs(y_end - y_start) <= angle_tolerance and abs(x_end - x_start) >= minimum_line_length:
                horizontal.append(
                    ((y_start + y_end) // 2, min(x_start, x_end), max(x_start, x_end))
                )
            if abs(x_end - x_start) <= angle_tolerance and abs(y_end - y_start) >= minimum_line_length:
                vertical.append(
                    ((x_start + x_end) // 2, min(y_start, y_end), max(y_start, y_end))
                )
    horizontal_pair = _select_parallel_pair(
        _group_axis_lines(horizontal), horizontal_separation
    )
    vertical_pair = _select_parallel_pair(_group_axis_lines(vertical), vertical_separation)
    if horizontal_pair is None and vertical_pair is None:
        raise ValueError("No complete red annotation rectangle was detected")

    if horizontal_pair is not None:
        left = round((horizontal_pair[0][1] + horizontal_pair[1][1]) / 2)
        right = round((horizontal_pair[0][2] + horizontal_pair[1][2]) / 2)
    else:
        left = vertical_pair[0][0]
        right = vertical_pair[1][0]
    if vertical_pair is not None:
        top = round((vertical_pair[0][1] + vertical_pair[1][1]) / 2)
        bottom = round((vertical_pair[0][2] + vertical_pair[1][2]) / 2)
    else:
        top = horizontal_pair[0][0]
        bottom = horizontal_pair[1][0]
    if right - left < 20 or bottom - top < 20:
        raise ValueError("Detected annotation rectangle is too small")
    return left, top, right + 1, bottom + 1


def _cluster_positions(positions: list[int], tolerance: int = 6) -> list[int]:
    clusters: list[list[int]] = []
    for position in sorted(positions):
        if not clusters or position - clusters[-1][-1] > tolerance:
            clusters.append([position])
        else:
            clusters[-1].append(position)
    return [round(sum(cluster) / len(cluster)) for cluster in clusters]


def _closed_rectangle_candidate(image: Image.Image, configuration, tier: int):
    (
        red_minimum,
        channel_difference,
        hough_threshold,
        minimum_line_length,
        maximum_line_gap,
        angle_tolerance,
        _,
        _,
    ) = configuration
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red = (
        (rgb[:, :, 0] >= red_minimum)
        & (rgb[:, :, 0] - rgb[:, :, 1] >= channel_difference)
        & (rgb[:, :, 0] - rgb[:, :, 2] >= channel_difference)
    ).astype(np.uint8)
    detected = cv2.HoughLinesP(
        red * 255,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=minimum_line_length,
        maxLineGap=maximum_line_gap,
    )
    horizontal_positions = []
    vertical_positions = []
    if detected is not None:
        for x_start, y_start, x_end, y_end in detected[:, 0]:
            if abs(y_end - y_start) <= angle_tolerance and abs(x_end - x_start) >= minimum_line_length:
                horizontal_positions.append((y_start + y_end) // 2)
            if abs(x_end - x_start) <= angle_tolerance and abs(y_end - y_start) >= minimum_line_length:
                vertical_positions.append((x_start + x_end) // 2)

    horizontal_positions = _cluster_positions(horizontal_positions)
    vertical_positions = _cluster_positions(vertical_positions)
    image_height, image_width = red.shape
    best = None
    border_band = 4

    def horizontal_coverage(y: int, left: int, right: int) -> float:
        return max(
            float(np.mean(red[min(max(0, y + offset), image_height - 1), left:right]))
            for offset in range(-border_band, border_band + 1)
        )

    def vertical_coverage(x: int, top: int, bottom: int) -> float:
        return max(
            float(np.mean(red[top:bottom, min(max(0, x + offset), image_width - 1)]))
            for offset in range(-border_band, border_band + 1)
        )

    for top, bottom in combinations(horizontal_positions, 2):
        height = bottom - top
        if height < 60 or height > image_height * 0.9:
            continue
        for left, right in combinations(vertical_positions, 2):
            width = right - left
            if width < 40 or width > image_width * 0.7:
                continue
            coverages = (
                horizontal_coverage(top, left, right),
                horizontal_coverage(bottom, left, right),
                vertical_coverage(left, top, bottom),
                vertical_coverage(right, top, bottom),
            )
            probe = 30
            right_end = min(image_width, right + probe)
            left_start = max(0, left - probe)
            bottom_end = min(image_height, bottom + probe)
            top_start = max(0, top - probe)
            continues_right = right_end > right and min(
                horizontal_coverage(top, right, right_end),
                horizontal_coverage(bottom, right, right_end),
            ) > 0.5
            continues_left = left > left_start and min(
                horizontal_coverage(top, left_start, left),
                horizontal_coverage(bottom, left_start, left),
            ) > 0.5
            continues_bottom = bottom_end > bottom and min(
                vertical_coverage(left, bottom, bottom_end),
                vertical_coverage(right, bottom, bottom_end),
            ) > 0.5
            continues_top = top > top_start and min(
                vertical_coverage(left, top_start, top),
                vertical_coverage(right, top_start, top),
            ) > 0.5
            if any((continues_right, continues_left, continues_bottom, continues_top)):
                continue
            mean_coverage = float(np.mean(coverages))
            if mean_coverage < 0.35 or sum(value > 0.45 for value in coverages) < 3:
                continue
            centrality = (
                ((left + right) / 2 - image_width / 2) ** 2 / image_width**2
                + ((top + bottom) / 2 - image_height / 2) ** 2 / image_height**2
            )
            score = 2 * min(coverages) + mean_coverage - 0.05 * centrality - 0.01 * tier
            candidate = (score, (left, top, right + 1, bottom + 1))
            if best is None or candidate[0] > best[0]:
                best = candidate
    return best


def detect_annotation_rectangle(image: Image.Image) -> tuple[int, int, int, int]:
    """Detect the complete red annotation rectangle using RGB pixels only."""
    configurations = (
        (210, 100, 25, 40, 15, 3, 60, 50),
        (190, 80, 15, 20, 15, 3, 30, 25),
        (170, 60, 12, 20, 20, 4, 30, 25),
    )
    rgb_image = image.convert("RGB")
    closed_candidates = [
        candidate
        for tier, configuration in enumerate(configurations)
        if (candidate := _closed_rectangle_candidate(rgb_image, configuration, tier)) is not None
    ]
    if closed_candidates:
        return max(closed_candidates, key=lambda candidate: candidate[0])[1]

    for configuration in configurations:
        try:
            return _detect_rectangle_with_config(rgb_image, *configuration)
        except ValueError:
            continue
    raise ValueError("No complete red annotation rectangle was detected")


def _nearest_profile_support_component(
    coverage: list[float], side: str
) -> tuple[int, int]:
    """Select the unique nearest continuous RGB support run around offset 0."""
    active = [value >= FRAME_PROFILE_COVERAGE for value in coverage]
    offset_min = -FRAME_PROFILE_SEARCH_HALF_WIDTH
    runs = []
    run_start = None
    for index, supported in enumerate(active + [False]):
        if supported and run_start is None:
            run_start = index
        elif not supported and run_start is not None:
            runs.append((run_start + offset_min, index - 1 + offset_min))
            run_start = None
    if not runs:
        raise ValueError(f"No RGB annotation support found for {side} frame edge")

    def distance_to_detected_side(run: tuple[int, int]) -> int:
        start, end = run
        if start <= 0 <= end:
            return 0
        return min(abs(start), abs(end))

    distances = [distance_to_detected_side(run) for run in runs]
    nearest_distance = min(distances)
    nearest_runs = [run for run, distance in zip(runs, distances) if distance == nearest_distance]
    if len(nearest_runs) != 1:
        raise ValueError(f"Equidistant RGB annotation support components for {side} frame edge")
    start, end = nearest_runs[0]
    search = FRAME_PROFILE_SEARCH_HALF_WIDTH
    if start <= -search or end >= search:
        raise ValueError(f"RGB annotation support touches profile search boundary for {side} frame edge")
    width = end - start + 1
    if width > FRAME_PROFILE_MAX_COMPONENT_WIDTH:
        raise ValueError(f"RGB annotation support wider than {FRAME_PROFILE_MAX_COMPONENT_WIDTH}px for {side} frame edge")
    return start, end


def _profile_edge_support(
    red_support: np.ndarray,
    axis: str,
    detected_coordinate: int,
    along_start: int,
    along_end: int,
    side: str,
) -> dict:
    """Estimate one frame stroke from RGB coverage along its long edge."""
    length = along_end - along_start
    if length <= 0:
        raise ValueError(f"Insufficient untrimmed samples for {side} frame edge")
    h, w = red_support.shape
    coverage = []
    for offset in range(-FRAME_PROFILE_SEARCH_HALF_WIDTH, FRAME_PROFILE_SEARCH_HALF_WIDTH + 1):
        coordinate = detected_coordinate + offset
        if axis == "row":
            fraction = (
                float(red_support[coordinate, along_start:along_end].mean())
                if 0 <= coordinate < h
                else 0.0
            )
        else:
            fraction = (
                float(red_support[along_start:along_end, coordinate].mean())
                if 0 <= coordinate < w
                else 0.0
            )
        coverage.append(fraction)

    support_start, support_end = _nearest_profile_support_component(coverage, side)
    absolute_start = detected_coordinate + support_start - FRAME_PROFILE_OUTER_MARGIN
    absolute_end = detected_coordinate + support_end + FRAME_PROFILE_OUTER_MARGIN
    return {
        "detected_coordinate": int(detected_coordinate),
        "normal_axis": "y" if axis == "row" else "x",
        "search_offsets": [
            -FRAME_PROFILE_SEARCH_HALF_WIDTH,
            FRAME_PROFILE_SEARCH_HALF_WIDTH,
        ],
        "sample_span": [int(along_start), int(along_end)],
        "support_offsets": [int(support_start), int(support_end)],
        "support_interval_pixels": [int(absolute_start), int(absolute_end)],
        "outer_margin_pixels": FRAME_PROFILE_OUTER_MARGIN,
        "coverage_threshold": FRAME_PROFILE_COVERAGE,
        "coverage_by_offset": [float(value) for value in coverage],
    }


def _rectangle_inpaint_mask(
    rgb: np.ndarray, rectangle: tuple[int, int, int, int]
) -> tuple[np.ndarray, dict]:
    """Build a common RGB-profile ring without consulting the target mask."""
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = rectangle
    width_px = x2 - x1
    height_px = y2 - y1
    horizontal_trim = max(8, math.ceil(0.10 * width_px))
    vertical_trim = max(8, math.ceil(0.10 * height_px))

    signed_rgb = rgb.astype(np.int16)
    red_support = (
        (signed_rgb[:, :, 0] >= FRAME_PROFILE_RED_MINIMUM)
        & (signed_rgb[:, :, 0] - signed_rgb[:, :, 1] >= FRAME_PROFILE_RED_GREEN_DIFFERENCE)
        & (signed_rgb[:, :, 0] - signed_rgb[:, :, 2] >= FRAME_PROFILE_RED_BLUE_DIFFERENCE)
    )
    profiles = {
        "top": _profile_edge_support(
            red_support,
            "row",
            y1,
            x1 + horizontal_trim,
            x2 - horizontal_trim,
            "top",
        ),
        "bottom": _profile_edge_support(
            red_support,
            "row",
            y2 - 1,
            x1 + horizontal_trim,
            x2 - horizontal_trim,
            "bottom",
        ),
        "left": _profile_edge_support(
            red_support,
            "column",
            x1,
            y1 + vertical_trim,
            y2 - vertical_trim,
            "left",
        ),
        "right": _profile_edge_support(
            red_support,
            "column",
            x2 - 1,
            y1 + vertical_trim,
            y2 - vertical_trim,
            "right",
        ),
    }

    top_start, top_end = profiles["top"]["support_interval_pixels"]
    bottom_start, bottom_end = profiles["bottom"]["support_interval_pixels"]
    left_start, left_end = profiles["left"]["support_interval_pixels"]
    right_start, right_end = profiles["right"]["support_interval_pixels"]
    x_start = max(0, min(x1, left_start))
    x_end = min(width - 1, max(x2 - 1, right_end))
    y_start = max(0, min(y1, top_start))
    y_end = min(height - 1, max(y2 - 1, bottom_end))

    inpaint_mask = np.zeros((height, width), dtype=np.uint8)
    inpaint_mask[max(0, top_start) : min(height, top_end + 1), x_start : x_end + 1] = 255
    inpaint_mask[max(0, bottom_start) : min(height, bottom_end + 1), x_start : x_end + 1] = 255
    inpaint_mask[y_start : y_end + 1, max(0, left_start) : min(width, left_end + 1)] = 255
    inpaint_mask[y_start : y_end + 1, max(0, right_start) : min(width, right_end + 1)] = 255

    metadata = {
        "method": "RGB long-edge stroke profile",
        "search_half_width_pixels": FRAME_PROFILE_SEARCH_HALF_WIDTH,
        "red_pixel_rule": {
            "r_minimum": FRAME_PROFILE_RED_MINIMUM,
            "r_minus_g_minimum": FRAME_PROFILE_RED_GREEN_DIFFERENCE,
            "r_minus_b_minimum": FRAME_PROFILE_RED_BLUE_DIFFERENCE,
            "arithmetic": "signed int16",
        },
        "side_endpoint_trim_pixels": {
            "horizontal": horizontal_trim,
            "vertical": vertical_trim,
        },
        "coverage_threshold": FRAME_PROFILE_COVERAGE,
        "maximum_component_width_pixels": FRAME_PROFILE_MAX_COMPONENT_WIDTH,
        "outer_margin_pixels": FRAME_PROFILE_OUTER_MARGIN,
        "side_supports": profiles,
        "joined_outer_extents_xyxy": [x_start, y_start, x_end + 1, y_end + 1],
    }
    return inpaint_mask, metadata


def _crop_with_zero_padding(array: np.ndarray, left: int, top: int, size: int) -> np.ndarray:
    height, width = array.shape[:2]
    if array.ndim == 2:
        crop = np.zeros((size, size), dtype=array.dtype)
    else:
        crop = np.zeros((size, size, array.shape[2]), dtype=array.dtype)
    source_left = max(0, left)
    source_top = max(0, top)
    source_right = min(width, left + size)
    source_bottom = min(height, top + size)
    if source_right > source_left and source_bottom > source_top:
        target_left = source_left - left
        target_top = source_top - top
        target_right = target_left + (source_right - source_left)
        target_bottom = target_top + (source_bottom - source_top)
        crop[target_top:target_bottom, target_left:target_right] = array[
            source_top:source_bottom, source_left:source_right
        ]
    return crop


def _validate_binary_mask(mask: Image.Image, expected_size: tuple[int, int]) -> np.ndarray:
    if mask.size != expected_size:
        raise ValueError(
            "Mask dimensions must match RGB image dimensions: "
            f"mask={mask.size}, image={expected_size}"
        )
    target = np.asarray(mask)
    if target.ndim != 2:
        raise ValueError("Mask must be a single-channel binary PIL image")
    if mask.mode == "1":
        target = target.astype(np.uint8) * 255
    else:
        values = np.unique(target)
        if not np.isin(values, (0, 255)).all():
            raise ValueError("Mask pixels must be binary values 0 or 255")
        target = target.astype(np.uint8, copy=False)
    return target


def prepare_candidate(image: Image.Image, mask: Image.Image) -> PreparedCandidate:
    """Prepare one RGB view and supplied mask with a fixed red-box-centered crop.

    Crop selection depends on RGB only. Coordinates refer to the source image's
    pixel grid, not calibrated or original camera coordinates.
    """
    if not isinstance(image, Image.Image) or not isinstance(mask, Image.Image):
        raise TypeError("image and mask must be PIL.Image.Image instances")
    source_width, source_height = image.size
    rgb_image = image.convert("RGB")
    rgb_source = np.asarray(rgb_image, dtype=np.uint8)
    mask_source = _validate_binary_mask(mask, image.size)

    rectangle = detect_annotation_rectangle(rgb_image)
    x1, y1, x2, y2 = rectangle
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    left = center_x - CONTEXT_SIZE // 2
    top = center_y - CONTEXT_SIZE // 2
    right = left + CONTEXT_SIZE
    bottom = top + CONTEXT_SIZE

    inpaint_mask, inpaint_metadata = _rectangle_inpaint_mask(rgb_source, rectangle)
    cleaned_rgb = cv2.inpaint(
        rgb_source, inpaint_mask, inpaintRadius=INPAINT_RADIUS, flags=cv2.INPAINT_TELEA
    )
    rgb_crop = _crop_with_zero_padding(cleaned_rgb, left, top, CONTEXT_SIZE)
    mask_crop = _crop_with_zero_padding(mask_source, left, top, CONTEXT_SIZE)
    if not np.any(mask_crop):
        raise ValueError("Supplied mask is empty inside the RGB-selected crop")

    rgb_output = np.asarray(
        Image.fromarray(rgb_crop).resize(
            (OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    mask_output = np.asarray(
        Image.fromarray(mask_crop).resize(
            (OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.NEAREST
        ),
        dtype=np.uint8,
    )
    if not np.any(mask_output):
        raise ValueError("Supplied mask became empty after resizing the RGB-selected crop")

    # PIL's resize maps pixel centers by (x + 0.5) * scale - 0.5.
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
        "source_size_wh": [source_width, source_height],
        "source_rgb_pixels_sha256": hashlib.sha256(rgb_source.tobytes()).hexdigest(),
        "source_mask_pixels_sha256": hashlib.sha256(mask_source.tobytes()).hexdigest(),
        "rgb_rectangle_xyxy": list(rectangle),
        "crop_xyxy_source_pixels": [left, top, right, bottom],
        "padding_ltrb": {
            "left": max(0, -left),
            "top": max(0, -top),
            "right": max(0, right - source_width),
            "bottom": max(0, bottom - source_height),
        },
        "context_size": CONTEXT_SIZE,
        "output_size": OUTPUT_SIZE,
        "resize": {"rgb": "PIL bilinear", "mask": "PIL nearest"},
        "inpaint": {**inpaint_metadata, "telea_radius_pixels": INPAINT_RADIUS},
        "source_to_input_pixel_center": source_to_input,
        "input_to_source_pixel_center": input_to_source,
        "coordinate_space": "source image pixel grid; not calibrated camera coordinates",
        "legacy_detector_source": LEGACY_DETECTOR_SOURCE,
        "legacy_detector_source_sha256": LEGACY_DETECTOR_SOURCE_SHA256,
    }
    return PreparedCandidate(rgb=rgb_output, mask=mask_output, metadata=metadata)
