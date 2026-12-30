"""Exact exhaustive longest chord fully contained in a small binary mask."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np


MAX_MASK_SIDE = 64
MAX_FOREGROUND_PIXELS = 256
MAX_OPTIMIZED_MASK_SIDE = 256


class InternalChordError(ValueError):
    """Raised when a mask or pixel coordinate falls outside this reference API."""


@dataclass(frozen=True)
class InternalChordResult:
    valid: bool
    start_xy: tuple[int, int] | None
    end_xy: tuple[int, int] | None
    length_px: float
    traversed_xy: tuple[tuple[int, int], ...]
    reason: str | None
    pairs_examined: int


@dataclass(frozen=True)
class OptimizedInternalChordResult:
    chord: InternalChordResult
    status: str
    optimality_proven: bool
    upper_bound_squared: int
    lower_bound_squared: int
    diameter_pair_xy: tuple[tuple[int, int], tuple[int, int]] | None
    distance_pairs_evaluated: int
    candidate_pairs_considered: int
    supercover_checks: int
    elapsed_seconds: float


def _point_xy(point: Sequence[int]) -> tuple[int, int]:
    if len(point) != 2:
        raise InternalChordError("pixel coordinates must be an (x, y) pair")
    x, y = point
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise InternalChordError("pixel x coordinate must be an integer")
    if isinstance(y, (bool, np.bool_)) or not isinstance(y, (int, np.integer)):
        raise InternalChordError("pixel y coordinate must be an integer")
    return int(x), int(y)


def supercover_pixels(
    start_xy: Sequence[int], end_xy: Sequence[int]
) -> tuple[tuple[int, int], ...]:
    """Return every pixel cell touched by the closed center-to-center segment.

    At an exact grid-corner crossing, both side-adjacent cells and the diagonal
    cell are included. The returned cells are unique and sorted by ``(y, x)``.
    Integer comparisons keep corner detection exact.
    """
    x0, y0 = _point_xy(start_xy)
    x1, y1 = _point_xy(end_xy)
    dx = x1 - x0
    dy = y1 - y0
    nx = abs(dx)
    ny = abs(dy)
    sx = 1 if dx > 0 else -1 if dx < 0 else 0
    sy = 1 if dy > 0 else -1 if dy < 0 else 0

    x, y = x0, y0
    ix = 0
    iy = 0
    cells = {(x, y)}

    while ix < nx or iy < ny:
        if ix == nx:
            y += sy
            iy += 1
            cells.add((x, y))
        elif iy == ny:
            x += sx
            ix += 1
            cells.add((x, y))
        else:
            # Next vertical/horizontal boundary times are (ix+1/2)/nx and
            # (iy+1/2)/ny. Cross-multiplication avoids floating-point ties.
            vertical_crossing = (2 * ix + 1) * ny
            horizontal_crossing = (2 * iy + 1) * nx
            if vertical_crossing < horizontal_crossing:
                x += sx
                ix += 1
                cells.add((x, y))
            elif vertical_crossing > horizontal_crossing:
                y += sy
                iy += 1
                cells.add((x, y))
            else:
                cells.add((x + sx, y))
                cells.add((x, y + sy))
                x += sx
                y += sy
                ix += 1
                iy += 1
                cells.add((x, y))

    return tuple(sorted(cells, key=lambda pixel: (pixel[1], pixel[0])))


def _invalid_result(reason: str, pairs_examined: int = 0) -> InternalChordResult:
    return InternalChordResult(
        valid=False,
        start_xy=None,
        end_xy=None,
        length_px=0.0,
        traversed_xy=(),
        reason=reason,
        pairs_examined=pairs_examined,
    )


def longest_internal_chord(mask: np.ndarray) -> InternalChordResult:
    """Exhaustively find the longest legal chord in a small 2-D binary mask.

    Foreground values may be 1 or 255 (or ``True``); zero is background. Every
    distinct foreground-center pair is enumerated. A pair is legal only when
    all strict-supercover cells are foreground. Ties retain the first pair
    from lexicographic endpoint ordering by ``(y, x)``.
    """
    raw = np.asarray(mask)
    if raw.ndim != 2:
        raise InternalChordError("mask must be two-dimensional")
    if raw.shape[0] > MAX_MASK_SIDE or raw.shape[1] > MAX_MASK_SIDE:
        raise InternalChordError(f"mask sides must not exceed {MAX_MASK_SIDE} pixels")
    values = set(np.unique(raw).tolist())
    if not values.issubset({0, 1, 255, False, True}):
        raise InternalChordError("mask values must be binary (0/1 or 0/255)")

    foreground = raw != 0
    ys_xs = np.argwhere(foreground)
    point_count = len(ys_xs)
    if point_count > MAX_FOREGROUND_PIXELS:
        raise InternalChordError(
            f"reference mask foreground must not exceed {MAX_FOREGROUND_PIXELS} pixels"
        )
    if point_count < 2:
        return _invalid_result("fewer_than_two_foreground_pixels")

    # np.argwhere is row-major, so this is already sorted by (y, x).
    points = [(int(x), int(y)) for y, x in ys_xs]
    best_squared = -1
    best_start = None
    best_end = None
    best_cells: tuple[tuple[int, int], ...] = ()
    pairs_examined = 0

    for start_index, start_xy in enumerate(points[:-1]):
        x0, y0 = start_xy
        for end_xy in points[start_index + 1 :]:
            pairs_examined += 1
            x1, y1 = end_xy
            squared = (x1 - x0) ** 2 + (y1 - y0) ** 2
            cells = supercover_pixels(start_xy, end_xy)
            if not all(foreground[y, x] for x, y in cells):
                continue
            if squared > best_squared:
                best_squared = squared
                best_start = start_xy
                best_end = end_xy
                best_cells = cells

    if best_start is None or best_end is None:
        return _invalid_result("no_valid_chord", pairs_examined=pairs_examined)

    return InternalChordResult(
        valid=True,
        start_xy=best_start,
        end_xy=best_end,
        length_px=math.sqrt(best_squared),
        traversed_xy=best_cells,
        reason=None,
        pairs_examined=pairs_examined,
    )


def _optimized_invalid_result(reason: str, *, shape, upper_squared: int, elapsed: float):
    return OptimizedInternalChordResult(
        chord=_invalid_result(reason),
        status="exact",
        optimality_proven=True,
        upper_bound_squared=upper_squared,
        lower_bound_squared=0,
        diameter_pair_xy=None,
        distance_pairs_evaluated=0,
        candidate_pairs_considered=0,
        supercover_checks=0,
        elapsed_seconds=elapsed,
    )


def longest_internal_chord_optimized(
    mask: np.ndarray, *, time_limit_seconds: float = 30.0
) -> OptimizedInternalChordResult:
    """Find an exact chord by diameter bounds and a complete candidate scan.

    The Euclidean diameter is computed over the complete foreground point set.
    If that chord is legal, it is the answer. Otherwise a legal lower bound is
    found, then every pair that can equal or exceed the current lower bound is
    checked in lexicographic order. No boundary or convex-hull restriction is
    applied to the returned endpoints.
    """
    started = time.monotonic()
    if isinstance(time_limit_seconds, bool) or not isinstance(time_limit_seconds, (int, float)):
        raise InternalChordError("time_limit_seconds must be a finite nonnegative number")
    if not math.isfinite(float(time_limit_seconds)) or time_limit_seconds < 0:
        raise InternalChordError("time_limit_seconds must be a finite nonnegative number")
    limit = float(time_limit_seconds)

    raw = np.asarray(mask)
    if raw.ndim != 2:
        raise InternalChordError("mask must be two-dimensional")
    height, width = raw.shape
    if height > MAX_OPTIMIZED_MASK_SIDE or width > MAX_OPTIMIZED_MASK_SIDE:
        raise InternalChordError(
            f"optimized mask sides must not exceed {MAX_OPTIMIZED_MASK_SIDE} pixels"
        )
    values = set(np.unique(raw).tolist())
    if not values.issubset({0, 1, 255, False, True}):
        raise InternalChordError("mask values must be binary (0/1 or 0/255)")
    foreground = raw != 0
    points_yx = np.argwhere(foreground)
    point_count = len(points_yx)
    bbox_upper_squared = max(0, width - 1) ** 2 + max(0, height - 1) ** 2

    if point_count < 2:
        elapsed = time.monotonic() - started
        return _optimized_invalid_result(
            "fewer_than_two_foreground_pixels",
            shape=raw.shape,
            upper_squared=0,
            elapsed=elapsed,
        )

    # np.argwhere is row-major; reversing columns yields points ordered by (y,x).
    points = points_yx[:, ::-1].astype(np.int32, copy=False)
    point_indices = {(int(x), int(y)): i for i, (x, y) in enumerate(points)}
    seed_pair = None
    for i, (x_value, y_value) in enumerate(points):
        x, y = int(x_value), int(y_value)
        right_index = point_indices.get((x + 1, y))
        down_index = point_indices.get((x, y + 1))
        options = [j for j in (right_index, down_index) if j is not None]
        if options:
            seed_pair = (i, min(options))
            break

    if seed_pair is None:
        # Any strict supercover of two distinct centers contains an edge-adjacent
        # pair. Without a foreground 4-neighbor pair no legal chord can exist.
        elapsed = time.monotonic() - started
        return _optimized_invalid_result(
            "no_valid_chord",
            shape=raw.shape,
            upper_squared=bbox_upper_squared,
            elapsed=elapsed,
        )

    def expired() -> bool:
        return time.monotonic() - started >= limit

    seed_start = tuple(int(v) for v in points[seed_pair[0]])
    seed_end = tuple(int(v) for v in points[seed_pair[1]])
    seed_cells = supercover_pixels(seed_start, seed_end)
    supercover_checks = 1
    if not all(foreground[y, x] for x, y in seed_cells):
        raise AssertionError("4-neighbor seed chord must be fully foreground")
    best_squared = 1
    best_pair = seed_pair
    best_cells = seed_cells
    tested: dict[tuple[int, int], tuple[bool, tuple[tuple[int, int], ...]]] = {
        seed_pair: (True, seed_cells)
    }
    distance_pairs_evaluated = 0
    candidate_pairs_considered = 0

    def make_result(
        *,
        status: str,
        proven: bool,
        upper_squared: int,
        diameter_pair_indices: tuple[int, int] | None,
    ) -> OptimizedInternalChordResult:
        if best_pair is None:
            chord = _invalid_result("no_valid_chord", pairs_examined=supercover_checks)
            lower_squared = 0
        else:
            start_xy = tuple(int(v) for v in points[best_pair[0]])
            end_xy = tuple(int(v) for v in points[best_pair[1]])
            chord = InternalChordResult(
                valid=True,
                start_xy=start_xy,
                end_xy=end_xy,
                length_px=math.sqrt(best_squared),
                traversed_xy=best_cells,
                reason=None,
                pairs_examined=supercover_checks,
            )
            lower_squared = best_squared
        diameter_xy = None
        if diameter_pair_indices is not None:
            i, j = diameter_pair_indices
            diameter_xy = (
                tuple(int(v) for v in points[i]),
                tuple(int(v) for v in points[j]),
            )
        return OptimizedInternalChordResult(
            chord=chord,
            status=status,
            optimality_proven=proven,
            upper_bound_squared=int(upper_squared),
            lower_bound_squared=int(lower_squared),
            diameter_pair_xy=diameter_xy,
            distance_pairs_evaluated=distance_pairs_evaluated,
            candidate_pairs_considered=candidate_pairs_considered,
            supercover_checks=supercover_checks,
            elapsed_seconds=time.monotonic() - started,
        )

    if expired():
        return make_result(
            status="budget_exhausted",
            proven=False,
            upper_squared=bbox_upper_squared,
            diameter_pair_indices=None,
        )

    # Exact diameter scan over the full point set. A point-to-suffix bounding
    # rectangle is a safe upper bound and can skip rows once they cannot beat
    # the best pair already found. Ties in later rows are lexicographically later.
    suffix_min = np.minimum.accumulate(points[::-1], axis=0)[::-1]
    suffix_max = np.maximum.accumulate(points[::-1], axis=0)[::-1]
    diameter_i, diameter_j = 0, point_count - 1
    first_delta = points[diameter_j] - points[diameter_i]
    diameter_squared = int(np.dot(first_delta, first_delta))
    diameter_pair = (diameter_i, diameter_j)
    diameter_exact = False
    for i in range(point_count - 1):
        if expired():
            return make_result(
                status="budget_exhausted",
                proven=False,
                upper_squared=bbox_upper_squared,
                diameter_pair_indices=diameter_pair,
            )
        if i > diameter_i:
            x, y = (int(v) for v in points[i])
            min_x, min_y = (int(v) for v in suffix_min[i + 1])
            max_x, max_y = (int(v) for v in suffix_max[i + 1])
            max_dx = max(abs(x - min_x), abs(x - max_x))
            max_dy = max(abs(y - min_y), abs(y - max_y))
            if max_dx * max_dx + max_dy * max_dy <= diameter_squared:
                continue

        deltas = points[i + 1 :] - points[i]
        squared_distances = np.einsum("ij,ij->i", deltas, deltas, dtype=np.int64)
        distance_pairs_evaluated += len(squared_distances)
        row_offset = int(np.argmax(squared_distances))
        row_maximum = int(squared_distances[row_offset])
        j = i + 1 + row_offset
        if row_maximum > diameter_squared or (
            row_maximum == diameter_squared and i == diameter_i and j < diameter_j
        ):
            diameter_squared = row_maximum
            diameter_pair = (i, j)
            diameter_i, diameter_j = i, j
    diameter_exact = True

    if expired():
        return make_result(
            status="budget_exhausted",
            proven=False,
            upper_squared=diameter_squared,
            diameter_pair_indices=diameter_pair,
        )

    diameter_start = tuple(int(v) for v in points[diameter_i])
    diameter_end = tuple(int(v) for v in points[diameter_j])
    diameter_cells = supercover_pixels(diameter_start, diameter_end)
    supercover_checks += 1
    diameter_valid = all(foreground[y, x] for x, y in diameter_cells)
    tested[diameter_pair] = (diameter_valid, diameter_cells if diameter_valid else ())
    if diameter_valid:
        best_squared = diameter_squared
        best_pair = diameter_pair
        best_cells = diameter_cells
        return make_result(
            status="exact",
            proven=True,
            upper_squared=diameter_squared,
            diameter_pair_indices=diameter_pair,
        )

    # Prime a stronger verified lower bound from a small, deterministic set of
    # complete-set anchors. This affects runtime only; the proof scan below still
    # visits every pair that can tie or exceed the bound, including interior points.
    anchor_indices = set(np.linspace(0, point_count - 2, num=min(64, point_count - 1), dtype=int).tolist())
    anchor_indices.update((diameter_i, diameter_j))
    heuristic_candidates: dict[tuple[int, int], int] = {}
    for i in sorted(anchor_indices):
        if i < 0 or i >= point_count - 1:
            continue
        if expired():
            return make_result(
                status="budget_exhausted",
                proven=False,
                upper_squared=diameter_squared,
                diameter_pair_indices=diameter_pair,
            )
        deltas = points[i + 1 :] - points[i]
        squared_distances = np.einsum("ij,ij->i", deltas, deltas, dtype=np.int64)
        count = min(8, len(squared_distances))
        if count == 0:
            continue
        if count == len(squared_distances):
            offsets = np.arange(count, dtype=np.int64)
        else:
            offsets = np.argpartition(squared_distances, len(squared_distances) - count)[-count:]
        ordered_offsets = sorted(
            (int(offset) for offset in offsets),
            key=lambda offset: (-int(squared_distances[offset]), i + 1 + offset),
        )
        for offset in ordered_offsets:
            j = i + 1 + offset
            heuristic_candidates[(i, j)] = int(squared_distances[offset])

    heuristic_checks = 0
    for pair, squared in sorted(
        heuristic_candidates.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
    ):
        if squared < best_squared:
            break
        if heuristic_checks >= 512 or expired():
            break
        heuristic_checks += 1
        candidate_pairs_considered += 1
        start_xy = tuple(int(v) for v in points[pair[0]])
        end_xy = tuple(int(v) for v in points[pair[1]])
        cells = supercover_pixels(start_xy, end_xy)
        supercover_checks += 1
        legal = all(foreground[y, x] for x, y in cells)
        tested[pair] = (legal, cells if legal else ())
        if legal:
            if squared > best_squared or (squared == best_squared and pair < best_pair):
                best_squared = squared
                best_pair = pair
                best_cells = cells
            break

    if expired():
        return make_result(
            status="budget_exhausted",
            proven=False,
            upper_squared=diameter_squared,
            diameter_pair_indices=diameter_pair,
        )

    # Canonical lexicographic block scan. Distance filtering is exact; equality
    # stays in the candidate set so deterministic ties are fully resolved.
    for i in range(point_count - 1):
        if expired():
            return make_result(
                status="budget_exhausted",
                proven=False,
                upper_squared=diameter_squared,
                diameter_pair_indices=diameter_pair,
            )
        x, y = (int(v) for v in points[i])
        min_x, min_y = (int(v) for v in suffix_min[i + 1])
        max_x, max_y = (int(v) for v in suffix_max[i + 1])
        max_dx = max(abs(x - min_x), abs(x - max_x))
        max_dy = max(abs(y - min_y), abs(y - max_y))
        row_upper_squared = max_dx * max_dx + max_dy * max_dy
        if row_upper_squared < best_squared:
            continue

        deltas = points[i + 1 :] - points[i]
        squared_distances = np.einsum("ij,ij->i", deltas, deltas, dtype=np.int64)
        distance_pairs_evaluated += len(squared_distances)
        candidate_offsets = np.flatnonzero(squared_distances >= best_squared)
        candidate_pairs_considered += len(candidate_offsets)
        for check_index, offset_value in enumerate(candidate_offsets):
            squared = int(squared_distances[offset_value])
            if squared < best_squared:
                continue
            if check_index % 64 == 0 and expired():
                return make_result(
                    status="budget_exhausted",
                    proven=False,
                    upper_squared=diameter_squared,
                    diameter_pair_indices=diameter_pair,
                )
            j = i + 1 + int(offset_value)
            pair = (i, j)
            cached = tested.get(pair)
            if cached is None:
                start_xy = tuple(int(v) for v in points[i])
                end_xy = tuple(int(v) for v in points[j])
                cells = supercover_pixels(start_xy, end_xy)
                supercover_checks += 1
                legal = all(foreground[cy, cx] for cx, cy in cells)
                tested[pair] = (legal, cells if legal else ())
            else:
                legal, cells = cached
            if legal and (
                squared > best_squared or (squared == best_squared and pair < best_pair)
            ):
                best_squared = squared
                best_pair = pair
                best_cells = cells

    return make_result(
        status="exact",
        proven=True,
        upper_squared=best_squared,
        diameter_pair_indices=diameter_pair,
    )
