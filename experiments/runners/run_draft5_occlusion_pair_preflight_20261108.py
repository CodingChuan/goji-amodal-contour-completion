#!/usr/bin/env python3
"""Build bounded artificial-occlusion input/weak-target pairs for run08 views."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

PROCESS_STARTED_WALL = time.monotonic()
PROCESS_STARTED_UTC = datetime.now(timezone.utc).isoformat()

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/experiment_plans/draft5_contour_endpoint_v1/occlusion_pair_preflight_20261108.md"
UPSTREAM_SUMMARY = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-08_run08_frontend_preflight/continuation_01/summary.json"
OUT = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-08_run11_occlusion_pairs_preflight"
FRUIT_IDS = (2, 7)
LEVELS = (
    ("no_added_occlusion", 0.0),
    ("added_occlusion_15pct", 0.15),
    ("added_occlusion_35pct", 0.35),
)
FILL_RGB = (64, 96, 48)
MAX_WALL_SECONDS = 30.0
VISUAL_VIEW_IDS = ("002l", "007r")

SOURCES = (Path(__file__).resolve(), PLAN)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_bound_view_records() -> tuple[dict, list[dict]]:
    if not UPSTREAM_SUMMARY.is_file():
        raise FileNotFoundError(f"run08 summary is missing: {UPSTREAM_SUMMARY}")
    upstream = json.loads(UPSTREAM_SUMMARY.read_text(encoding="utf-8"))
    if upstream.get("status") != "passed_interface_preflight":
        raise ValueError("run08 interface preflight is not accepted")
    if upstream.get("data_access", {}).get("fruit_ids") != list(FRUIT_IDS):
        raise ValueError("run08 fruit IDs differ from the frozen occlusion-pair plan")
    if upstream.get("data_access", {}).get("weak_masks_are_human_truth") is not False:
        raise ValueError("run08 mask provenance is not explicitly marked as weak")
    views = upstream.get("views")
    expected = {(fruit_id, view) for fruit_id in FRUIT_IDS for view in ("left", "right")}
    if not isinstance(views, list) or len(views) != 4:
        raise ValueError("run08 summary must contain exactly four view bindings")
    actual = {(int(row["fruit_id"]), row["view"]) for row in views}
    if actual != expected or len(actual) != len(views):
        raise ValueError("run08 view identities do not match the frozen 2/7 left/right roster")
    ordered = sorted(views, key=lambda row: (int(row["fruit_id"]), row["view"]))
    for row in ordered:
        if row.get("split") != "train":
            raise ValueError("occlusion-pair input is outside the train split")
        rgb_path = ROOT / row["ready_rgb_path"]
        mask_path = ROOT / row["ready_weak_target_path"]
        if sha256(rgb_path) != row["ready_rgb_sha256"]:
            raise ValueError(f"run08 RGB hash mismatch: {row['ready_rgb_path']}")
        if sha256(mask_path) != row["ready_weak_target_sha256"]:
            raise ValueError(f"run08 weak-target hash mismatch: {row['ready_weak_target_path']}")
        if row.get("weak_target_label_type") != "algorithmic weak label; not human ground truth":
            raise ValueError("source mask is not explicitly marked as an algorithmic weak label")
    return upstream, ordered


def load_pixels(row: dict) -> tuple[np.ndarray, np.ndarray]:
    rgb_path = ROOT / row["ready_rgb_path"]
    mask_path = ROOT / row["ready_weak_target_path"]
    with Image.open(rgb_path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (256, 256):
            raise ValueError(f"unexpected ready RGB encoding or dimensions: {row['ready_rgb_path']}")
        image.load()
        rgb = np.asarray(image, dtype=np.uint8).copy()
    with Image.open(mask_path) as image:
        if image.format != "PNG" or image.mode != "L" or image.size != (256, 256):
            raise ValueError(f"unexpected ready weak-mask encoding or dimensions: {row['ready_weak_target_path']}")
        image.load()
        target = np.asarray(image, dtype=np.uint8).copy()
    if rgb.shape != (256, 256, 3) or target.shape != (256, 256):
        raise ValueError("decoded source dimensions differ from the frozen 256x256 inputs")
    if not set(int(value) for value in np.unique(target)).issubset({0, 255}):
        raise ValueError(f"weak target is not binary: {row['ready_weak_target_path']}")
    if not np.any(target):
        raise ValueError(f"weak target is empty: {row['ready_weak_target_path']}")
    return rgb, target


def pca_projection(target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    yy, xx = np.nonzero(target)
    coords = np.column_stack((xx, yy)).astype(np.float64)
    center = coords.mean(axis=0)
    centered = coords - center
    covariance = centered.T @ centered / float(len(coords))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))].astype(np.float64)
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 0 or not np.isfinite(eigenvalues).all():
        raise ValueError("PCA axis could not be estimated from the nonempty weak target")
    axis /= norm
    # Orient toward the upper image side; for a horizontal axis, use left.
    if abs(float(axis[1])) > 1e-12:
        if axis[1] > 0:
            axis = -axis
        direction_rule = "upper_side"
    else:
        if axis[0] > 0:
            axis = -axis
        direction_rule = "left_when_horizontal"
    grid_y, grid_x = np.indices(target.shape, dtype=np.float64)
    projection = (grid_x - center[0]) * axis[0] + (grid_y - center[1]) * axis[1]
    foreground_projection = projection[target > 0]
    return projection, foreground_projection, center, {
        "axis_xy_for_occlusion_construction_only": [float(axis[0]), float(axis[1])],
        "axis_orientation_rule": direction_rule,
        "pca_eigenvalues": [float(value) for value in eigenvalues],
        "pca_center_xy": [float(center[0]), float(center[1])],
        "not_used_as_prediction_axis": True,
        "not_used_as_natural_occlusion_label": True,
    }


def make_case(rgb: np.ndarray, target: np.ndarray, rate: float, projection: np.ndarray,
              foreground_projection: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    foreground_count = int(np.count_nonzero(target))
    requested_count = 0 if rate == 0 else int(math.floor(rate * foreground_count + 0.5))
    if rate == 0:
        band = np.zeros(target.shape, dtype=bool)
        threshold = None
        tie_count = 0
    else:
        if requested_count <= 0 or requested_count >= foreground_count:
            raise ValueError(f"requested hidden count is invalid for rate={rate}")
        order_index = foreground_count - requested_count
        threshold = float(np.partition(foreground_projection, order_index)[order_index])
        band = projection >= threshold
        tie_count = int(np.count_nonzero(foreground_projection == threshold))
    hidden = (target > 0) & band
    visible = (target > 0) & ~band
    corrupted_rgb = rgb.copy()
    corrupted_rgb[band] = FILL_RGB
    actual_hidden_count = int(np.count_nonzero(hidden))
    invalid_reason = None
    if rate > 0 and actual_hidden_count == 0:
        invalid_reason = "empty_hidden_target_after_projection_threshold"
    elif rate > 0 and actual_hidden_count >= foreground_count:
        invalid_reason = "all_weak_foreground_hidden"
    elif rate > 0 and not np.any(band):
        invalid_reason = "empty_occlusion_band"
    record = {
        "requested_hidden_fraction_of_weak_foreground": rate,
        "requested_hidden_pixels_after_rounding": requested_count,
        "actual_hidden_weak_foreground_pixels": actual_hidden_count,
        "original_weak_foreground_pixels": foreground_count,
        "actual_hidden_fraction_of_weak_foreground": float(actual_hidden_count / foreground_count),
        "foreground_pixels_tied_at_threshold": tie_count,
        "projection_threshold_px": threshold,
        "occlusion_band_pixels_in_image": int(np.count_nonzero(band)),
        "occlusion_band_fraction_of_image": float(np.count_nonzero(band) / band.size),
        "visible_weak_foreground_pixels": int(np.count_nonzero(visible)),
        "empty_occlusion_band": not bool(np.any(band)),
        "invalid_reason": invalid_reason,
    }
    return corrupted_rgb, visible, band, hidden, record


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(rgb).save(path, format="PNG", optimize=False)


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((np.asarray(mask, dtype=bool) * 255).astype(np.uint8)).save(
        path, format="PNG", optimize=False
    )


def make_visual_checks(case_arrays: dict, output_dir: Path) -> list[str]:
    visual_dir = output_dir / "visual_checks"
    visual_dir.mkdir(parents=True, exist_ok=False)
    labels = ("RGB input", "Visible weak mask", "Weak target", "Occlusion band", "Hidden weak pixels")
    scale = (160, 160)
    font = ImageFont.load_default()
    paths = []
    for view_id in VISUAL_VIEW_IDS:
        cell_w, cell_h = 170, 184
        left_margin, top_margin = 175, 52
        image = Image.new("RGB", (left_margin + len(labels) * cell_w + 8, top_margin + len(LEVELS) * cell_h + 4), "white")
        draw = ImageDraw.Draw(image)
        draw.text((left_margin, 6), f"{view_id} | synthetic occlusion pair check", fill="black", font=font)
        for column, label in enumerate(labels):
            draw.text((left_margin + column * cell_w + 2, top_margin - 18), label, fill="black", font=font)
        for row_index, (level_name, _rate) in enumerate(LEVELS):
            draw.text((4, top_margin + row_index * cell_h + 5), level_name, fill="black", font=font)
            arrays = case_arrays[(view_id, level_name)]
            for column, key in enumerate(("rgb", "visible", "target", "band", "hidden")):
                arr = arrays[key]
                mode = "RGB" if key == "rgb" else "L"
                if mode == "L":
                    arr = (np.asarray(arr, dtype=bool) * 255).astype(np.uint8)
                thumb = Image.fromarray(arr).resize(scale, resample=Image.Resampling.NEAREST)
                if mode == "L":
                    thumb = thumb.convert("RGB")
                image.paste(thumb, (left_margin + column * cell_w, top_margin + row_index * cell_h))
        path = visual_dir / f"{view_id}_levels.png"
        image.save(path, format="PNG", optimize=False)
        paths.append(path.relative_to(ROOT).as_posix())
    return paths


def run() -> dict:
    started_wall = PROCESS_STARTED_WALL
    upstream, views = load_bound_view_records()
    upstream_sha = sha256(UPSTREAM_SUMMARY)
    baseline_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for row in views:
        key = f"{int(row['fruit_id']):03d}{'l' if row['view'] == 'left' else 'r'}"
        baseline_arrays[key] = load_pixels(row)

    snapshot_dir = OUT / "source_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    source_hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCES}
    for path in SOURCES:
        relative = path.relative_to(ROOT)
        destination = snapshot_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        if sha256(destination) != source_hashes[relative.as_posix()]:
            raise RuntimeError(f"source snapshot hash mismatch: {relative}")

    records: list[dict] = []
    case_arrays: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    output_hashes: dict[str, str] = {}
    identity_rows = {(int(row["fruit_id"]), row["view"]): row for row in views}
    for row in views:
        fruit_id = int(row["fruit_id"])
        side = row["view"]
        view_id = f"{fruit_id:03d}{'l' if side == 'left' else 'r'}"
        rgb, target_u8 = baseline_arrays[view_id]
        target = target_u8 > 0
        projection, foreground_projection, center, pca_record = pca_projection(target_u8)
        for level_name, rate in LEVELS:
            corrupted_rgb, visible, band, hidden, occlusion_record = make_case(
                rgb, target_u8, rate, projection, foreground_projection
            )
            if not np.array_equal(target, visible | hidden):
                raise AssertionError(f"visible/hidden partition failed for {view_id}/{level_name}")
            if np.any(visible & hidden):
                raise AssertionError(f"visible and hidden weak pixels overlap for {view_id}/{level_name}")
            if not np.array_equal(hidden, target & band):
                raise AssertionError(f"hidden weak pixels differ from target-band intersection for {view_id}/{level_name}")
            if not np.array_equal(visible, target & ~band):
                raise AssertionError(f"visible weak mask differs from source-minus-band for {view_id}/{level_name}")
            if not np.array_equal(corrupted_rgb[~band], rgb[~band]):
                raise AssertionError(f"RGB changed outside occlusion band for {view_id}/{level_name}")
            if np.any(band) and not np.all(np.all(corrupted_rgb[band] == np.asarray(FILL_RGB), axis=1)):
                raise AssertionError(f"occlusion fill color mismatch for {view_id}/{level_name}")

            case_id = f"{view_id}_{level_name}"
            case_dir = OUT / "cases" / case_id
            case_dir.mkdir(parents=True, exist_ok=False)
            paths = {
                "rgb_input": case_dir / "rgb_input.png",
                "visible_weak_mask": case_dir / "visible_weak_mask.png",
                "pseudo_target_weak_mask": case_dir / "pseudo_target_weak_mask.png",
                "occlusion_mask": case_dir / "occlusion_mask.png",
                "hidden_weak_mask": case_dir / "hidden_weak_mask.png",
            }
            save_rgb(paths["rgb_input"], corrupted_rgb)
            save_mask(paths["visible_weak_mask"], visible)
            save_mask(paths["pseudo_target_weak_mask"], target)
            save_mask(paths["occlusion_mask"], band)
            save_mask(paths["hidden_weak_mask"], hidden)
            output_file_records = {}
            for label, path in paths.items():
                relative = path.relative_to(ROOT).as_posix()
                digest = sha256(path)
                output_hashes[relative] = digest
                output_file_records[label] = {"path": relative, "sha256": digest}
            input_source_row = identity_rows[(fruit_id, side)]
            record = {
                "case_id": case_id,
                "fruit_id": fruit_id,
                "view": side,
                "split": "train",
                "occlusion_level": level_name,
                "status": "valid" if occlusion_record["invalid_reason"] is None else "invalid",
                "invalid_reason": occlusion_record["invalid_reason"],
                "source_rgb_path": input_source_row["ready_rgb_path"],
                "source_rgb_sha256": input_source_row["ready_rgb_sha256"],
                "source_weak_target_path": input_source_row["ready_weak_target_path"],
                "source_weak_target_sha256": input_source_row["ready_weak_target_sha256"],
                "source_weak_label_type": input_source_row["weak_target_label_type"],
                "source_dimensions_wh": [256, 256],
                "target_semantics": "unchanged algorithmic weak mask; not human ground truth or a complete contour reference",
                "fill_rgb": list(FILL_RGB),
                "occlusion_construction": {
                    "method": "PCA of the original weak-mask foreground; projection threshold selected by sorting original foreground projections",
                    "use_scope": "construct artificial occlusion position only",
                    "prediction_axis": False,
                    "natural_occlusion_label": False,
                    **pca_record,
                },
                "source_consistency": {
                    "source_pixels_unchanged_outside_band": True,
                    "input_visible_mask_equals_source_minus_band": True,
                    "pseudo_target_pixelwise_equals_original_weak_mask": True,
                    "hidden_mask_equals_pseudo_target_intersect_band": True,
                    "visible_hidden_partition_reconstructs_pseudo_target": True,
                },
                "occlusion_measurements": occlusion_record,
                "outputs": output_file_records,
            }
            records.append(record)
            if view_id in VISUAL_VIEW_IDS:
                case_arrays[(view_id, level_name)] = {
                    "rgb": corrupted_rgb.copy(),
                    "visible": visible.copy(),
                    "target": target.copy(),
                    "band": band.copy(),
                    "hidden": hidden.copy(),
                }
    if len(records) != 12 or len({record["case_id"] for record in records}) != 12:
        raise ValueError("expected exactly 12 unique view-by-occlusion cases")

    visual_paths = make_visual_checks(case_arrays, OUT)
    for relative in visual_paths:
        output_hashes[relative] = sha256(ROOT / relative)
    elapsed = time.monotonic() - started_wall
    if elapsed > MAX_WALL_SECONDS:
        raise TimeoutError("30-second CPU wall-time budget exceeded")

    counts_by_level = {}
    for level_name, _rate in LEVELS:
        group = [record["occlusion_measurements"] for record in records if record["occlusion_level"] == level_name]
        counts_by_level[level_name] = {
            "view_count": len(group),
            "valid_count": sum(record["invalid_reason"] is None for record in group),
            "invalid_count": sum(record["invalid_reason"] is not None for record in group),
            "requested_fraction": next(rate for name, rate in LEVELS if name == level_name),
            "actual_hidden_fraction_by_view": [record["actual_hidden_fraction_of_weak_foreground"] for record in group],
            "occlusion_band_pixels_by_view": [record["occlusion_band_pixels_in_image"] for record in group],
        }
    summary = {
        "status": "completed_technical_preflight",
        "interpretation": "Confirms generation and source-consistency of 12 artificial-occlusion RGB/weak-mask pairs from four already-bound training views. It does not validate complete fruit contours, natural-occlusion classes, or model performance.",
        "started_utc": PROCESS_STARTED_UTC,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "cpu_wall_seconds": elapsed,
            "cpu_wall_budget_seconds": MAX_WALL_SECONDS,
            "model_forward_calls": 0,
            "optimizer_steps": 0,
            "gpu_calls": 0,
            "external_fees": 0,
        },
        "upstream_binding": {
            "run08_summary_path": UPSTREAM_SUMMARY.relative_to(ROOT).as_posix(),
            "run08_summary_sha256": upstream_sha,
            "source_hashes_reused_from_run08": [
                {"fruit_id": row["fruit_id"], "view": row["view"],
                 "rgb_path": row["ready_rgb_path"], "rgb_sha256": row["ready_rgb_sha256"],
                 "weak_target_path": row["ready_weak_target_path"], "weak_target_sha256": row["ready_weak_target_sha256"]}
                for row in views
            ],
        },
        "data_scope": {
            "fruit_ids": list(FRUIT_IDS),
            "split": "train only",
            "view_count": 4,
            "occlusion_levels_per_view": [name for name, _rate in LEVELS],
            "case_count": len(records),
            "validation_or_test_inputs_opened": False,
            "original_files_modified": False,
            "weak_masks_are_human_truth": False,
            "pseudo_targets_are_complete_contours": False,
            "pca_used_for_prediction_or_natural_occlusion_classification": False,
            "counts_by_level": counts_by_level,
        },
        "case_records": records,
        "visual_checks": visual_paths,
        "source_hashes": {
            **{path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCES},
            UPSTREAM_SUMMARY.relative_to(ROOT).as_posix(): upstream_sha,
        },
        "output_hashes": output_hashes,
    }
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "run_config.json", {
        "plan_path": PLAN.relative_to(ROOT).as_posix(),
        "plan_sha256": sha256(PLAN),
        "output_path": OUT.relative_to(ROOT).as_posix(),
        "upstream_run08_summary_path": UPSTREAM_SUMMARY.relative_to(ROOT).as_posix(),
        "upstream_run08_summary_sha256": upstream_sha,
        "fruit_ids": list(FRUIT_IDS),
        "split": "train",
        "view_count": 4,
        "occlusion_levels": [{"name": name, "requested_foreground_fraction": rate} for name, rate in LEVELS],
        "occlusion_fill_rgb": list(FILL_RGB),
        "model_forward_calls": 0,
        "optimizer_steps": 0,
        "gpu_calls": 0,
        "max_cpu_wall_seconds": MAX_WALL_SECONDS,
        "weak_target_provenance": "algorithmic weak label; not human ground truth",
        "pca_scope": "artificial occlusion construction only; not a prediction axis or natural occlusion label",
    })
    write_json(OUT / "source_hashes.json", summary["source_hashes"])
    write_json(OUT / "output_hashes.json", output_hashes)
    write_json(OUT / "cases.json", {"case_count": len(records), "cases": records})
    manifest_path = OUT / "run_manifest.json"
    write_json(manifest_path, {
        "status": summary["status"],
        "summary_path": manifest_path.with_name("summary.json").relative_to(ROOT).as_posix(),
        "summary_sha256": sha256(OUT / "summary.json"),
        "cases_path": (OUT / "cases.json").relative_to(ROOT).as_posix(),
        "cases_sha256": sha256(OUT / "cases.json"),
        "source_hashes_path": (OUT / "source_hashes.json").relative_to(ROOT).as_posix(),
        "output_hashes_path": (OUT / "output_hashes.json").relative_to(ROOT).as_posix(),
        "stderr_expected_empty": True,
        "cpu_wall_seconds": elapsed,
    })
    return summary


def main() -> int:
    if OUT.exists():
        allowed_initial = {"stdout.log", "stderr.log"}
        unexpected = {path.name for path in OUT.iterdir()} - allowed_initial
        if unexpected:
            raise FileExistsError(f"output directory contains unexpected files: {sorted(unexpected)}")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
    try:
        summary = run()
    except BaseException as error:
        write_json(OUT / "failure.json", {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
        })
        raise
    print(json.dumps({
        "status": summary["status"],
        "case_count": summary["data_scope"]["case_count"],
        "view_count": summary["data_scope"]["view_count"],
        "model_forward_calls": summary["runtime"]["model_forward_calls"],
        "optimizer_steps": summary["runtime"]["optimizer_steps"],
        "cpu_wall_seconds": summary["runtime"]["cpu_wall_seconds"],
        "invalid_cases": sum(item["status"] != "valid" for item in summary["case_records"]),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
