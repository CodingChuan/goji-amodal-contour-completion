"""Build blinded RGB-only source-frame candidates for later visual review.

This runner reads only the frozen label-free view roster and the 200 bound
source RGB files. It creates proposal/review material; it does not create
final ready inputs, read masks or labels, or run inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from stereo_goji.draft5_candidate_preprocessing import (
    _rectangle_inpaint_mask,
    detect_annotation_rectangle,
)


CONTRACT_REL = "docs/experiment_plans/draft5_application_v1/test_input_preparation_contract_20261106.json"
CONTRACT_SHA256 = "1019f30e434c95660d618748f90068b9021e49722ac10bfa8368117b44ea2451"
VIEW_ROSTER_REL = "data/metadata/draft5_application_v1/test_view_roster.jsonl"
VIEW_ROSTER_SHA256 = "43755c13ff2f8a24ce932712bcf341aa55b723e91e589c801fd5a3fba41608c5"
PREPROCESSING_SOURCE_REL = "stereo_goji/draft5_candidate_preprocessing.py"
PREPROCESSING_SOURCE_SHA256 = "1bec86edbf3590e58cb543468c3bf72d8ff3b3403b189ebf29aab7f7fa2ec2ab"
BUILDER_REL = "experiments/runners/build_draft5_application_test_candidates.py"
AUTHORIZATION_REL = "docs/experiment_plans/draft5_application_v1/test_candidate_pixel_preparation_authorization_20261106.json"
DEFAULT_OUTPUT_REL = "experiments/results/draft5_application_test_candidates_v1/2026-11-06_run01"
CPU_LIMIT_SECONDS = 180.0
AUTHORIZATION_SCHEMA = "draft5_application_test_candidate_pixel_authorization_v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VIEW_FIELDS = {
    "fruit_id",
    "review_token",
    "view",
    "split",
    "source_image_path",
    "source_image_sha256",
}
FORBIDDEN_KEY_PARTS = ("length", "caliper", "grade", "prediction", "metric", "mask", "weak_target")
PAGE_VIEWS = 4
PANEL_SIZE = (640, 500)


class CandidateBuildError(RuntimeError):
    """Raised when frozen metadata, authorization, or output bindings fail."""


class CandidateSourceError(CandidateBuildError):
    """Source read/decode/binding failure with any observed encoded-file hash."""

    def __init__(
        self,
        message: str,
        *,
        error_kind: str,
        observed_source_image_sha256: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_kind = error_kind
        self.observed_source_image_sha256 = observed_source_image_sha256


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_project_path(root: Path, relative: str | Path) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise CandidateBuildError("path must be relative to the project root")
    root_resolved = Path(root).resolve()
    resolved = (root_resolved / candidate).resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as error:
        raise CandidateBuildError("path escapes the project root") from error
    return resolved


def _validate_safe_keys(record: Mapping[str, Any], context: str) -> None:
    for key in record:
        folded = str(key).casefold()
        if any(fragment in folded for fragment in FORBIDDEN_KEY_PARTS):
            raise CandidateBuildError(f"forbidden field in {context}: {key}")


def validate_candidate_authorization(
    record: Mapping[str, Any], expected_bindings: Mapping[str, Any]
) -> None:
    """Require explicit authorization bound to the code and frozen metadata."""
    if record.get("schema_version") != AUTHORIZATION_SCHEMA:
        raise CandidateBuildError("candidate-pixel authorization schema mismatch")
    if record.get("candidate_material_pixels_authorized") is not True:
        raise CandidateBuildError("candidate source pixels are not authorized")
    for field, expected in expected_bindings.items():
        if record.get(field) != expected:
            label = "builder SHA" if field == "candidate_builder_sha256" else field
            raise CandidateBuildError(f"candidate authorization {label} mismatch")


def _load_frozen_contract_and_roster_bytes(root: Path) -> tuple[dict[str, Any], bytes]:
    contract_path = resolve_project_path(root, CONTRACT_REL)
    if sha256_file(contract_path) != CONTRACT_SHA256:
        raise CandidateBuildError("frozen application-test contract SHA mismatch")
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CandidateBuildError(f"cannot read frozen contract: {error}") from error
    if contract.get("schema_version") != "draft5_application_test_rgb_preparation_v1":
        raise CandidateBuildError("unsupported frozen application-test contract")
    if contract.get("test_inference_authorized") is not False:
        raise CandidateBuildError("test inference must remain unauthorized")
    roster_config = contract.get("label_free_view_roster", {})
    if roster_config.get("path") != VIEW_ROSTER_REL or roster_config.get("sha256") != VIEW_ROSTER_SHA256:
        raise CandidateBuildError("contract view-roster binding differs from the frozen roster")
    roster_path = resolve_project_path(root, VIEW_ROSTER_REL)
    roster_bytes = roster_path.read_bytes()
    if sha256_bytes(roster_bytes) != VIEW_ROSTER_SHA256:
        raise CandidateBuildError("frozen label-free view-roster SHA mismatch")
    reference_hash = contract.get("reference_sources", {}).get(PREPROCESSING_SOURCE_REL)
    if reference_hash != PREPROCESSING_SOURCE_SHA256:
        raise CandidateBuildError("contract preprocessing-source binding mismatch")
    preprocessing_path = resolve_project_path(root, PREPROCESSING_SOURCE_REL)
    if sha256_file(preprocessing_path) != PREPROCESSING_SOURCE_SHA256:
        raise CandidateBuildError("frozen RGB detector/profile source has changed")
    return contract, roster_bytes


def expected_authorization_bindings(root: Path) -> dict[str, Any]:
    """Return every source/code binding an authorization record must repeat."""
    _contract, roster_bytes = _load_frozen_contract_and_roster_bytes(root)
    return {
        "candidate_builder_sha256": sha256_file(resolve_project_path(root, BUILDER_REL)),
        "candidate_preprocessing_source_sha256": sha256_file(
            resolve_project_path(root, PREPROCESSING_SOURCE_REL)
        ),
        "contract_sha256": sha256_file(resolve_project_path(root, CONTRACT_REL)),
        "label_free_view_roster_sha256": sha256_bytes(roster_bytes),
        "source_view_count": 200,
        "source_pixel_scope": "exactly the 200 source paths and hashes in the frozen label-free view roster",
        "test_inference_authorized": False,
    }


def load_label_free_view_roster(root: Path) -> list[dict[str, Any]]:
    """Read and validate only the frozen view roster; never reads pair or label tables."""
    _contract, roster_bytes = _load_frozen_contract_and_roster_bytes(root)
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str]] = set()
    seen_tokens: set[str] = set()
    for line_number, raw in enumerate(roster_bytes.decode("utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as error:
            raise CandidateBuildError(f"invalid view roster JSON at line {line_number}") from error
        if not isinstance(row, dict) or set(row) != VIEW_FIELDS:
            raise CandidateBuildError(f"unexpected frozen view-roster schema at line {line_number}")
        _validate_safe_keys(row, "frozen view roster")
        try:
            fruit_id = int(row["fruit_id"])
        except (TypeError, ValueError, OverflowError) as error:
            raise CandidateBuildError(f"invalid fruit ID in view roster line {line_number}") from error
        view = row["view"]
        token = row["review_token"]
        source_hash = row["source_image_sha256"]
        if row["split"] != "test" or view not in {"left", "right"}:
            raise CandidateBuildError(f"unexpected split or view in roster line {line_number}")
        if not isinstance(token, str) or not token or token in seen_tokens:
            raise CandidateBuildError("duplicate or empty blinded review token")
        if not isinstance(source_hash, str) or SHA256_RE.fullmatch(source_hash) is None:
            raise CandidateBuildError(f"invalid source SHA in view roster line {line_number}")
        if not isinstance(row["source_image_path"], str):
            raise CandidateBuildError(f"invalid source path in view roster line {line_number}")
        resolve_project_path(root, row["source_image_path"])
        key = (fruit_id, view)
        if key in seen_keys:
            raise CandidateBuildError(f"duplicate test view key: {key}")
        seen_keys.add(key)
        seen_tokens.add(token)
        rows.append({**row, "fruit_id": fruit_id})
    if len(rows) != 200 or len(seen_keys) != 200:
        raise CandidateBuildError("frozen view roster must contain exactly 200 unique views")
    return rows


def _unresolved_record(
    row: Mapping[str, Any],
    source_rgb_pixels_sha256: str | None,
    *,
    detected_bbox: Sequence[int] | None = None,
    reason: str,
    source_size_wh: Sequence[int] | None = None,
) -> dict[str, Any]:
    return {
        "fruit_id": row["fruit_id"],
        "view": row["view"],
        "split": row["split"],
        "review_token": row["review_token"],
        "source_image_path": row["source_image_path"],
        "source_image_sha256": row["source_image_sha256"],
        "source_rgb_pixels_sha256": source_rgb_pixels_sha256,
        "source_size_wh": list(source_size_wh) if source_size_wh is not None else None,
        "proposal_status": "unresolved",
        "review_status": "awaiting_rgb_reviewed_bbox",
        "bbox_xyxy_exclusive": None,
        "detected_rectangle_bbox_xyxy_exclusive": (
            list(detected_bbox) if detected_bbox is not None else None
        ),
        "rgb_profile_supports": None,
        "failure_reason": reason,
    }


def propose_view_candidate(source_rgb: np.ndarray, roster_row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a source-bound bbox/profile proposal using frozen RGB-only rules."""
    if (
        not isinstance(source_rgb, np.ndarray)
        or source_rgb.dtype != np.uint8
        or source_rgb.ndim != 3
        or source_rgb.shape[2] != 3
    ):
        raise CandidateBuildError("source_rgb must be uint8 HWC RGB")
    source_hash = roster_row.get("source_image_sha256")
    if not isinstance(source_hash, str) or SHA256_RE.fullmatch(source_hash) is None:
        raise CandidateBuildError("roster row lacks a valid source-image SHA")
    rgb_hash = sha256_bytes(source_rgb.tobytes())
    height, width = source_rgb.shape[:2]
    base = {
        "fruit_id": int(roster_row["fruit_id"]),
        "view": roster_row["view"],
        "split": roster_row["split"],
        "review_token": roster_row["review_token"],
        "source_image_path": roster_row["source_image_path"],
        "source_image_sha256": source_hash,
        "source_rgb_pixels_sha256": rgb_hash,
        "source_size_wh": [width, height],
        "proposal_method": "frozen RGB annotation rectangle detector plus long-edge profile",
    }
    try:
        rectangle = tuple(int(edge) for edge in detect_annotation_rectangle(Image.fromarray(source_rgb)))
    except (ValueError, RuntimeError, IndexError) as error:
        return {
            **base,
            "proposal_status": "unresolved",
            "review_status": "awaiting_rgb_reviewed_bbox",
            "bbox_xyxy_exclusive": None,
            "detected_rectangle_bbox_xyxy_exclusive": None,
            "rgb_profile_supports": None,
            "failure_reason": f"rectangle_detection_failed: {type(error).__name__}: {error}",
        }

    x1, y1, x2, y2 = rectangle
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return {
            **base,
            "proposal_status": "unresolved",
            "review_status": "awaiting_rgb_reviewed_bbox",
            "bbox_xyxy_exclusive": None,
            "detected_rectangle_bbox_xyxy_exclusive": list(rectangle),
            "rgb_profile_supports": None,
            "failure_reason": "detector_bbox_out_of_source_bounds",
        }
    try:
        inpaint_mask, profile_metadata = _rectangle_inpaint_mask(source_rgb, rectangle)
        supports = profile_metadata["side_supports"]
        if set(supports) != {"top", "bottom", "left", "right"}:
            raise ValueError("not all four RGB sides have support profiles")
        if inpaint_mask.shape != (height, width) or inpaint_mask.dtype != np.uint8:
            raise ValueError("RGB-profile artifact mask shape or dtype mismatch")
        if not np.isin(np.unique(inpaint_mask), (0, 255)).all() or not np.any(inpaint_mask):
            raise ValueError("RGB-profile artifact mask is not nonempty binary data")
        for side, profile in supports.items():
            offsets = profile.get("support_offsets")
            coordinate = profile.get("detected_coordinate")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
                or isinstance(coordinate, bool)
                or not isinstance(coordinate, int)
            ):
                raise ValueError(f"{side} profile lacks the frozen coordinate support fields")
    except (ValueError, RuntimeError, IndexError, KeyError) as error:
        return {
            **base,
            "proposal_status": "unresolved",
            "review_status": "awaiting_rgb_reviewed_bbox",
            "bbox_xyxy_exclusive": None,
            "detected_rectangle_bbox_xyxy_exclusive": list(rectangle),
            "rgb_profile_supports": None,
            "failure_reason": f"rgb_profile_incomplete: {type(error).__name__}: {error}",
        }

    return {
        **base,
        "proposal_status": "automatic_rgb_profile_candidate",
        "review_status": "awaiting_blind_visual_review",
        "bbox_xyxy_exclusive": list(rectangle),
        "detected_rectangle_bbox_xyxy_exclusive": list(rectangle),
        "rgb_profile_supports": supports,
        "rgb_profile_metadata": profile_metadata,
        "failure_reason": None,
    }


def _read_rgb_bound_to_roster(root: Path, row: Mapping[str, Any]) -> tuple[np.ndarray, str]:
    path = resolve_project_path(root, row["source_image_path"])
    try:
        encoded = path.read_bytes()
    except OSError as error:
        raise CandidateSourceError(
            f"source image read failed for token {row['review_token']}: {error}",
            error_kind="source_read_error",
        ) from error
    observed_sha = sha256_bytes(encoded)
    if observed_sha != row["source_image_sha256"]:
        raise CandidateSourceError(
            f"source image SHA mismatch for token {row['review_token']}: {observed_sha}",
            error_kind="source_hash_mismatch",
            observed_source_image_sha256=observed_sha,
        )
    try:
        with Image.open(BytesIO(encoded)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as error:
        raise CandidateSourceError(
            f"source RGB decode failed: {type(error).__name__}: {error}",
            error_kind="source_decode_error",
            observed_source_image_sha256=observed_sha,
        ) from error
    return rgb, observed_sha


def _display_panel(
    source_rgb: np.ndarray,
    *,
    token: str,
    heading: str,
    bbox: Sequence[int] | None,
    roi: bool,
) -> Image.Image:
    panel = Image.new("RGB", PANEL_SIZE, (248, 248, 248))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, PANEL_SIZE[0] - 1, 31), fill=(28, 54, 68))
    draw.text((10, 8), f"{heading} | {token}", fill=(255, 255, 255))
    area = (12, 42, PANEL_SIZE[0] - 12, PANEL_SIZE[1] - 10)
    max_size = (area[2] - area[0], area[3] - area[1])
    if roi and bbox is None:
        draw.text((20, 55), "No detected rectangle; RGB review required", fill=(120, 25, 25))
        return panel

    image = Image.fromarray(source_rgb)
    if roi and bbox is not None:
        x1, y1, x2, y2 = (int(value) for value in bbox)
        height, width = source_rgb.shape[:2]
        margin_x = max(20, int((x2 - x1) * 0.20))
        margin_y = max(20, int((y2 - y1) * 0.20))
        crop_box = (
            max(0, x1 - margin_x),
            max(0, y1 - margin_y),
            min(width, x2 + margin_x),
            min(height, y2 + margin_y),
        )
        image = image.crop(crop_box)
        bbox = (x1 - crop_box[0], y1 - crop_box[1], x2 - crop_box[0], y2 - crop_box[1])
    original_size = image.size
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    offset_x = area[0] + (max_size[0] - image.width) // 2
    offset_y = area[1] + (max_size[1] - image.height) // 2
    panel.paste(image, (offset_x, offset_y))
    if bbox is not None:
        scale_x = image.width / original_size[0]
        scale_y = image.height / original_size[1]
        x1, y1, x2, y2 = (int(value) for value in bbox)
        draw.rectangle(
            (
                offset_x + x1 * scale_x,
                offset_y + y1 * scale_y,
                offset_x + x2 * scale_x,
                offset_y + y2 * scale_y,
            ),
            outline=(0, 255, 255),
            width=3,
        )
    return panel


def _save_contact_pages(
    output_root: Path, proposals: Sequence[Mapping[str, Any]], panel_paths: Mapping[str, tuple[str, str]]
) -> list[str]:
    page_dir = output_root / "review_pages"
    page_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    card_size = (PANEL_SIZE[0] * 2, PANEL_SIZE[1])
    page_size = (card_size[0] * 2, card_size[1] * 2)
    for page_index, offset in enumerate(range(0, len(proposals), PAGE_VIEWS), start=1):
        batch = proposals[offset : offset + PAGE_VIEWS]
        page = Image.new("RGB", page_size, "white")
        for slot, proposal in enumerate(batch):
            token = str(proposal["review_token"])
            source_rel, roi_rel = panel_paths[token]
            source_panel = Image.open(output_root / source_rel).convert("RGB")
            roi_panel = Image.open(output_root / roi_rel).convert("RGB")
            combined = Image.new("RGB", card_size, "white")
            combined.paste(source_panel, (0, 0))
            combined.paste(roi_panel, (PANEL_SIZE[0], 0))
            x = (slot % 2) * card_size[0]
            y = (slot // 2) * card_size[1]
            if x + card_size[0] > page.width or y + card_size[1] > page.height:
                raise CandidateBuildError("contact-page card would be clipped")
            page.paste(combined, (x, y))
        path = page_dir / f"contact_{page_index:03d}.jpg"
        page.save(path, format="JPEG", quality=90, optimize=True)
        with Image.open(path) as saved_page:
            if saved_page.size != page_size or saved_page.mode != "RGB":
                raise CandidateBuildError(f"contact page integrity check failed: {path.name}")
        written.append(str(path.relative_to(output_root)))
    expected_pages = (len(proposals) + PAGE_VIEWS - 1) // PAGE_VIEWS
    if len(written) != expected_pages or any(not (output_root / relative).is_file() for relative in written):
        raise CandidateBuildError("contact-page count or file-presence integrity check failed")
    return written


def run_candidate_build(
    *,
    project_root: Path = PROJECT_ROOT,
    authorization_path: str | Path = AUTHORIZATION_REL,
    output_dir: str | Path = DEFAULT_OUTPUT_REL,
) -> dict[str, Any]:
    """Run source-only proposal creation after code-bound root authorization."""
    root = Path(project_root).resolve()
    expected = expected_authorization_bindings(root)
    auth_path = resolve_project_path(root, authorization_path)
    try:
        authorization = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CandidateBuildError(f"cannot read candidate pixel authorization: {error}") from error
    if not isinstance(authorization, dict):
        raise CandidateBuildError("candidate pixel authorization must be a JSON object")
    validate_candidate_authorization(authorization, expected)

    # Authorization and every frozen metadata/code binding are checked before source RGB is opened.
    roster = load_label_free_view_roster(root)
    output_root = resolve_project_path(root, output_dir)
    if output_root.exists():
        raise CandidateBuildError(f"candidate output already exists and is immutable: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    asset_dir = output_root / "review_assets"
    asset_dir.mkdir()

    started = time.process_time()
    proposals: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    panel_paths: dict[str, tuple[str, str]] = {}
    source_images_opened = 0
    stop_reason = None
    for row in roster:
        if time.process_time() - started >= CPU_LIMIT_SECONDS:
            stop_reason = "180-second candidate-preparation CPU subcap reached"
            break
        token = row["review_token"]
        try:
            source_rgb, observed_sha = _read_rgb_bound_to_roster(root, row)
            source_images_opened += 1
            proposal = propose_view_candidate(source_rgb, row)
        except (CandidateBuildError, OSError) as error:
            proposal = _unresolved_record(
                row,
                None,
                reason=f"source_read_failed: {type(error).__name__}: {error}",
            )
            proposal["source_read_error_kind"] = getattr(error, "error_kind", "source_read_error")
            proposal["observed_source_image_sha256"] = getattr(
                error, "observed_source_image_sha256", None
            )
        proposals.append(proposal)

        # Save only blinded visual review panels; filenames contain the random token, not IDs.
        detected_bbox = proposal.get("detected_rectangle_bbox_xyxy_exclusive")
        if "source_rgb" in locals() and isinstance(source_rgb, np.ndarray):
            source_panel = _display_panel(
                source_rgb,
                token=token,
                heading="SOURCE",
                bbox=detected_bbox,
                roi=False,
            )
            roi_panel = _display_panel(
                source_rgb,
                token=token,
                heading="ROI CROP",
                bbox=detected_bbox,
                roi=True,
            )
        else:
            source_panel = Image.new("RGB", PANEL_SIZE, (245, 245, 245))
            ImageDraw.Draw(source_panel).text((14, 14), f"SOURCE | {token} unavailable", fill=(100, 0, 0))
            roi_panel = Image.new("RGB", PANEL_SIZE, (245, 245, 245))
            ImageDraw.Draw(roi_panel).text((14, 14), f"ROI CROP | {token} unavailable", fill=(100, 0, 0))
        source_rel = f"review_assets/{token}_source.jpg"
        roi_rel = f"review_assets/{token}_roi.jpg"
        source_panel.save(output_root / source_rel, format="JPEG", quality=90)
        roi_panel.save(output_root / roi_rel, format="JPEG", quality=90)
        panel_paths[token] = (source_rel, roi_rel)
        review_queue.append(
            {
                "review_token": token,
                "source_image_sha256": row["source_image_sha256"],
                "proposal_status": proposal["proposal_status"],
                "bbox_visual_overlay": detected_bbox,
                "source_panel_path": source_rel,
                "roi_panel_path": roi_rel,
            }
        )
        # Avoid carrying a prior view's pixels into an error panel.
        if "source_rgb" in locals():
            del source_rgb
        if "observed_sha" in locals():
            del observed_sha

    pages = _save_contact_pages(output_root, proposals, panel_paths)
    proposals_path = output_root / "candidate_proposals_v1.jsonl"
    with proposals_path.open("x", encoding="utf-8") as stream:
        for proposal in proposals:
            stream.write(json.dumps(proposal, ensure_ascii=False, separators=(",", ":")) + "\n")
    queue_path = output_root / "blinded_review_queue_v1.jsonl"
    with queue_path.open("x", encoding="utf-8") as stream:
        for item in review_queue:
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    elapsed = time.process_time() - started
    counts = Counter(row["proposal_status"] for row in proposals)
    audit = {
        "schema_version": "draft5_application_test_candidate_material_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization_path": str(auth_path.relative_to(root)),
        "authorization_sha256": sha256_file(auth_path),
        "contract_sha256": expected["contract_sha256"],
        "view_roster_sha256": expected["label_free_view_roster_sha256"],
        "candidate_builder_sha256": expected["candidate_builder_sha256"],
        "candidate_preprocessing_source_sha256": expected["candidate_preprocessing_source_sha256"],
        "source_scope": "only the 200 source paths and hashes in the frozen label-free view roster",
        "proposal_count": len(proposals),
        "review_queue_count": len(review_queue),
        "proposal_status_counts": dict(sorted(counts.items())),
        "contact_page_paths": pages,
        "source_images_opened": source_images_opened,
        "source_sha256_mismatches": sum(
            row.get("source_read_error_kind") == "source_hash_mismatch"
            for row in proposals
        ),
        "cpu_process_seconds": elapsed,
        "cpu_limit_seconds": CPU_LIMIT_SECONDS,
        "stopped_for_budget": stop_reason,
        "test_inference_calls": 0,
        "non_rgb_target_files_read": 0,
    }
    audit_path = output_root / "candidate_material_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit["output_sha256"] = {
        str(path.relative_to(output_root)): sha256_file(path)
        for path in (proposals_path, queue_path)
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if stop_reason:
        raise CandidateBuildError(stop_reason)
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build blinded RGB-only application-test candidates from the frozen view roster"
    )
    parser.add_argument("--authorization", default=AUTHORIZATION_REL)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_REL)
    args = parser.parse_args(argv)
    try:
        audit = run_candidate_build(
            authorization_path=args.authorization,
            output_dir=args.output_dir,
        )
    except (CandidateBuildError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
