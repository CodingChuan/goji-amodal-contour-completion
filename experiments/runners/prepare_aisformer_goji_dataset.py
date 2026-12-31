"""Prepare an isolated COCO-Amodal dataset for AISFormer on the exact same
482 train / 78 val / 285 held-out evaluation splits used by YOLOv8n-seg (Step 6).

Outputs (does NOT touch any existing archived experiment directory):
  experiments/results/aisformer_baseline_v1/dataset/
    train/images/*.png
    val/images/*.png
    test/images/*.png
    annotations/train_coco_amodal.json
    annotations/val_coco_amodal.json
    annotations/test_manifest.json
  experiments/results/aisformer_baseline_v1/aisformer_goji_dataset.zip
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step1_adaptive_gate import (
    LEAF_OVERLAY_PY,
    V8_MANIFEST,
    load_module,
)
from experiments.runners.run_draft5_cv_step2_baselines import (
    EXCLUDED_CLEAR,
    _fast_leaf_mask,
)
from experiments.runners.run_draft5_cv_step5_o1_consistent_control import load_o1_fruit_ids
from experiments.runners.run_draft5_cv_step6_official_sam_yolo import _load_heldout_cases

OUT_ROOT = ROOT / "experiments/results/aisformer_baseline_v1"
DS_ROOT = OUT_ROOT / "dataset"


def mask_to_polygons(mask: np.ndarray, min_area: float = 16.0) -> list[list[float]]:
    """Convert all connected components of a binary mask into COCO polygon lists."""
    u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area or len(cnt) < 3:
            continue
        eps = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            approx = cnt.reshape(-1, 2)
        if len(approx) < 3:
            continue
        poly = [round(float(v), 2) for pt in approx for v in pt]
        if len(poly) >= 6:
            polys.append(poly)
    return polys


def mask_to_bbox(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    return [x0, y0, max(1.0, x1 - x0 + 1.0), max(1.0, y1 - y0 + 1.0)]


def mask_to_rle_counts(mask: np.ndarray) -> dict:
    """Compact uncompressed RLE (COCO-compatible; convertible via pycocotools)."""
    flat = np.asfortranarray(mask.astype(np.uint8)).ravel(order="F")
    counts = []
    prev = 0
    run = 0
    for v in flat:
        if v == prev:
            run += 1
        else:
            counts.append(run)
            prev = int(v)
            run = 1
    counts.append(run)
    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def build_split_jsons(o1_ids: set[int]) -> dict[str, int]:
    """Replicate Step 6's exact RNG seed (2026) and leaf overlay logic so train/val RGBs
    match YOLOv8n-seg exactly, while also recording exact visible and occluder masks."""
    renderer = load_module("leaf_overlay_ais", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()
    th, tw, _ = texture.shape
    tex_tile = np.tile(texture, ((256 // th) + 2, (256 // tw) + 2, 1))[:256, :256]
    rng = np.random.default_rng(2026)

    coco = {
        sp: {
            "info": {"description": f"Goji amodal {sp} split (exact match to Step 6 O1 split)"},
            "categories": [{"id": 1, "name": "goji", "supercategory": "fruit"}],
            "images": [],
            "annotations": [],
        }
        for sp in ("train", "val")
    }
    img_id = {"train": 1, "val": 1}
    ann_id = {"train": 1, "val": 1}

    for sp in ("train", "val"):
        (DS_ROOT / sp / "images").mkdir(parents=True, exist_ok=True)
    (DS_ROOT / "annotations").mkdir(parents=True, exist_ok=True)

    # Also cross-verify against Step 6 YOLO dataset images when available
    yolo_imgs = ROOT / "experiments/results/draft5_cv_upgrade_v1/step6_official_baselines/yolo_o1_amodal_dataset/images"
    exact_match = 0
    total_checked = 0

    with V8_MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fid = int(row["fruit_id"])
            if fid not in o1_ids:
                continue
            sp = "train" if row["split"] == "train" else "val"
            for side in ("left", "right"):
                rgb = np.asarray(Image.open(ROOT / row[f"{side}_image_path"]).convert("RGB"), dtype=np.uint8)
                amodal = np.asarray(Image.open(ROOT / row[f"{side}_mask_path"]).convert("L")) > 0
                amodal_polys = mask_to_polygons(amodal)
                if not amodal_polys:
                    continue
                ys, xs = np.nonzero(amodal)
                xy = np.stack((xs, ys), axis=1).astype(np.float32)
                c = xy.mean(axis=0)
                _, vecs = np.linalg.eigh((xy - c).T @ (xy - c))
                proj = (xy - c) @ vecs[:, 1]
                p_lo, p_hi = xy[int(np.argmin(proj))], xy[int(np.argmax(proj))]

                variants = (
                    [("clear", None), ("body", "body"), ("endpt", "endpt")]
                    if sp == "train"
                    else [("body", "body"), ("endpt", "endpt")]
                )
                for vname, mode in variants:
                    img_out = rgb.copy()
                    leaf = np.zeros((256, 256), dtype=bool)
                    if mode is not None:
                        angle = float(rng.uniform(-45.0, 45.0))
                        length = float(rng.uniform(110.0, 180.0))
                        width = float(rng.uniform(18.0, 48.0))
                        if mode == "body":
                            occ_c = c + rng.uniform(-10.0, 10.0, size=2)
                        else:
                            pole, other = (p_lo, p_hi) if rng.random() < 0.5 else (p_hi, p_lo)
                            occ_c = 0.90 * pole + 0.10 * other
                        cand_leaf = _fast_leaf_mask(256, 256, occ_c, length, width, angle)
                        if (amodal & (~cand_leaf)).sum() >= 60:
                            leaf = cand_leaf
                            sy, sx = int(rng.integers(0, th)), int(rng.integers(0, tw))
                            shifted = np.roll(np.roll(tex_tile, sy, axis=0), sx, axis=1)
                            shade = float(rng.uniform(0.82, 1.15))
                            img_out[leaf] = np.clip(shifted.astype(np.float32) * shade, 0, 255).astype(np.uint8)[leaf]

                    stem = f"{fid}_{side}_{vname}"
                    rel_file = f"{stem}.png"
                    Image.fromarray(img_out).save(DS_ROOT / sp / "images" / rel_file)

                    # Cross-check pixel identity with archived Step 6 YOLO dataset
                    y_ref = yolo_imgs / sp / rel_file
                    if y_ref.is_file():
                        total_checked += 1
                        if np.array_equal(img_out, np.asarray(Image.open(y_ref).convert("RGB"))):
                            exact_match += 1

                    visible = amodal & (~leaf)
                    occluded = amodal & leaf
                    vis_polys = mask_to_polygons(visible)
                    if not vis_polys:
                        vis_polys = amodal_polys

                    iid = img_id[sp]
                    img_id[sp] += 1
                    coco[sp]["images"].append({
                        "id": iid,
                        "file_name": rel_file,
                        "width": 256,
                        "height": 256,
                    })

                    aid = ann_id[sp]
                    ann_id[sp] += 1
                    amodal_area = float(amodal.sum())
                    vis_area = float(visible.sum())
                    occ_rate = float(occluded.sum() / max(1.0, amodal_area))
                    amodal_bbox = mask_to_bbox(amodal)
                    vis_bbox = mask_to_bbox(visible)

                    coco[sp]["annotations"].append({
                        "id": aid,
                        "image_id": iid,
                        "category_id": 1,
                        "iscrowd": 0,
                        "bbox": amodal_bbox,
                        "area": amodal_area,
                        "segmentation": amodal_polys,
                        "amodal_segmentation": amodal_polys,
                        "visible_mask": mask_to_rle_counts(visible),
                        "visible_polygons": vis_polys,
                        "inmodal_bbox": vis_bbox,
                        "visible_area": vis_area,
                        "occlude_rate": round(occ_rate, 6),
                        "occlusion_mode": mode or "clear",
                    })

    for sp in ("train", "val"):
        out_json = DS_ROOT / "annotations" / f"{sp}_coco_amodal.json"
        out_json.write_text(json.dumps(coco[sp]))

    print(
        f"Train: {len(coco['train']['images'])} imgs | Val: {len(coco['val']['images'])} imgs | "
        f"Pixel-exact match vs Step 6 YOLO dataset: {exact_match}/{total_checked}"
    )
    return {"train": len(coco["train"]["images"]), "val": len(coco["val"]["images"]), "exact_match": exact_match}


def build_test_split() -> int:
    """Export all 285 held-out evaluation views (45 screened clear + 50 mild + 50 body10 + 50 body30 + 50 endpoint30 + 40 severe)."""
    cases_210, cases_sev, valid_4occ = _load_heldout_cases()
    test_img_dir = DS_ROOT / "test" / "images"
    test_img_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for c in cases_210:
        img_id, group = int(c["id"]), c["group"]
        if group == "clear" and img_id in EXCLUDED_CLEAR:
            continue
        fname = f"{group}_{img_id}.png"
        Image.fromarray(c["rgb"]).save(test_img_dir / fname)
        manifest.append({
            "case": f"{group}_{img_id}",
            "group": group,
            "id": img_id,
            "file_name": fname,
            "roi": [float(v) for v in c["roi"]],
            "in_valid_4occ": (img_id, group) in valid_4occ,
        })

    for c in cases_sev:
        img_id = int(c["id"])
        fname = f"severe_{img_id}.png"
        Image.fromarray(c["rgb"]).save(test_img_dir / fname)
        manifest.append({
            "case": f"severe_{img_id}",
            "group": "severe",
            "id": img_id,
            "file_name": fname,
            "roi": [float(v) for v in c["roi"]],
            "in_valid_4occ": False,
        })

    (DS_ROOT / "annotations" / "test_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported test split: {len(manifest)} views")
    return len(manifest)


def main():
    if DS_ROOT.exists():
        shutil.rmtree(DS_ROOT)
    DS_ROOT.mkdir(parents=True)
    o1_ids = load_o1_fruit_ids()
    stats = build_split_jsons(o1_ids)
    n_test = build_test_split()

    zip_path = OUT_ROOT / "aisformer_goji_dataset.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(DS_ROOT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(DS_ROOT))
    print(f"Packed {zip_path} ({zip_path.stat().st_size / 1048576:.2f} MB) | stats={stats} | n_test={n_test}")


if __name__ == "__main__":
    main()
