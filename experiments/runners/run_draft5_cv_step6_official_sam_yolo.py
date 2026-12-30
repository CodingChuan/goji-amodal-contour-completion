"""Step 6 (Route 2): Official Pretrained Vision Baselines via Ultralytics:
  1. Official SAM (sam_b.pt / mobile_sam.pt, zero-shot Box Prompt using supplied ROI)
  2. Official YOLOv8n-seg (COCO-pretrained, fine-tuned on the exact 482 clean unoccluded train views / 78 val views)

Evaluated on the exact same 290 cross-session views (common n=49 body30 / n=199 pooled / n=40 natural severe)
using the identical C++ exact longest inscribed segment solver (exact_chord.dylib) and unified latency timing.

Usage (requires internet once to install ultralytics and download official weights):
  /usr/bin/python3 -m pip install --user ultralytics
  /usr/bin/python3 experiments/runners/run_draft5_cv_step6_official_sam_yolo.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step1_adaptive_gate import LEAF_OVERLAY_PY, V8_MANIFEST, load_module
from experiments.runners.run_draft5_cv_step2_baselines import (
    EXCLUDED_CLEAR,
    REFERENCES,
    RUN208,
    RUN209,
    RUN210,
    RUN225,
    RUN228,
    _fast_leaf_mask,
    chord,
    clean_mask,
    set_seed,
)
from experiments.runners.run_draft5_cv_step5_o1_consistent_control import load_o1_fruit_ids

STEP1_OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step1_adaptive_gate"
OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step6_official_baselines"
OUT.mkdir(parents=True, exist_ok=True)


def _load_heldout_cases():
    per_case_s1 = {(int(r["id"]), r["group"]): r for r in csv.DictReader((STEP1_OUT / "per_case.csv").open())}
    valid_4occ = {
        (int(r["id"]), r["group"]) for r in per_case_s1.values()
        if r["group"] in ("natural_mild", "body10", "body30", "endpoint30")
        and r["full_abs_err_px"] and r["adaptive_abs_err_px"]
    }

    source_lookup = {}
    for idx, folder in enumerate((RUN208, RUN209)):
        rec = json.loads((folder / "prediction_receipt.json").read_text())
        frozen = json.loads((ROOT / rec["input_binding"]["path"]).read_text())
        for row, pred_ref in zip(frozen["rows"], rec["outputs"]):
            pred = json.loads((ROOT / pred_ref["path"]).read_text())
            for out_row in pred["rows"]:
                if out_row["arm"] != "completed":
                    continue
                cond = out_row["condition"]
                if idx == 1:
                    group, rgb_key = "endpoint30", "rgb"
                elif cond == "natural":
                    group = "clear" if row["grade"] == "o1" else "natural_mild"
                    rgb_key = "rgb"
                else:
                    group = "body10" if cond == "light" else "body30"
                    rgb_key = f"{cond}_rgb"
                source_lookup[(row["id"], group)] = (ROOT / row["ready"]["path"], rgb_key)

    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_ep = json.loads(REFERENCES.read_text())["images"]

    cases_210 = []
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id, group = rec["id"], rec["group"]
        ready_p, rgb_k = source_lookup[(img_id, group)]
        with np.load(ready_p, allow_pickle=False) as d:
            rgb, roi, tr = d[rgb_k], d["roi"], d["input_to_source"]
            reference = d["reference"] if "reference" in d else None
        ann = ref_ep[str(img_id)]
        cases_210.append(dict(id=img_id, group=group, rgb=rgb, roi=roi, tr=tr,
                              reference=reference, ref_len=math.dist(ann["top"], ann["tail"])))

    sev_refs = {int(r["id"]): float(r["reference_length_px"]) for r in csv.DictReader((RUN228 / "retest/per_image.csv").open())}
    sev_in = {r["id"]: r for r in json.loads((RUN225 / "inputs.json").read_text())}
    cases_sev = []
    for k, ref_len in sorted(sev_refs.items()):
        with np.load(ROOT / sev_in[k]["arms"]["removed"]["path"], allow_pickle=False) as d:
            cases_sev.append(dict(id=k, rgb=d["rgb"], roi=d["roi"], tr=d["transform"], ref_len=ref_len))

    return cases_210, cases_sev, valid_4occ


def _mask_to_yolo_polygon(mask: np.ndarray) -> list[float] | None:
    """Convert largest binary component to a normalized YOLO-seg polygon using OpenCV."""
    import cv2
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 50 or len(cnt) < 4:
        return None
    eps = 0.005 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = cnt.reshape(-1, 2)
    h, w = mask.shape
    coords = []
    for x, y in approx:
        coords.extend([round(float(x) / w, 6), round(float(y) / h, 6)])
    return coords


def export_o1_yolo_seg_dataset(o1_ids: set[int]) -> Path:
    """Export 482 O1 train views (x2: original + occluded = 964) and 78 O1 val views (occluded) to YOLO-seg format."""
    ds_root = OUT / "yolo_o1_amodal_dataset"
    yaml_path = ds_root / "data.yaml"
    if yaml_path.is_file():
        return yaml_path

    renderer = load_module("leaf_overlay_s6", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()
    th, tw, _ = texture.shape
    tex_tile = np.tile(texture, ((256 // th) + 2, (256 // tw) + 2, 1))[:256, :256]
    rng = np.random.default_rng(2026)

    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    with V8_MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fid = int(row["fruit_id"])
            if fid not in o1_ids:
                continue
            sp = "train" if row["split"] == "train" else "val"
            for side in ("left", "right"):
                rgb = np.asarray(Image.open(ROOT / row[f"{side}_image_path"]).convert("RGB"), dtype=np.uint8)
                mask = np.asarray(Image.open(ROOT / row[f"{side}_mask_path"]).convert("L")) > 0
                poly = _mask_to_yolo_polygon(mask)
                if poly is None:
                    continue
                ys, xs = np.nonzero(mask)
                xy = np.stack((xs, ys), axis=1).astype(np.float32)
                c = xy.mean(axis=0)
                _, vecs = np.linalg.eigh((xy - c).T @ (xy - c))
                proj = (xy - c) @ vecs[:, 1]
                p_lo, p_hi = xy[int(np.argmin(proj))], xy[int(np.argmax(proj))]

                # Generate occluded versions (3 variants per train view: 1 clear + 1 body + 1 endpoint; 2 per val view)
                variants = [("clear", None), ("body", "body"), ("endpt", "endpt")] if sp == "train" else [("body", "body"), ("endpt", "endpt")]
                for vname, mode in variants:
                    img_out = rgb.copy()
                    if mode is not None:
                        angle = float(rng.uniform(-45.0, 45.0))
                        length = float(rng.uniform(110.0, 180.0))
                        width = float(rng.uniform(18.0, 48.0))
                        if mode == "body":
                            occ_c = c + rng.uniform(-10.0, 10.0, size=2)
                        else:
                            pole, other = (p_lo, p_hi) if rng.random() < 0.5 else (p_hi, p_lo)
                            occ_c = 0.90 * pole + 0.10 * other
                        leaf = _fast_leaf_mask(256, 256, occ_c, length, width, angle)
                        if (mask & (~leaf)).sum() >= 60:
                            sy, sx = int(rng.integers(0, th)), int(rng.integers(0, tw))
                            shifted = np.roll(np.roll(tex_tile, sy, axis=0), sx, axis=1)
                            shade = float(rng.uniform(0.82, 1.15))
                            img_out[leaf] = np.clip(shifted.astype(np.float32) * shade, 0, 255).astype(np.uint8)[leaf]
                    stem = f"{fid}_{side}_{vname}"
                    Image.fromarray(img_out).save(ds_root / "images" / sp / f"{stem}.png")
                    label_line = "0 " + " ".join(map(str, poly)) + "\n"
                    (ds_root / "labels" / sp / f"{stem}.txt").write_text(label_line)
                    counts[sp] += 1

    yaml_path.write_text(
        f"path: {ds_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: goji\n"
    )
    print(f"Exported YOLO-seg O1 amodal dataset: train={counts['train']}, val={counts['val']}", flush=True)
    return yaml_path


def evaluate_predictor(name: str, predict_mask_fn, cases_210, cases_sev, valid_4occ):
    g_errs = {g: [] for g in ("clear_screened", "natural_mild", "body10", "body30_n49", "endpoint30", "pooled_n199", "natural_severe_n40")}
    g_mapes = {g: [] for g in g_errs}
    g_ious = {g: [] for g in ("clear_screened", "body10", "body30_n49", "endpoint30")}
    t_model, t_chord, t_total = [], [], []

    for c in cases_210:
        t0 = monotonic()
        mask = predict_mask_fn(c["rgb"], c["roi"])
        t1 = monotonic()
        ln = chord(mask, c["tr"]) if (mask is not None and mask.sum() >= 10) else None
        t2 = monotonic()
        if (c["id"], c["group"]) in valid_4occ:
            t_model.append((t1 - t0) * 1000.0)
            t_chord.append((t2 - t1) * 1000.0)
            t_total.append((t2 - t0) * 1000.0)
        if ln is None:
            continue
        err = abs(ln["length_px"] - c["ref_len"])
        mape = 100.0 * err / c["ref_len"]
        iou = float((mask & c["reference"]).sum() / max(1, (mask | c["reference"]).sum())) if c["reference"] is not None else None
        if c["group"] == "clear":
            if c["id"] not in EXCLUDED_CLEAR:
                g_errs["clear_screened"].append(err); g_mapes["clear_screened"].append(mape); g_ious["clear_screened"].append(iou)
        elif (c["id"], c["group"]) in valid_4occ:
            gk = "body30_n49" if c["group"] == "body30" else c["group"]
            g_errs[gk].append(err); g_mapes[gk].append(mape)
            if gk in g_ious and iou is not None:
                g_ious[gk].append(iou)
            g_errs["pooled_n199"].append(err); g_mapes["pooled_n199"].append(mape)

    for c in cases_sev:
        mask = predict_mask_fn(c["rgb"], c["roi"])
        ln = chord(mask, c["tr"]) if (mask is not None and mask.sum() >= 10) else None
        if ln is not None:
            err = abs(ln["length_px"] - c["ref_len"])
            g_errs["natural_severe_n40"].append(err)
            g_mapes["natural_severe_n40"].append(100.0 * err / c["ref_len"])

    res = dict(
        timing_ms=dict(
            model_med=round(float(np.median(t_model)), 2),
            chord_med=round(float(np.median(t_chord)), 2),
            total_med=round(float(np.median(t_total)), 2),
        ),
        groups={
            g: dict(
                n=len(g_errs[g]),
                mae_px=round(float(np.mean(g_errs[g])), 2) if g_errs[g] else None,
                mape_pct=round(float(np.mean(g_mapes[g])), 2) if g_mapes[g] else None,
                iou=round(float(np.mean(g_ious[g])), 4) if g in g_ious and g_ious[g] else None,
            )
            for g in g_errs
        },
    )
    print(f"\n=== Official Baseline: {name} ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    return res


def main():
    set_seed(2026)
    try:
        from ultralytics import SAM, YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. Please run:\n"
            "  /usr/bin/python3 -m pip install --user ultralytics\n"
            "and then re-run this script."
        ) from exc

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cases_210, cases_sev, valid_4occ = _load_heldout_cases()
    results = {}

    # 1. Official SAM (sam_b.pt) zero-shot with exact supplied ROI box prompt
    print("Loading official SAM (sam_b.pt)...", flush=True)
    sam = SAM("sam_b.pt")
    def sam_predict(rgb: np.ndarray, roi: np.ndarray) -> np.ndarray:
        l, t, r, b = map(float, roi)
        out = sam.predict(rgb, bboxes=[[l, t, r, b]], device=device, verbose=False)
        if not out or out[0].masks is None or len(out[0].masks.data) == 0:
            return np.zeros((256, 256), dtype=bool)
        m = out[0].masks.data[0].cpu().numpy() > 0.5
        return clean_mask(m.astype(np.float32), 0.5)

    results["SAM_ViT_B_ZeroShot"] = evaluate_predictor("SAM (ViT-B, Box Prompt)", sam_predict, cases_210, cases_sev, valid_4occ)

    # 2. Official YOLOv8n-seg (COCO pretrained) fine-tuned on O1-only clean amodal dataset
    o1_ids = load_o1_fruit_ids()
    yaml_path = export_o1_yolo_seg_dataset(o1_ids)
    yolo = YOLO("yolov8n-seg.pt")
    yolo.train(
        data=str(yaml_path),
        epochs=25,
        imgsz=256,
        batch=16,
        device=device,
        project=str(OUT / "yolo_runs"),
        name="yolov8n_seg_o1_amodal",
        exist_ok=True,
        verbose=False,
    )
    best_pt = OUT / "yolo_runs/yolov8n_seg_o1_amodal/weights/best.pt"
    yolo_best = YOLO(str(best_pt))

    def yolo_predict(rgb: np.ndarray, roi: np.ndarray) -> np.ndarray:
        out = yolo_best.predict(rgb, imgsz=256, conf=0.10, device=device, verbose=False)
        if not out or out[0].masks is None or len(out[0].masks.data) == 0:
            return np.zeros((256, 256), dtype=bool)
        # Pick instance with highest overlap with target ROI
        l, t, r, b = map(int, roi)
        roi_m = np.zeros((256, 256), dtype=bool); roi_m[t:b, l:r] = True
        masks = out[0].masks.data.cpu().numpy() > 0.5
        best_m, best_ov = None, -1
        for m in masks:
            if m.shape != (256, 256):
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((256, 256), Image.NEAREST)) > 0
            ov = int((m & roi_m).sum())
            if ov > best_ov:
                best_ov, best_m = ov, m
        return clean_mask(best_m.astype(np.float32), 0.5) if best_m is not None else np.zeros((256, 256), dtype=bool)

    results["YOLOv8n_seg_O1_Finetuned"] = evaluate_predictor("YOLOv8n-seg (COCO Pretrained + O1 Finetuned)", yolo_predict, cases_210, cases_sev, valid_4occ)

    out_path = OUT / "official_baselines_summary.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved official baselines summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
