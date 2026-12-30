#!/usr/bin/env python3
"""
Step 8: P1 Rigor Closure Experiments
  1. Strict paired comparison & coverage audit: BGR-fixed YOLOv8n-seg vs. Ours (Supplied & Auto Box)
     on all common samples (natural_mild n=50, endpoint30 n=50, pooled_n199 with 100 fruit clusters,
     natural_severe n=40) with paired/clustered 95% bootstrap CIs and Wilcoxon signed-rank p-values.
  2. Full end-to-end 3-seed stability (seeds 2026, 2027, 2028) for AutoBoxDetector (25 epochs each)
     plugged into the complete automated contour completion + exact chord pipeline on all 290 views.
  3. True contour-quality metrics on all ground-truth mask splits (clear_screened n=45, body10 n=50,
     body30 n=49, endpoint30 n=50): Mask IoU, Boundary IoU (Cheng et al. CVPR 2021, 2% diagonal d=7 px),
     ASSD (px), and HD95 (px) across Ours, Fixed B-Spline, SAM (BGR-fixed), YOLOv8n-seg (BGR-fixed),
     and clean scratch U-Net baselines.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step2_baselines import (
    EXCLUDED_CLEAR,
    LEAF_OVERLAY_PY,
    REFERENCES,
    RUN208,
    RUN209,
    RUN210,
    RUN225,
    RUN228,
    StandardUNet,
    chord,
    clean_mask,
    load_module,
    set_seed,
)
from stereo_goji.goji_visible_enclosing_ellipse import enclosing_ellipse
from experiments.runners.run_draft5_cv_step3b_auto_detector import (
    GojiBoxDataset,
    LightweightBoxDetector,
    box_iou_batch,
    eval_mod,
    severe_mod,
    recover_leaf_split_fruit,
)
from stereo_goji.draft5_endpoint_occlusion_gate import detect_endpoint_occlusion

STEP1_OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step1_adaptive_gate"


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
                    group, rgb_key, raw_key = "endpoint30", "rgb", "raw"
                elif cond == "natural":
                    group = "clear" if row["grade"] == "o1" else "natural_mild"
                    rgb_key, raw_key = "rgb", "raw"
                else:
                    group = "body10" if cond == "light" else "body30"
                    rgb_key, raw_key = f"{cond}_rgb", f"{cond}_raw"
                source_lookup[(row["id"], group)] = (ROOT / row["ready"]["path"], rgb_key, raw_key)

    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_ep = json.loads(REFERENCES.read_text())["images"]

    cases_210 = []
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id, group = rec["id"], rec["group"]
        ready_p, rgb_k, raw_k = source_lookup[(img_id, group)]
        with np.load(ready_p, allow_pickle=False) as d:
            rgb, raw, roi, tr = d[rgb_k], d[raw_k].astype(bool), d["roi"], d["input_to_source"]
            gt_mask = (d["reference"] > 0) if "reference" in d else None
        ann = ref_ep[str(img_id)]
        cases_210.append(dict(
            id=img_id,
            group=group,
            rgb=rgb,
            raw=raw,
            roi=roi,
            tr=tr,
            gt_mask=gt_mask,
            clear_screened=(img_id not in EXCLUDED_CLEAR),
            ref_len=math.dist(ann["top"], ann["tail"]),
        ))

    sev_refs = {int(r["id"]): float(r["reference_length_px"]) for r in csv.DictReader((RUN228 / "retest/per_image.csv").open())}
    sev_in = {r["id"]: r for r in json.loads((RUN225 / "inputs.json").read_text())}
    cases_sev = []
    for k, ref_len in sorted(sev_refs.items()):
        with np.load(ROOT / sev_in[k]["arms"]["removed"]["path"], allow_pickle=False) as d:
            cases_sev.append(dict(id=k, rgb=d["rgb"], raw=d["weak"].astype(bool), roi=d["roi"], tr=d["transform"], ref_len=ref_len))

    return cases_210, cases_sev, valid_4occ

OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step8_p1_rigor_closure"
YOLO_BEST = ROOT / "experiments/results/draft5_cv_upgrade_v1/step6_official_baselines/yolo_runs/yolov8n_seg_o1_amodal/weights/best.pt"
STEP3B_CKPT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step3_full_automation/auto_box_detector.pt"
STEP5_DIR = ROOT / "experiments/results/draft5_cv_upgrade_v1/step5_o1_consistent_control"


# ---------------------------------------------------------------------------
# True Contour Metrics: Mask IoU, Boundary IoU (Cheng et al. 2021), ASSD, HD95
# ---------------------------------------------------------------------------
def _mask_to_boundary_band(mask: np.ndarray, dilation_px: int = 7) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    dist = distance_transform_edt(padded)[1:-1, 1:-1]
    return (dist > 0) & (dist <= dilation_px)


def _mask_to_1px_contour(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = binary_erosion(padded)[1:-1, 1:-1]
    return m & (~eroded)


def compute_contour_metrics(pred: np.ndarray, gt: np.ndarray, boundary_d: int = 7) -> dict[str, float]:
    p = pred.astype(bool)
    g = gt.astype(bool)
    # 1. Standard Mask IoU
    inter = int((p & g).sum())
    union = int((p | g).sum())
    mask_iou = float(inter / max(1, union))

    # 2. Boundary IoU (Cheng et al. CVPR 2021, dilation = 2% of 256*sqrt(2) ~= 7 px)
    pb = _mask_to_boundary_band(p, boundary_d)
    gb = _mask_to_boundary_band(g, boundary_d)
    b_inter = int((pb & gb).sum())
    b_union = int((pb | gb).sum())
    boundary_iou = float(b_inter / max(1, b_union))

    # 3. ASSD & HD95
    pc = _mask_to_1px_contour(p)
    gc = _mask_to_1px_contour(g)
    if not pc.any() or not gc.any():
        return dict(mask_iou=mask_iou, boundary_iou=boundary_iou, assd_px=float("nan"), hd95_px=float("nan"))
    dist_to_g = distance_transform_edt(~gc)
    dist_to_p = distance_transform_edt(~pc)
    d_p2g = dist_to_g[pc]
    d_g2p = dist_to_p[gc]
    assd = float(0.5 * (d_p2g.mean() + d_g2p.mean()))
    hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
    return dict(mask_iou=mask_iou, boundary_iou=boundary_iou, assd_px=assd, hd95_px=hd95)


# ---------------------------------------------------------------------------
# Bootstrap CI helpers
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(diffs: np.ndarray, clusters: list[str] | None = None, n_boot: int = 5000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=np.float64)
    if clusters is None:
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        means = diffs[idx].mean(axis=1)
    else:
        uniq = sorted(set(clusters))
        c_map = {u: [] for u in uniq}
        for i, c in enumerate(clusters):
            c_map[c].append(diffs[i])
        c_arrs = [np.asarray(c_map[u], dtype=np.float64) for u in uniq]
        n_c = len(c_arrs)
        means = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, n_c, size=n_c)
            vals = np.concatenate([c_arrs[k] for k in pick])
            means[b] = vals.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(diffs.mean()), 2), [round(float(lo), 2), round(float(hi), 2)]


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d).pvalue)


# ---------------------------------------------------------------------------
# E2E Automated Pipeline Evaluator for any Box Detector
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_auto_box_e2e(detector, cases_210, cases_sev, valid_4occ, device, mild_pred, entry, heavy_pred, aspect):
    detector.eval()

    def predict_auto_roi(rgb: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(device)
        b = detector(x)[0].cpu().numpy() * 256.0
        l = max(0, int(math.floor(b[0])) - 6)
        t = max(0, int(math.floor(b[1])) - 6)
        r = min(256, int(math.ceil(b[2])) + 6)
        bot = min(256, int(math.ceil(b[3])) + 6)
        if r - l < 16 or bot - t < 16:
            return np.array([32, 16, 224, 240], dtype=int)
        return np.array([l, t, r, bot], dtype=int)

    def iou_box(a, b) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        ub = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        return float(inter / max(1, ua + ub - inter))

    def run_one(rgb, raw, auto_roi, tr):
        l, t, r, b = map(int, auto_roi)
        roi_m = np.zeros_like(raw, dtype=bool)
        roi_m[t:b, l:r] = True
        raw_in = raw & roi_m
        if raw_in.sum() < 10:
            return np.zeros_like(raw, dtype=bool), None
        assoc = recover_leaf_split_fruit(rgb, raw_in)
        if assoc.visible.any():
            mask, _ = severe_mod.complete(entry, heavy_pred, rgb, raw_in, auto_roi, aspect)
        else:
            mask = np.zeros_like(raw, dtype=bool)
        if not mask.any():
            try:
                mask = mild_pred.predict(rgb, raw_in, auto_roi)[1]
            except Exception:
                mask = np.zeros_like(raw, dtype=bool)
        trig, _ = detect_endpoint_occlusion(rgb, raw_in, auto_roi)
        if trig:
            emask, _ = enclosing_ellipse(raw_in)
            if emask is not None:
                mask = emask
        ln = chord(mask, tr) if mask.sum() >= 10 else None
        return mask, ln

    per_case_210 = {}
    per_case_sev = {}
    box_ious_all = []
    recalls_all = []

    for c in cases_210:
        aroi = predict_auto_roi(c["rgb"])
        biou = iou_box(aroi, c["roi"])
        box_ious_all.append(biou)
        recalls_all.append(1.0 if biou >= 0.50 else 0.0)
        mask, ln = run_one(c["rgb"], c["raw"], aroi, c["tr"])
        err = abs(ln["length_px"] - c["ref_len"]) if ln is not None else None
        per_case_210[(c["id"], c["group"])] = dict(mask=mask, err=err, box_iou=biou, group=c["group"])

    for c in cases_sev:
        aroi = predict_auto_roi(c["rgb"])
        biou = iou_box(aroi, c["roi"])
        box_ious_all.append(biou)
        recalls_all.append(1.0 if biou >= 0.50 else 0.0)
        mask, ln = run_one(c["rgb"], c["raw"], aroi, c["tr"])
        err = abs(ln["length_px"] - c["ref_len"]) if ln is not None else None
        per_case_sev[c["id"]] = dict(mask=mask, err=err, box_iou=biou)

    def _mae(vals):
        v = [x for x in vals if x is not None]
        return round(float(np.mean(v)), 2) if v else None

    pooled_errs = [
        per_case_210[(c["id"], c["group"])]["err"]
        for c in cases_210
        if c["group"] in ("natural_mild", "body10", "body30", "endpoint30") and (c["id"], c["group"]) in valid_4occ
    ]
    ep_errs = [per_case_210[(c["id"], c["group"])]["err"] for c in cases_210 if c["group"] == "endpoint30"]
    mild_errs = [per_case_210[(c["id"], c["group"])]["err"] for c in cases_210 if c["group"] == "natural_mild"]
    sev_errs = [per_case_sev[c["id"]]["err"] for c in cases_sev]

    summary = dict(
        mean_box_iou_all290=round(float(np.mean(box_ious_all)), 4),
        recall_iou50_all290_pct=round(100.0 * float(np.mean(recalls_all)), 2),
        natural_mild_n50_mae=_mae(mild_errs),
        endpoint30_n50_mae=_mae(ep_errs),
        pooled_n199_mae=_mae(pooled_errs),
        natural_severe_n40_mae=_mae(sev_errs),
        solved_pooled=f"{sum(x is not None for x in pooled_errs)}/{len(pooled_errs)}",
        solved_severe=f"{sum(x is not None for x in sev_errs)}/{len(sev_errs)}",
    )
    return summary, per_case_210, per_case_sev


def train_box_detector_seed(seed: int, texture, device, epochs: int = 25):
    set_seed(seed)
    tr_b = DataLoader(GojiBoxDataset("train", texture, seed=seed), batch_size=16, shuffle=True, num_workers=0)
    va_b = DataLoader(GojiBoxDataset("validation", texture, seed=seed + 100), batch_size=16, shuffle=False, num_workers=0)
    det = LightweightBoxDetector().to(device)
    opt = torch.optim.AdamW(det.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_biou, best_state = -1.0, None
    t0 = monotonic()
    for _ in range(epochs):
        det.train()
        for rgb, box in tr_b:
            rgb, box = rgb.to(device), box.to(device)
            opt.zero_grad()
            pred = det(rgb)
            loss = F.smooth_l1_loss(pred, box) + (1.0 - box_iou_batch(pred, box)).mean()
            loss.backward()
            opt.step()
        sched.step()
        det.eval()
        ious = []
        with torch.no_grad():
            for rgb, box in va_b:
                ious.extend(box_iou_batch(det(rgb.to(device)), box.to(device)).cpu().tolist())
        val_iou = float(np.mean(ious))
        if val_iou > best_biou:
            best_biou = val_iou
            best_state = {k: v.detach().cpu().clone() for k, v in det.state_dict().items()}
    det.load_state_dict(best_state)
    print(f"[AutoBox seed={seed}] {epochs} ep in {monotonic()-t0:.1f}s | best_val_box_iou={best_biou:.4f}", flush=True)
    return det, round(best_biou, 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device_str = "mps" if torch.backends.mps.is_available() else "cpu"
    cases_210, cases_sev, valid_4occ = _load_heldout_cases()

    # Shared geometric predictors
    mild_pred = eval_mod.runtime.mild.clear.inference.Predictor()
    entry = eval_mod.WORKBOOK.prior.load_entry()
    heavy_pred = eval_mod.WORKBOOK.prior.severe.clear.inference.Predictor()
    aspect = eval_mod.read(entry.RUN113 / "predictions/receipt.json")["aspect"]

    # =========================================================================
    # PART A: Collect per-case masks & length errors for Ours (Supplied), Fixed B-Spline,
    #         SAM (BGR-fixed), YOLOv8n-seg (BGR-fixed), and Clean U-Net 4ch/5ch
    # =========================================================================
    print("Part A: Running Supplied-Box Ours, Fixed B-Spline, SAM (BGR), YOLOv8n-seg (BGR), U-Net 4ch/5ch...", flush=True)
    from ultralytics import SAM, YOLO

    sam = SAM("sam_b.pt")
    yolo_best = YOLO(str(YOLO_BEST))

    # Load clean U-Net 4ch and 5ch checkpoints if saved, or skip if not saved
    unet4_ckpt = STEP5_DIR / "UNet_4ch_O1_Clean.pt"
    unet5_ckpt = STEP5_DIR / "UNet_5ch_O1_Consistent.pt"
    unet4 = unet5 = None
    if unet4_ckpt.is_file():
        unet4 = StandardUNet(in_ch=4, base=24).to(device)
        unet4.load_state_dict(torch.load(unet4_ckpt, map_location="cpu", weights_only=True))
        unet4.eval()
    if unet5_ckpt.is_file():
        unet5 = StandardUNet(in_ch=5, base=24).to(device)
        unet5.load_state_dict(torch.load(unet5_ckpt, map_location="cpu", weights_only=True))
        unet5.eval()

    def _predict_sam_bgr(rgb, roi):
        bgr = rgb[..., ::-1].copy()
        l, t, r, b = map(float, roi)
        out = sam.predict(bgr, bboxes=[[l, t, r, b]], device=device_str, verbose=False)
        if not out or out[0].masks is None or len(out[0].masks.data) == 0:
            return np.zeros((256, 256), dtype=bool)
        return clean_mask((out[0].masks.data[0].cpu().numpy() > 0.5).astype(np.float32), 0.5)

    def _predict_yolo_bgr(rgb):
        bgr = rgb[..., ::-1].copy()
        out = yolo_best.predict(bgr, imgsz=256, conf=0.05, device=device_str, verbose=False)
        if not out or out[0].masks is None or len(out[0].masks.data) == 0:
            return np.zeros((256, 256), dtype=bool)
        confs = out[0].boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confs))
        m = out[0].masks.data[best_idx].cpu().numpy()
        if m.shape != (256, 256):
            import cv2
            m = cv2.resize(m.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR)
        return clean_mask((m > 0.5).astype(np.float32), 0.5)

    @torch.no_grad()
    def _predict_unet(net, rgb, raw, roi, in_ch):
        roi_m = np.zeros((256, 256), dtype=np.float32)
        l, t, r, b = map(int, roi)
        roi_m[t:b, l:r] = 1.0
        chans = [rgb.astype(np.float32).transpose(2, 0, 1) / 255.0, roi_m[None]]
        if in_ch == 5:
            chans.append((raw & (roi_m > 0.5)).astype(np.float32)[None])
        x = np.concatenate(chans, axis=0)
        prob = torch.sigmoid(net(torch.from_numpy(x[None]).to(device))[0])[0, 0].cpu().numpy()
        return clean_mask(prob, 0.5)

    @torch.no_grad()
    def _predict_ours_supplied(c, use_gate: bool = True):
        # Match Step 1: fixed B-spline mask is mild_pred, or adaptive gate switches to ellipse
        raw_in = c["raw"]
        roi = c["roi"]
        if c["group"] == "natural_severe":
            # Heavy completion branch
            assoc = recover_leaf_split_fruit(c["rgb"], raw_in)
            m, _ = severe_mod.complete(entry, heavy_pred, c["rgb"], raw_in, roi, aspect) if assoc.visible.any() else (np.zeros_like(raw_in), None)
            if not m.any():
                try:
                    m = mild_pred.predict(c["rgb"], raw_in, roi)[1]
                except Exception:
                    m = np.zeros_like(raw_in, dtype=bool)
            if use_gate:
                trig, _ = detect_endpoint_occlusion(c["rgb"], raw_in, roi)
                if trig:
                    em, _ = enclosing_ellipse(raw_in)
                    if em is not None:
                        m = em
            return m
        # 250-case run210: mild_pred + optional adaptive gate
        try:
            m = mild_pred.predict(c["rgb"], raw_in, roi)[1]
        except Exception:
            m = np.zeros_like(raw_in, dtype=bool)
        if use_gate:
            trig, _ = detect_endpoint_occlusion(c["rgb"], raw_in, roi)
            if trig:
                em, _ = enclosing_ellipse(raw_in)
                if em is not None:
                    m = em
        return m

    methods_210 = {k: {} for k in ("ours_supplied", "fixed_bspline", "sam_bgr", "yolo_bgr")}
    methods_sev = {k: {} for k in ("ours_supplied", "sam_bgr", "yolo_bgr")}
    if unet4 is not None:
        methods_210["unet4_clean"] = {}
    if unet5 is not None:
        methods_210["unet5_consistent"] = {}

    for c in cases_210:
        key = (c["id"], c["group"])
        # Ours supplied & fixed B-spline
        m_fix = _predict_ours_supplied(c, use_gate=False)
        m_our = _predict_ours_supplied(c, use_gate=True)
        m_sam = _predict_sam_bgr(c["rgb"], c["roi"])
        m_yol = _predict_yolo_bgr(c["rgb"])
        for name, m in (("fixed_bspline", m_fix), ("ours_supplied", m_our), ("sam_bgr", m_sam), ("yolo_bgr", m_yol)):
            ln = chord(m, c["tr"]) if (m is not None and m.sum() >= 10) else None
            err = abs(ln["length_px"] - c["ref_len"]) if ln is not None else None
            methods_210[name][key] = dict(mask=m, err=err)
        if unet4 is not None:
            m_u4 = _predict_unet(unet4, c["rgb"], c["raw"], c["roi"], 4)
            ln = chord(m_u4, c["tr"]) if m_u4.sum() >= 10 else None
            methods_210["unet4_clean"][key] = dict(mask=m_u4, err=abs(ln["length_px"] - c["ref_len"]) if ln else None)
        if unet5 is not None:
            m_u5 = _predict_unet(unet5, c["rgb"], c["raw"], c["roi"], 5)
            ln = chord(m_u5, c["tr"]) if m_u5.sum() >= 10 else None
            methods_210["unet5_consistent"][key] = dict(mask=m_u5, err=abs(ln["length_px"] - c["ref_len"]) if ln else None)

    for c in cases_sev:
        c_sev = dict(c, group="natural_severe")
        m_our = _predict_ours_supplied(c_sev, use_gate=True)
        m_sam = _predict_sam_bgr(c["rgb"], c["roi"])
        m_yol = _predict_yolo_bgr(c["rgb"])
        for name, m in (("ours_supplied", m_our), ("sam_bgr", m_sam), ("yolo_bgr", m_yol)):
            ln = chord(m, c["tr"]) if (m is not None and m.sum() >= 10) else None
            err = abs(ln["length_px"] - c["ref_len"]) if ln is not None else None
            methods_sev[name][c["id"]] = dict(mask=m, err=err)

    # =========================================================================
    # PART B: Full End-to-End 3-Seed Stability for AutoBoxDetector (seeds 2026, 2027, 2028)
    # =========================================================================
    print("\nPart B: Running 3-seed end-to-end AutoBox stability (25 epochs each)...", flush=True)
    renderer = load_module("leaf_overlay_s8", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()

    seed_results = {}
    auto_seed2026_210 = None
    auto_seed2026_sev = None

    for seed in (2026, 2027, 2028):
        ckpt_path = OUT / f"auto_box_seed{seed}.pt"
        if seed == 2026 and STEP3B_CKPT.is_file():
            det = LightweightBoxDetector().to(device)
            det.load_state_dict(torch.load(STEP3B_CKPT, map_location="cpu", weights_only=True))
            val_biou = 0.8218
            print(f"[AutoBox seed=2026] loaded existing 25-epoch checkpoint (val_box_iou=0.8218)", flush=True)
        elif ckpt_path.is_file():
            det = LightweightBoxDetector().to(device)
            det.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            val_biou = None
            print(f"[AutoBox seed={seed}] loaded existing checkpoint {ckpt_path.name}", flush=True)
        else:
            det, val_biou = train_box_detector_seed(seed, texture, device, epochs=25)
            torch.save(det.state_dict(), ckpt_path)

        e2e_sum, p210, psev = evaluate_auto_box_e2e(det, cases_210, cases_sev, valid_4occ, device, mild_pred, entry, heavy_pred, aspect)
        e2e_sum["val_box_iou"] = val_biou
        seed_results[str(seed)] = e2e_sum
        print(f"  -> seed={seed} E2E: {json.dumps(e2e_sum)}", flush=True)
        if seed == 2026:
            auto_seed2026_210 = p210
            auto_seed2026_sev = psev

    def _mean_std(vals):
        v = [float(x) for x in vals if x is not None]
        return dict(values=v, mean=round(float(np.mean(v)), 2), std=round(float(np.std(v)), 2))

    def _mean_std_4(vals):
        v = [float(x) for x in vals if x is not None]
        return dict(values=v, mean=round(float(np.mean(v)), 4), std=round(float(np.std(v)), 4))

    multiseed_e2e_summary = dict(
        seeds=[2026, 2027, 2028],
        per_seed=seed_results,
        aggregate=dict(
            val_box_iou=_mean_std_4([seed_results[str(s)]["val_box_iou"] for s in (2026, 2027, 2028)]),
            test_mean_box_iou_all290=_mean_std_4([seed_results[str(s)]["mean_box_iou_all290"] for s in (2026, 2027, 2028)]),
            test_recall_iou50_all290_pct=_mean_std([seed_results[str(s)]["recall_iou50_all290_pct"] for s in (2026, 2027, 2028)]),
            natural_mild_n50_mae=_mean_std([seed_results[str(s)]["natural_mild_n50_mae"] for s in (2026, 2027, 2028)]),
            endpoint30_n50_mae=_mean_std([seed_results[str(s)]["endpoint30_n50_mae"] for s in (2026, 2027, 2028)]),
            pooled_n199_mae=_mean_std([seed_results[str(s)]["pooled_n199_mae"] for s in (2026, 2027, 2028)]),
            natural_severe_n40_mae=_mean_std([seed_results[str(s)]["natural_severe_n40_mae"] for s in (2026, 2027, 2028)]),
        ),
    )

    # =========================================================================
    # PART C: Strict Paired Comparison (Ours vs. BGR-Fixed YOLOv8n-seg)
    # =========================================================================
    print("\nPart C: Computing strict paired comparisons (Ours vs. BGR-Fixed YOLOv8n-seg)...", flush=True)
    paired_yolo = {}

    def _paired_block(label, ours_errs, yolo_errs, clusters=None):
        n_total = len(ours_errs)
        cov_ours = sum(x is not None for x in ours_errs)
        cov_yolo = sum(x is not None for x in yolo_errs)
        common_idx = [i for i in range(n_total) if ours_errs[i] is not None and yolo_errs[i] is not None]
        oa = np.asarray([ours_errs[i] for i in common_idx], dtype=np.float64)
        ya = np.asarray([yolo_errs[i] for i in common_idx], dtype=np.float64)
        cl = [clusters[i] for i in common_idx] if clusters is not None else None
        mean_diff, ci95 = paired_bootstrap_ci(oa - ya, clusters=cl)
        pval = safe_wilcoxon(oa, ya)
        return dict(
            n_total=n_total,
            coverage_ours=f"{cov_ours}/{n_total} ({100.0*cov_ours/n_total:.1f}%)",
            coverage_yolo=f"{cov_yolo}/{n_total} ({100.0*cov_yolo/n_total:.1f}%)",
            common_n=len(common_idx),
            ours_mae_px=round(float(oa.mean()), 2),
            yolo_mae_px=round(float(ya.mean()), 2),
            paired_delta_ours_minus_yolo_px=mean_diff,
            ci95_px=ci95,
            wilcoxon_p=round(pval, 4),
            clustered=clusters is not None,
        )

    for arm_name, src210, src_sev in (
        ("ours_supplied_vs_yolo_bgr", methods_210["ours_supplied"], methods_sev["ours_supplied"]),
        ("ours_autobox_vs_yolo_bgr", auto_seed2026_210, auto_seed2026_sev),
    ):
        blk = {}
        # natural_mild n=50
        c_mild = [c for c in cases_210 if c["group"] == "natural_mild"]
        blk["natural_mild_n50"] = _paired_block(
            "natural_mild",
            [src210[(c["id"], c["group"])]["err"] for c in c_mild],
            [methods_210["yolo_bgr"][(c["id"], c["group"])]["err"] for c in c_mild],
        )
        # endpoint30 n=50
        c_ep = [c for c in cases_210 if c["group"] == "endpoint30"]
        blk["endpoint30_n50"] = _paired_block(
            "endpoint30",
            [src210[(c["id"], c["group"])]["err"] for c in c_ep],
            [methods_210["yolo_bgr"][(c["id"], c["group"])]["err"] for c in c_ep],
        )
        # pooled n=199 (clustered by fruit id)
        c_p4 = [c for c in cases_210 if c["group"] in ("natural_mild", "body10", "body30", "endpoint30") and (c["id"], c["group"]) in valid_4occ]
        blk["pooled_n199_clustered"] = _paired_block(
            "pooled_n199",
            [src210[(c["id"], c["group"])]["err"] for c in c_p4],
            [methods_210["yolo_bgr"][(c["id"], c["group"])]["err"] for c in c_p4],
            clusters=[c["id"] for c in c_p4],
        )
        # natural_severe n=40
        blk["natural_severe_n40"] = _paired_block(
            "natural_severe",
            [src_sev[c["id"]]["err"] for c in cases_sev],
            [methods_sev["yolo_bgr"][c["id"]]["err"] for c in cases_sev],
        )
        paired_yolo[arm_name] = blk

    # =========================================================================
    # PART D: True Contour Quality Metrics (Mask IoU, Boundary IoU d=7px, ASSD, HD95)
    # =========================================================================
    print("\nPart D: Computing Mask IoU, Boundary IoU (d=7 px = 2% diag), ASSD, and HD95...", flush=True)
    methods_for_contour = dict(methods_210)
    methods_for_contour["ours_autobox"] = auto_seed2026_210

    contour_quality = {}
    for mname, mdict in methods_for_contour.items():
        contour_quality[mname] = {}
        for grp in ("clear_screened", "body10", "body30", "endpoint30"):
            sub = [
                c for c in cases_210
                if (c["group"] == "clear" and grp == "clear_screened" and c["clear_screened"])
                or (c["group"] == grp and (grp != "body30" or (c["id"], c["group"]) in valid_4occ))
            ]
            rows = []
            for c in sub:
                if c["gt_mask"] is None:
                    continue
                pred_m = mdict[(c["id"], c["group"])]["mask"]
                rows.append(compute_contour_metrics(pred_m, c["gt_mask"], boundary_d=7))
            contour_quality[mname][grp] = dict(
                n=len(rows),
                mask_iou=round(float(np.mean([r["mask_iou"] for r in rows])), 4),
                boundary_iou_d7=round(float(np.mean([r["boundary_iou"] for r in rows])), 4),
                assd_px=round(float(np.nanmean([r["assd_px"] for r in rows])), 2),
                hd95_px=round(float(np.nanmean([r["hd95_px"] for r in rows])), 2),
            )

    summary = dict(
        p1_1_paired_yolo_bgr=paired_yolo,
        p1_2_multiseed_e2e_autobox=multiseed_e2e_summary,
        p1_3_contour_quality_metrics=contour_quality,
    )
    out_json = OUT / "p1_rigor_closure_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved P1 rigor closure summary to {out_json}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
