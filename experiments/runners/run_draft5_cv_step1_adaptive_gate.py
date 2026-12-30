"""Step 1: Validate Endpoint-Occlusion Gate on validation split, then evaluate on frozen held-out benchmark."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stereo_goji.draft5_endpoint_occlusion_gate import detect_endpoint_occlusion

OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step1_adaptive_gate"
V8_MANIFEST = ROOT / "data/processed/draft5_field_v8/fruit_manifest.csv"
LEAF_OVERLAY_PY = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-10_run173_angled_leaf_ablation/leaf_overlay.py"
RUN208 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-11_run208_exact_visible_chord"
RUN209 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-11_run209_leaf_endpoint_cover"
RUN210 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-12_run210_ellipse_length_comparison"
REFERENCES = ROOT / "data/raw/goji_annotated_views_20261111/endpoints.json"
EXCLUDED_CLEAR = {588, 595, 620, 596, 587}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _place_leaf(mask: np.ndarray, center: np.ndarray, angle_deg: float, target_frac: float, renderer):
    y, x = np.nonzero(mask)
    length = max(150.0, 2.0 * float(np.ptp(x)) + 30.0)
    theta = math.radians(angle_deg)
    u = (x - center[0]) * math.cos(theta) + (y - center[1]) * math.sin(theta)
    v = (y - center[1]) * math.cos(theta) - (x - center[0]) * math.sin(theta)
    along = u / length + 0.5
    profile, sway = renderer._profile(along)
    lo, hi = 2.0, min(length - 1.0, 150.0)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        cut = (along >= 0) & (along <= 1) & (np.abs(v - mid * sway) <= mid * profile / 2.0)
        if cut.mean() < target_frac:
            lo = mid
        else:
            hi = mid
    return center, length, 0.5 * (lo + hi)


def validate_on_v8_validation():
    """Verify gate sensitivity & specificity strictly on draft5_field_v8 validation split."""
    renderer = load_module("leaf_overlay_val", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()

    with V8_MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        val_rows = [r for r in csv.DictReader(f) if r["split"] == "validation"]

    stats = {k: {"total": 0, "flagged": 0} for k in ("val_clear", "val_body30", "val_endpoint30")}
    for idx, row in enumerate(val_rows[:40]):
        rgb = np.asarray(Image.open(ROOT / row["left_image_path"]).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(ROOT / row["left_mask_path"]).convert("L")) > 0
        if mask.sum() < 100:
            continue
        ys, xs = np.nonzero(mask)
        pad = 24
        roi = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
               min(256, int(xs.max()) + pad), min(256, int(ys.max()) + pad))

        # 1. Clear
        flag, _ = detect_endpoint_occlusion(rgb, mask, roi)
        stats["val_clear"]["total"] += 1
        stats["val_clear"]["flagged"] += int(flag)

        # PCA poles for synthetic body vs endpoint occlusion
        xy = np.stack((xs, ys), axis=1).astype(float)
        c = xy.mean(axis=0)
        _, vecs = np.linalg.eigh((xy - c).T @ (xy - c))
        major = vecs[:, 1]
        proj = (xy - c) @ major
        p_low = xy[int(np.argmin(proj))]
        p_high = xy[int(np.argmax(proj))]
        angle = (-35.0, 0.0, 35.0)[idx % 3]

        # 2. Body 30%
        center, length, width = _place_leaf(mask, c, angle, 0.30, renderer)
        rgb_b, _, leaf_b = renderer.render_leaf(rgb, mask, center, length, width, angle, texture)
        vis_b = mask & (~leaf_b)
        flag_b, _ = detect_endpoint_occlusion(rgb_b, vis_b, roi)
        stats["val_body30"]["total"] += 1
        stats["val_body30"]["flagged"] += int(flag_b)

        # 3. Endpoint 30%
        pole_target, pole_other = (p_low, p_high) if idx % 2 == 0 else (p_high, p_low)
        ep_center = 0.92 * pole_target + 0.08 * pole_other
        center_e, length_e, width_e = _place_leaf(mask, ep_center, angle, 0.30, renderer)
        rgb_e, _, leaf_e = renderer.render_leaf(rgb, mask, center_e, length_e, width_e, angle, texture)
        vis_e = mask & (~leaf_e)
        flag_e, _ = detect_endpoint_occlusion(rgb_e, vis_e, roi)
        stats["val_endpoint30"]["total"] += 1
        stats["val_endpoint30"]["flagged"] += int(flag_e)

    for k, v in stats.items():
        v["rate_pct"] = round(100.0 * v["flagged"] / max(1, v["total"]), 2)
    return stats


def evaluate_heldout_run210():
    """Evaluate frozen adaptive gate on all 250 held-out cases in run210 (run208 + run209)."""
    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_endpoints = json.loads(REFERENCES.read_text())["images"]

    # Map (id, group) -> ready npz path and rgb key from run208 & run209 frozen_inputs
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

    per_case = []
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id = rec["id"]
        group = rec["group"]
        ready_path, rgb_key = source_lookup[(img_id, group)]

        with np.load(ready_path, allow_pickle=False) as ready_data:
            rgb = ready_data[rgb_key]
            roi = ready_data["roi"]
        with np.load(ROOT / rec["compared_masks"]["path"], allow_pickle=False) as mask_data:
            observed = mask_data["observed"]

        triggered, gate_info = detect_endpoint_occlusion(rgb, observed, roi)

        ann = ref_endpoints[str(img_id)]
        ref_len = math.dist(ann["top"], ann["tail"])

        full_line = rec["full"]
        ell_line = rec["ellipse"]
        full_len = full_line["length_px"] if full_line else None
        ell_len = ell_line["length_px"] if ell_line else None
        full_iou = full_line["iou"] if full_line else None
        ell_iou = rec["ellipse_iou"]

        # Adaptive selection: ellipse if endpoint-occluded (and ellipse solved), else full B-spline
        if triggered and ell_len is not None:
            chosen = "ellipse"
            adapt_len = ell_len
            adapt_iou = ell_iou
        else:
            chosen = "full"
            adapt_len = full_len
            adapt_iou = full_iou

        per_case.append({
            "id": img_id,
            "group": group,
            "reference_px": ref_len,
            "gate_triggered": triggered,
            "chosen_arm": chosen,
            "triggered_poles": ",".join(gate_info.get("triggered_poles", [])),
            "full_abs_err_px": abs(full_len - ref_len) if full_len is not None else None,
            "ellipse_abs_err_px": abs(ell_len - ref_len) if ell_len is not None else None,
            "adaptive_abs_err_px": abs(adapt_len - ref_len) if adapt_len is not None else None,
            "full_mape_pct": 100.0 * abs(full_len - ref_len) / ref_len if full_len is not None else None,
            "ellipse_mape_pct": 100.0 * abs(ell_len - ref_len) / ref_len if ell_len is not None else None,
            "adaptive_mape_pct": 100.0 * abs(adapt_len - ref_len) / ref_len if adapt_len is not None else None,
            "full_iou": full_iou,
            "ellipse_iou": ell_iou,
            "adaptive_iou": adapt_iou,
        })

    # Aggregate by group
    group_defs = {
        "clear_screened": [r for r in per_case if r["group"] == "clear" and r["id"] not in EXCLUDED_CLEAR],
        "clear_full": [r for r in per_case if r["group"] == "clear"],
        "natural_mild": [r for r in per_case if r["group"] == "natural_mild"],
        "body10": [r for r in per_case if r["group"] == "body10"],
        "body30": [r for r in per_case if r["group"] == "body30"],
        "endpoint30": [r for r in per_case if r["group"] == "endpoint30"],
    }
    rng = np.random.default_rng(2026)
    summary = {}
    for gname, rows in group_defs.items():
        paired = [r for r in rows if r["full_abs_err_px"] is not None and r["adaptive_abs_err_px"] is not None]
        diffs = np.array([r["adaptive_abs_err_px"] - r["full_abs_err_px"] for r in paired], dtype=float)
        boot = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1) if len(diffs) else np.zeros(1)
        ious_f = [r["full_iou"] for r in paired if r["full_iou"] is not None]
        ious_e = [r["ellipse_iou"] for r in paired if r["ellipse_iou"] is not None]
        ious_a = [r["adaptive_iou"] for r in paired if r["adaptive_iou"] is not None]
        summary[gname] = {
            "total": len(rows),
            "paired": len(paired),
            "gate_triggered_count": sum(r["gate_triggered"] for r in rows),
            "gate_triggered_pct": round(100.0 * sum(r["gate_triggered"] for r in rows) / max(1, len(rows)), 1),
            "full_mae_px": round(float(np.mean([r["full_abs_err_px"] for r in paired])), 2),
            "ellipse_mae_px": round(float(np.mean([r["ellipse_abs_err_px"] for r in paired])), 2),
            "adaptive_mae_px": round(float(np.mean([r["adaptive_abs_err_px"] for r in paired])), 2),
            "full_mape_pct": round(float(np.mean([r["full_mape_pct"] for r in paired])), 2),
            "ellipse_mape_pct": round(float(np.mean([r["ellipse_mape_pct"] for r in paired])), 2),
            "adaptive_mape_pct": round(float(np.mean([r["adaptive_mape_pct"] for r in paired])), 2),
            "delta_adaptive_minus_full_px": round(float(diffs.mean()), 2),
            "delta_ci95_px": [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)],
            "full_iou": round(float(np.mean(ious_f)), 4) if ious_f else None,
            "ellipse_iou": round(float(np.mean(ious_e)), 4) if ious_e else None,
            "adaptive_iou": round(float(np.mean(ious_a)), 4) if ious_a else None,
        }

    # Overall pooled across the 4 occluded/benchmark sets (natural_mild + body10 + body30 + endpoint30)
    pooled = [r for r in per_case if r["group"] in ("natural_mild", "body10", "body30", "endpoint30")
              and r["full_abs_err_px"] is not None and r["adaptive_abs_err_px"] is not None]
    p_diffs = np.array([r["adaptive_abs_err_px"] - r["full_abs_err_px"] for r in pooled], dtype=float)
    p_boot = rng.choice(p_diffs, size=(10000, len(p_diffs)), replace=True).mean(axis=1)
    summary["pooled_occluded_all4"] = {
        "paired": len(pooled),
        "full_mae_px": round(float(np.mean([r["full_abs_err_px"] for r in pooled])), 2),
        "ellipse_mae_px": round(float(np.mean([r["ellipse_abs_err_px"] for r in pooled])), 2),
        "adaptive_mae_px": round(float(np.mean([r["adaptive_abs_err_px"] for r in pooled])), 2),
        "full_mape_pct": round(float(np.mean([r["full_mape_pct"] for r in pooled])), 2),
        "ellipse_mape_pct": round(float(np.mean([r["ellipse_mape_pct"] for r in pooled])), 2),
        "adaptive_mape_pct": round(float(np.mean([r["adaptive_mape_pct"] for r in pooled])), 2),
        "delta_adaptive_minus_full_px": round(float(p_diffs.mean()), 2),
        "delta_ci95_px": [round(float(np.percentile(p_boot, 2.5)), 2), round(float(np.percentile(p_boot, 97.5)), 2)],
    }
    return summary, per_case


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== 1. Validation-split gate verification (draft5_field_v8 validation) ===", flush=True)
    val_stats = validate_on_v8_validation()
    print(json.dumps(val_stats, indent=2), flush=True)

    print("\n=== 2. Frozen held-out benchmark evaluation (run210: 250 cases) ===", flush=True)
    summary, per_case = evaluate_heldout_run210()
    print(json.dumps(summary, indent=2), flush=True)

    (OUT / "validation_gate_stats.json").write_text(json.dumps(val_stats, indent=2))
    (OUT / "heldout_summary.json").write_text(json.dumps(summary, indent=2))
    with (OUT / "per_case.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
        writer.writeheader()
        writer.writerows(per_case)
    print(f"\nSaved Step 1 outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
