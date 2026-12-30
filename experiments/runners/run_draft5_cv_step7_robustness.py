"""Step 7: Stability and Robustness Experiments (Item 4):
  4a. Gate threshold sensitivity grid (tau_boundary x tau_aspect, 5x5) on held-out test
  4b. Stratified robustness by leaf angle (-35, 0, +35 deg), coverage (10%, 30%), and endpoint side (calyx vs tip)
  4c. Target ROI bounding-box perturbation robustness (+/-5%, +/-10%, +/-15% shift/scale jitter)
  4d. Multi-seed training stability (seeds 2026, 2027, 2028) for AutoBoxDetector and UNet_4ch_O1_Clean

Outputs saved to experiments/results/draft5_cv_upgrade_v1/step7_robustness_stability/
(Does NOT modify any manuscript files.)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step1_adaptive_gate import LEAF_OVERLAY_PY, load_module
from experiments.runners.run_draft5_cv_step2_baselines import (
    EXCLUDED_CLEAR,
    REFERENCES,
    RUN208,
    RUN209,
    RUN210,
    RUN225,
    RUN228,
    StandardUNet,
    chord,
    clean_mask,
    set_seed,
    train_model,
)
from experiments.runners.run_draft5_cv_step3b_auto_detector import (
    GojiBoxDataset,
    LightweightBoxDetector,
    box_iou_batch,
)
from experiments.runners.run_draft5_cv_step5_o1_consistent_control import (
    O1ConsistentMaskDataset,
    evaluate_all_heldout,
    load_o1_fruit_ids,
)
from stereo_goji.draft5_endpoint_occlusion_gate import detect_endpoint_occlusion
from stereo_goji.goji_visible_enclosing_ellipse import enclosing_ellipse
from experiments.runners import run_goji_annotated_endpoint_accuracy_final as eval_mod

STEP1_OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step1_adaptive_gate"
STEP5_OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step5_o1_consistent_control"
OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step7_robustness_stability"
OUT.mkdir(parents=True, exist_ok=True)


def _load_source_lookup():
    source_lookup = {}
    leaf_meta = {}
    for idx, folder in enumerate((RUN208, RUN209)):
        rec = json.loads((folder / "prediction_receipt.json").read_text())
        frozen = json.loads((ROOT / rec["input_binding"]["path"]).read_text())
        for row, pred_ref in zip(frozen["rows"], rec["outputs"]):
            pred = json.loads((ROOT / pred_ref["path"]).read_text())
            specs = {item["level"]: item for item in row.get("leaf_cases", [])}
            for out_row in pred["rows"]:
                if out_row["arm"] != "completed":
                    continue
                cond = out_row["condition"]
                if idx == 1:
                    group, rgb_key, raw_key = "endpoint30", "rgb", "raw"
                    leaf_meta[(row["id"], group)] = specs.get("heavy", {})
                elif cond == "natural":
                    group = "clear" if row["grade"] == "o1" else "natural_mild"
                    rgb_key, raw_key = "rgb", "raw"
                else:
                    group = "body10" if cond == "light" else "body30"
                    rgb_key, raw_key = f"{cond}_rgb", f"{cond}_raw"
                    leaf_meta[(row["id"], group)] = specs.get(cond, {})
                source_lookup[(row["id"], group)] = (ROOT / row["ready"]["path"], rgb_key, raw_key)
    return source_lookup, leaf_meta


# ---------------------------------------------------------------------------
# 4a. Gate threshold sensitivity (5x5 grid of tau_boundary x tau_aspect)
# ---------------------------------------------------------------------------
def run_4a_gate_sensitivity(source_lookup):
    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_ep = json.loads(REFERENCES.read_text())["images"]

    cases = []
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id, group = rec["id"], rec["group"]
        ready_p, rgb_k, _ = source_lookup[(img_id, group)]
        with np.load(ready_p, allow_pickle=False) as d:
            rgb, roi = d[rgb_k], d["roi"]
        with np.load(ROOT / rec["compared_masks"]["path"], allow_pickle=False) as dc:
            observed = dc["observed"]
        _, info = detect_endpoint_occlusion(rgb, observed, roi)
        asp = info["span_px"] / max(1.0, info["body_width_px"]) if "span_px" in info else 99.0
        poles = [p for p in info.get("poles", {}).values() if "axial_leaf_frac" in p]
        ann = ref_ep[str(img_id)]
        ref_len = math.dist(ann["top"], ann["tail"])
        f_len = rec["full"]["length_px"] if rec["full"] else None
        e_len = rec["ellipse"]["length_px"] if rec["ellipse"] else None
        cases.append(dict(id=img_id, group=group, asp=asp, poles=poles,
                          f_err=abs(f_len - ref_len) if f_len is not None else None,
                          e_err=abs(e_len - ref_len) if e_len is not None else None))

    grid = {}
    for tb in (0.35, 0.40, 0.45, 0.50, 0.55):
        for ta in (2.15, 2.25, 2.35, 2.45, 2.55):
            ep_errs, p4_errs, clr_trig = [], [], 0
            for c in cases:
                trig = (c["asp"] <= ta) and any(
                    p["axial_leaf_frac"] >= 0.70 and p["boundary_leaf_frac"] >= tb for p in c["poles"]
                )
                err = c["e_err"] if (trig and c["e_err"] is not None) else c["f_err"]
                if c["group"] == "clear" and c["id"] not in EXCLUDED_CLEAR:
                    clr_trig += int(trig)
                elif c["group"] in ("natural_mild", "body10", "body30", "endpoint30") and err is not None:
                    p4_errs.append(err)
                    if c["group"] == "endpoint30":
                        ep_errs.append(err)
            grid[f"bd={tb:.2f}_asp={ta:.2f}"] = dict(
                pooled4_mae=round(float(np.mean(p4_errs)), 2),
                endpoint30_mae=round(float(np.mean(ep_errs)), 2),
                clear_fp=clr_trig,
            )
    maes = [v["pooled4_mae"] for v in grid.values()]
    return dict(
        pooled4_mae_min=min(maes), pooled4_mae_max=max(maes),
        pooled4_mae_std=round(float(np.std(maes)), 2),
        default_bd045_asp235=grid["bd=0.45_asp=2.35"],
        grid=grid,
    )


# ---------------------------------------------------------------------------
# 4b. Stratified robustness by leaf angle (-35, 0, +35), coverage & endpoint side
# ---------------------------------------------------------------------------
def run_4b_stratified_angle_location(leaf_meta):
    rows = list(csv.DictReader((STEP1_OUT / "per_case.csv").open()))
    out = {}
    for group in ("body10", "body30", "endpoint30"):
        by_angle = {}
        by_loc = {}
        for r in rows:
            if r["group"] != group or not r["full_abs_err_px"] or not r["adaptive_abs_err_px"]:
                continue
            meta = leaf_meta.get((int(r["id"]), group), {})
            ang = str(meta.get("angle", "unknown"))
            loc = str(meta.get("location", "unknown"))
            fe, ae = float(r["full_abs_err_px"]), float(r["adaptive_abs_err_px"])
            by_angle.setdefault(ang, []).append((fe, ae))
            by_loc.setdefault(loc, []).append((fe, ae))
        out[group] = dict(
            by_angle={
                k: dict(n=len(v), fixed_mae=round(float(np.mean([x[0] for x in v])), 2),
                        adaptive_mae=round(float(np.mean([x[1] for x in v])), 2))
                for k, v in sorted(by_angle.items())
            },
            by_location={
                k: dict(n=len(v), fixed_mae=round(float(np.mean([x[0] for x in v])), 2),
                        adaptive_mae=round(float(np.mean([x[1] for x in v])), 2))
                for k, v in sorted(by_loc.items())
            } if group == "endpoint30" else None,
        )
    return out


# ---------------------------------------------------------------------------
# 4c. ROI Bounding-Box Perturbation Robustness (+/-5%, +/-10%, +/-15% jitter)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_4c_box_perturbation(source_lookup, device):
    unet4 = StandardUNet(in_ch=4, base=24).to(device).eval()
    unet4.load_state_dict(torch.load(STEP5_OUT / "UNet_4ch_O1_Clean.pt", map_location="cpu", weights_only=True))
    mild_pred = eval_mod.runtime.mild.clear.inference.Predictor()

    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_ep = json.loads(REFERENCES.read_text())["images"]

    # Evaluate on natural_mild (50) + endpoint30 (50) = 100 occluded views across 4 jitter levels (0%, 5%, 10%, 15%)
    subset = []
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id, group = rec["id"], rec["group"]
        if group not in ("natural_mild", "endpoint30"):
            continue
        ready_p, rgb_k, raw_k = source_lookup[(img_id, group)]
        with np.load(ready_p, allow_pickle=False) as d:
            rgb, raw, roi, tr = d[rgb_k], d[raw_k], d["roi"], d["input_to_source"]
        ann = ref_ep[str(img_id)]
        subset.append(dict(id=img_id, group=group, rgb=rgb, raw=raw, roi=roi, tr=tr,
                           ref_len=math.dist(ann["top"], ann["tail"])))

    rng = np.random.default_rng(2026)
    out = {}
    for pct in (0.0, 0.05, 0.10, 0.15):
        u_errs, o_errs = [], []
        for c in subset:
            l, t, r, b = map(float, c["roi"])
            bw, bh = r - l, b - t
            if pct > 0:
                dl = rng.uniform(-pct, pct) * bw
                dt = rng.uniform(-pct, pct) * bh
                dr = rng.uniform(-pct, pct) * bw
                db = rng.uniform(-pct, pct) * bh
                jroi = np.array([
                    max(0, int(round(l + dl))), max(0, int(round(t + dt))),
                    min(256, int(round(r + dr))), min(256, int(round(b + db))),
                ], dtype=int)
                if jroi[2] - jroi[0] < 20 or jroi[3] - jroi[1] < 20:
                    jroi = c["roi"]
            else:
                jroi = c["roi"]

            # U-Net (4-ch Clean)
            roi_m = np.zeros((256, 256), dtype=np.float32)
            roi_m[jroi[1]:jroi[3], jroi[0]:jroi[2]] = 1.0
            x4 = np.concatenate([c["rgb"].astype(np.float32).transpose(2, 0, 1) / 255.0, roi_m[None]], axis=0)
            prob = torch.sigmoid(unet4(torch.from_numpy(x4[None]).to(device))[0])[0, 0].cpu().numpy()
            um = clean_mask(prob, 0.5)
            uln = chord(um, c["tr"]) if um.sum() >= 10 else None
            if uln is not None:
                u_errs.append(abs(uln["length_px"] - c["ref_len"]))

            # Ours (Adaptive Gate + Mild B-Spline / Ellipse)
            raw_in = c["raw"] & (roi_m > 0.5)
            trig, _ = detect_endpoint_occlusion(c["rgb"], raw_in, jroi)
            if trig:
                om, _ = enclosing_ellipse(raw_in)
                if om is None:
                    om = mild_pred.predict(c["rgb"], raw_in, jroi)[1]
            else:
                om = mild_pred.predict(c["rgb"], raw_in, jroi)[1]
            oln = chord(om, c["tr"]) if (om is not None and om.sum() >= 10) else None
            if oln is not None:
                o_errs.append(abs(oln["length_px"] - c["ref_len"]))

        out[f"jitter_{int(pct*100)}pct"] = dict(
            n_eval=len(subset),
            unet4_clean_mae=round(float(np.mean(u_errs)), 2),
            ours_adaptive_mae=round(float(np.mean(o_errs)), 2),
        )
    return out


# ---------------------------------------------------------------------------
# 4d. Multi-seed stability (3 seeds: 2026, 2027, 2028) for AutoBoxDetector & UNet_4ch_O1_Clean
# ---------------------------------------------------------------------------
def run_4d_multiseed(device):
    renderer = load_module("leaf_overlay_s7", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()
    o1_ids = load_o1_fruit_ids()

    det_val_ious = []
    unet_p4_maes, unet_sev_maes = [], []

    for seed in (2026, 2027, 2028):
        set_seed(seed)
        # 1. AutoBoxDetector 15 epochs per seed (fast, ~55s/seed)
        tr_b = DataLoader(GojiBoxDataset("train", texture, seed=seed), batch_size=16, shuffle=True, num_workers=0)
        va_b = DataLoader(GojiBoxDataset("validation", texture, seed=seed + 100), batch_size=16, shuffle=False, num_workers=0)
        det = LightweightBoxDetector().to(device)
        opt = torch.optim.AdamW(det.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
        best_biou = -1.0
        for _ in range(15):
            det.train()
            for rgb, box in tr_b:
                rgb, box = rgb.to(device), box.to(device)
                opt.zero_grad()
                pred = det(rgb)
                loss = torch.nn.functional.smooth_l1_loss(pred, box) + (1.0 - box_iou_batch(pred, box)).mean()
                loss.backward(); opt.step()
            sched.step()
            det.eval()
            ious = []
            with torch.no_grad():
                for rgb, box in va_b:
                    ious.extend(box_iou_batch(det(rgb.to(device)), box.to(device)).cpu().tolist())
            best_biou = max(best_biou, float(np.mean(ious)))
        det_val_ious.append(round(best_biou, 4))

        # 2. UNet_4ch_O1_Clean (15 epochs per seed, ~65s/seed)
        tr_u = DataLoader(O1ConsistentMaskDataset("train", o1_ids, texture, None, use_vis_ch=False, seed=seed), batch_size=16, shuffle=True, num_workers=0)
        va_u = DataLoader(O1ConsistentMaskDataset("validation", o1_ids, texture, None, use_vis_ch=False, seed=seed + 100), batch_size=16, shuffle=False, num_workers=0)
        net, _ = train_model(f"UNet4_seed{seed}", StandardUNet(in_ch=4, base=24), tr_u, va_u, device, epochs=15, use_area_loss=False)
        ev = evaluate_all_heldout({f"s{seed}": (net, 4)}, device)[f"s{seed}"]
        unet_p4_maes.append(ev["pooled_n199"]["mae_px"])
        unet_sev_maes.append(ev["natural_severe_n40"]["mae_px"])

    return dict(
        seeds=[2026, 2027, 2028],
        auto_box_val_iou=dict(values=det_val_ious, mean=round(float(np.mean(det_val_ious)), 4), std=round(float(np.std(det_val_ious)), 4)),
        unet4_clean_pooled4_mae=dict(values=unet_p4_maes, mean=round(float(np.mean(unet_p4_maes)), 2), std=round(float(np.std(unet_p4_maes)), 2)),
        unet4_clean_severe40_mae=dict(values=unet_sev_maes, mean=round(float(np.mean(unet_sev_maes)), 2), std=round(float(np.std(unet_sev_maes)), 2)),
        ours_geometric_completion_std=0.0,
    )


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    source_lookup, leaf_meta = _load_source_lookup()

    print("=== 4a. Gate threshold sensitivity (5x5 grid) ===", flush=True)
    res_4a = run_4a_gate_sensitivity(source_lookup)
    print(json.dumps({k: v for k, v in res_4a.items() if k != "grid"}, indent=2), flush=True)

    print("\n=== 4b. Stratified robustness by leaf angle & endpoint location ===", flush=True)
    res_4b = run_4b_stratified_angle_location(leaf_meta)
    print(json.dumps(res_4b, indent=2), flush=True)

    print("\n=== 4c. ROI bounding-box perturbation robustness (+/-5%, 10%, 15%) ===", flush=True)
    res_4c = run_4c_box_perturbation(source_lookup, device)
    print(json.dumps(res_4c, indent=2), flush=True)

    print("\n=== 4d. Multi-seed stability (3 seeds) ===", flush=True)
    res_4d = run_4d_multiseed(device)
    print(json.dumps(res_4d, indent=2), flush=True)

    report = dict(
        gate_threshold_sensitivity=res_4a,
        stratified_angle_and_location=res_4b,
        roi_box_perturbation=res_4c,
        multiseed_stability=res_4d,
    )
    (OUT / "robustness_stability_summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved Step 7 robustness & stability summary to {OUT / 'robustness_stability_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
