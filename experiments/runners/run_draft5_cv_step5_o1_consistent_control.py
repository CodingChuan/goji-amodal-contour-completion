"""Step 5: Strict O1-only unoccluded development split + train/test consistent color-mask CNN control.

Fixes two P0 scientific issues simultaneously:
  1. Filters draft5_field_v8 strictly to verified O1 (unoccluded) fruits:
     - train: 241 O1 fruits (482 views)
     - validation: 39 O1 fruits (78 views)
     Re-runs the 7-combination endpoint-occlusion gate ablation on the 78 clean O1 validation views.
  2. Generates the 5th input channel (visible candidate mask) during BOTH training and validation
     using the EXACT same frozen_generator (RGB/HSV/Lab color-thresholding) used at test time,
     eliminating train-vs-test input mask mismatch for 5-channel CNNs.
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
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step1_adaptive_gate import (
    LEAF_OVERLAY_PY,
    V8_MANIFEST,
    _place_leaf,
    load_module,
)
from experiments.runners.run_draft5_cv_step2_baselines import (
    ASPPResUNet,
    EXCLUDED_CLEAR,
    REFERENCES,
    RUN208,
    RUN209,
    RUN210,
    RUN225,
    RUN228,
    StandardUNet,
    _fast_leaf_mask,
    chord,
    clean_mask,
    set_seed,
    train_model,
)
from experiments.runners.run_goji_new_severe_holdout import frozen_generator
from stereo_goji.draft5_endpoint_occlusion_gate import detect_endpoint_occlusion

SPLITS_CSV = ROOT / "data/splits/draft5_contour_endpoint_v1/split_assignments.csv"
STEP1_OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step1_adaptive_gate"
OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step5_o1_consistent_control"
OUT.mkdir(parents=True, exist_ok=True)


def load_o1_fruit_ids() -> set[int]:
    o1 = set()
    with SPLITS_CSV.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["workbook_occlusion_grade"] == "O1":
                o1.add(int(r["fruit_id"]))
    return o1


def run_o1_val78_gate_check(o1_ids: set[int]):
    """Re-verify endpoint-occlusion gate (all 7 combinations) on ALL 78 verified O1 validation views."""
    renderer = load_module("leaf_overlay_s5", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()

    val_views = []
    with V8_MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] != "validation" or int(row["fruit_id"]) not in o1_ids:
                continue
            for side in ("left", "right"):
                rgb = np.asarray(Image.open(ROOT / row[f"{side}_image_path"]).convert("RGB"), dtype=np.uint8)
                mask = np.asarray(Image.open(ROOT / row[f"{side}_mask_path"]).convert("L")) > 0
                if mask.sum() >= 100:
                    val_views.append((f"{row['fruit_id']}_{side}", rgb, mask))
    assert len(val_views) == 78, f"Expected 78 O1 validation views, got {len(val_views)}"

    val_feats = {"val_clear": [], "val_body30": [], "val_endpoint30": []}
    for idx, (_, rgb, mask) in enumerate(val_views):
        ys, xs = np.nonzero(mask)
        pad = 24
        roi = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
               min(256, int(xs.max()) + pad), min(256, int(ys.max()) + pad))
        xy = np.stack((xs, ys), axis=1).astype(float)
        c = xy.mean(axis=0)
        _, vecs = np.linalg.eigh((xy - c).T @ (xy - c))
        proj = (xy - c) @ vecs[:, 1]
        p_lo, p_hi = xy[int(np.argmin(proj))], xy[int(np.argmax(proj))]
        ang = (-35.0, 0.0, 35.0)[idx % 3]

        for mode in ("val_clear", "val_body30", "val_endpoint30"):
            if mode == "val_clear":
                r_in, m_in = rgb, mask
            elif mode == "val_body30":
                ctr, ln, wd = _place_leaf(mask, c, ang, 0.30, renderer)
                r_in, _, lf = renderer.render_leaf(rgb, mask, ctr, ln, wd, ang, texture)
                m_in = mask & (~lf)
            else:
                pt, po = (p_lo, p_hi) if idx % 2 == 0 else (p_hi, p_lo)
                ctr, ln, wd = _place_leaf(mask, 0.92 * pt + 0.08 * po, ang, 0.30, renderer)
                r_in, _, lf = renderer.render_leaf(rgb, mask, ctr, ln, wd, ang, texture)
                m_in = mask & (~lf)
            _, info = detect_endpoint_occlusion(r_in, m_in, roi)
            asp = info["span_px"] / max(1.0, info["body_width_px"])
            poles = [p for p in info["poles"].values() if "axial_leaf_frac" in p]
            val_feats[mode].append((asp, poles))

    configs = [
        ("Axial only (f_axial>=0.70)", True, False, False),
        ("Aspect only (L/W<=2.35)", False, False, True),
        ("Boundary only (f_boundary>=0.45)", False, True, False),
        ("Axial + Aspect", True, False, True),
        ("Axial + Boundary", True, True, False),
        ("Boundary + Aspect", False, True, True),
        ("All three (Proposed Gate)", True, True, True),
    ]
    out = {}
    for label, ua, ub, us in configs:
        rates = {}
        for k, items in val_feats.items():
            cnt = 0
            for asp, poles in items:
                if us and not (asp <= 2.35):
                    continue
                if not ua and not ub:
                    cnt += 1
                    continue
                if any(((not ua) or p["axial_leaf_frac"] >= 0.70) and ((not ub) or p["boundary_leaf_frac"] >= 0.45) for p in poles):
                    cnt += 1
            rates[k] = round(100.0 * cnt / len(items), 1)
        out[label] = rates
    return out


class O1ConsistentMaskDataset(Dataset):
    """Strict O1-only unoccluded dataset where the 5th channel (visible mask) is generated
    using the EXACT test-time color-thresholding frozen_generator on the occluded RGB crop.
    """
    def __init__(self, split: str, o1_ids: set[int], texture: np.ndarray, generator, use_vis_ch: bool = True, seed: int = 2026):
        self.split = split
        self.use_vis_ch = use_vis_ch
        self.generator = generator
        self.rng = np.random.default_rng(seed)
        self.items = []
        with V8_MANIFEST.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["split"] != split or int(row["fruit_id"]) not in o1_ids:
                    continue
                for side in ("left", "right"):
                    img_p = ROOT / row[f"{side}_image_path"]
                    msk_p = ROOT / row[f"{side}_mask_path"]
                    if img_p.is_file() and msk_p.is_file():
                        rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
                        mask = np.asarray(Image.open(msk_p).convert("L")) > 0
                        if mask.sum() >= 120:
                            ys, xs = np.nonzero(mask)
                            pad = 16
                            roi = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                                   min(256, int(xs.max()) + pad), min(256, int(ys.max()) + pad))
                            xy = np.stack((xs, ys), axis=1).astype(np.float32)
                            c = xy.mean(axis=0)
                            _, vecs = np.linalg.eigh((xy - c).T @ (xy - c))
                            proj = (xy - c) @ vecs[:, 1]
                            p_lo = xy[int(np.argmin(proj))]
                            p_hi = xy[int(np.argmax(proj))]
                            self.items.append((rgb, mask, roi, c, p_lo, p_hi))
        th, tw, _ = texture.shape
        self.tex_tile = np.tile(texture, ((256 // th) + 2, (256 // tw) + 2, 1))[:256, :256]
        self.texture = texture

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        rgb, full_mask, roi, center_xy, p_lo, p_hi = self.items[idx]
        rgb = rgb.copy()
        rng = np.random.default_rng(20000 + idx) if self.split == "validation" else self.rng

        mode_p = float(rng.random())
        if mode_p >= 0.20:
            angle = float(rng.uniform(-45.0, 45.0))
            length = float(rng.uniform(110.0, 180.0))
            width = float(rng.uniform(18.0, 48.0))
            if mode_p < 0.60:
                occ_center = center_xy + rng.uniform(-10.0, 10.0, size=2)
            else:
                pole, other = (p_lo, p_hi) if rng.random() < 0.5 else (p_hi, p_lo)
                alpha = float(rng.uniform(0.82, 0.96))
                occ_center = alpha * pole + (1.0 - alpha) * other
            leaf = _fast_leaf_mask(256, 256, occ_center, length, width, angle)
            if (full_mask & (~leaf)).sum() >= 60:
                sy = int(rng.integers(0, self.texture.shape[0]))
                sx = int(rng.integers(0, self.texture.shape[1]))
                shifted = np.roll(np.roll(self.tex_tile, sy, axis=0), sx, axis=1)
                shade = float(rng.uniform(0.82, 1.15))
                rgb[leaf] = np.clip(shifted.astype(np.float32) * shade, 0, 255).astype(np.uint8)[leaf]

        l, t, r, b = roi
        roi_mask = np.zeros((256, 256), dtype=np.float32)
        roi_mask[t:b, l:r] = 1.0

        # Generate visible mask using the EXACT test-time color-thresholding generator!
        if self.use_vis_ch:
            vis_raw = (self.generator(Image.fromarray(rgb), box=roi) > 0)
        else:
            vis_raw = full_mask.copy()

        if self.split == "train" and rng.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            vis_raw = vis_raw[:, ::-1].copy()
            full_mask = full_mask[:, ::-1].copy()
            roi_mask = roi_mask[:, ::-1].copy()

        chans = [
            rgb.astype(np.float32).transpose(2, 0, 1) / 255.0,
            roi_mask[None, :, :],
        ]
        if self.use_vis_ch:
            chans.append(vis_raw.astype(np.float32)[None, :, :])
        x = np.concatenate(chans, axis=0)
        return (
            torch.from_numpy(x),
            torch.from_numpy(full_mask.astype(np.float32)[None, :, :]),
            torch.from_numpy(vis_raw.astype(np.float32)[None, :, :]),
        )


@torch.no_grad()
def evaluate_all_heldout(models: dict[str, tuple[torch.nn.Module, int]], device):
    """Evaluate on exact common-sample run210 (n=199 / body30 n=49) + run228 (n=40 natural severe)."""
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
            rgb, raw, roi, tr = d[rgb_k], d[raw_k], d["roi"], d["input_to_source"]
            reference = d["reference"] if "reference" in d else None
        ann = ref_ep[str(img_id)]
        cases_210.append(dict(id=img_id, group=group, rgb=rgb, raw=raw, roi=roi, tr=tr,
                              reference=reference, ref_len=math.dist(ann["top"], ann["tail"])))

    sev_refs = {int(r["id"]): float(r["reference_length_px"]) for r in csv.DictReader((RUN228 / "retest/per_image.csv").open())}
    sev_in = {r["id"]: r for r in json.loads((RUN225 / "inputs.json").read_text())}
    cases_sev = []
    for k, ref_len in sorted(sev_refs.items()):
        with np.load(ROOT / sev_in[k]["arms"]["removed"]["path"], allow_pickle=False) as d:
            cases_sev.append(dict(id=k, rgb=d["rgb"], raw=d["weak"], roi=d["roi"], tr=d["transform"], ref_len=ref_len))

    results = {}
    for name, (net, ch) in models.items():
        net.eval()
        g_errs = {g: [] for g in ("clear_screened", "natural_mild", "body10", "body30_n49", "endpoint30", "pooled_n199", "natural_severe_n40")}
        g_mapes = {g: [] for g in g_errs}
        g_ious = {g: [] for g in ("clear_screened", "body10", "body30_n49", "endpoint30")}

        for c in cases_210:
            l, t, r, b = map(int, c["roi"])
            roi_m = np.zeros((256, 256), dtype=np.float32); roi_m[t:b, l:r] = 1.0
            chans = [c["rgb"].astype(np.float32).transpose(2, 0, 1) / 255.0, roi_m[None]]
            if ch == 5:
                chans.append(c["raw"].astype(np.float32)[None])
            x = torch.from_numpy(np.concatenate(chans, axis=0)[None]).to(device)
            prob = torch.sigmoid(net(x)[0])[0, 0].cpu().numpy()
            mask = clean_mask(prob, 0.5)
            ln = chord(mask, c["tr"]) if mask.sum() >= 10 else None
            if ln is None:
                continue
            err = abs(ln["length_px"] - c["ref_len"])
            mape = 100.0 * err / c["ref_len"]
            iou = float((mask & c["reference"]).sum() / max(1, (mask | c["reference"]).sum())) if c["reference"] is not None else None

            if c["group"] == "clear":
                if c["id"] not in EXCLUDED_CLEAR:
                    g_errs["clear_screened"].append(err); g_mapes["clear_screened"].append(mape); g_ious["clear_screened"].append(iou)
            elif (c["id"], c["group"]) in valid_4occ:
                gkey = "body30_n49" if c["group"] == "body30" else c["group"]
                g_errs[gkey].append(err); g_mapes[gkey].append(mape)
                if gkey in g_ious and iou is not None:
                    g_ious[gkey].append(iou)
                g_errs["pooled_n199"].append(err); g_mapes["pooled_n199"].append(mape)

        for c in cases_sev:
            l, t, r, b = map(int, c["roi"])
            roi_m = np.zeros((256, 256), dtype=np.float32); roi_m[t:b, l:r] = 1.0
            chans = [c["rgb"].astype(np.float32).transpose(2, 0, 1) / 255.0, roi_m[None]]
            if ch == 5:
                chans.append(c["raw"].astype(np.float32)[None])
            x = torch.from_numpy(np.concatenate(chans, axis=0)[None]).to(device)
            prob = torch.sigmoid(net(x)[0])[0, 0].cpu().numpy()
            mask = clean_mask(prob, 0.5)
            ln = chord(mask, c["tr"]) if mask.sum() >= 10 else None
            if ln is not None:
                err = abs(ln["length_px"] - c["ref_len"])
                g_errs["natural_severe_n40"].append(err)
                g_mapes["natural_severe_n40"].append(100.0 * err / c["ref_len"])

        results[name] = {
            g: dict(
                n=len(g_errs[g]),
                mae_px=round(float(np.mean(g_errs[g])), 2) if g_errs[g] else None,
                mape_pct=round(float(np.mean(g_mapes[g])), 2) if g_mapes[g] else None,
                iou=round(float(np.mean(g_ious[g])), 4) if g in g_ious and g_ious[g] else None,
            )
            for g in g_errs
        }
        print(f"\n=== {name} ===", flush=True)
        print(json.dumps(results[name], indent=2), flush=True)
    return results


def main():
    set_seed(2026)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    o1_ids = load_o1_fruit_ids()

    print("=== 1. Clean O1-only validation (n=78 views, 39 fruits) gate check ===", flush=True)
    val78 = run_o1_val78_gate_check(o1_ids)
    print(json.dumps(val78, indent=2), flush=True)

    print("\n=== 2. Training O1-clean + Test-Consistent Color-Mask CNN Controls ===", flush=True)
    renderer = load_module("leaf_overlay_s5_tr", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()
    gen = frozen_generator()

    train_5ch = O1ConsistentMaskDataset("train", o1_ids, texture, gen, use_vis_ch=True, seed=2026)
    val_5ch = O1ConsistentMaskDataset("validation", o1_ids, texture, gen, use_vis_ch=True, seed=2027)
    train_4ch = O1ConsistentMaskDataset("train", o1_ids, texture, gen, use_vis_ch=False, seed=2026)
    val_4ch = O1ConsistentMaskDataset("validation", o1_ids, texture, gen, use_vis_ch=False, seed=2027)
    print(f"O1-only clean splits: train={len(train_5ch)} views (241 fruits), val={len(val_5ch)} views (39 fruits)", flush=True)

    tr5 = DataLoader(train_5ch, batch_size=16, shuffle=True, num_workers=0)
    va5 = DataLoader(val_5ch, batch_size=16, shuffle=False, num_workers=0)
    tr4 = DataLoader(train_4ch, batch_size=16, shuffle=True, num_workers=0)
    va4 = DataLoader(val_4ch, batch_size=16, shuffle=False, num_workers=0)

    specs = [
        ("UNet_5ch_O1_Consistent", StandardUNet(in_ch=5, base=24), 5, tr5, va5),
        ("ASPP_ResUNet_5ch_O1_Consistent", ASPPResUNet(in_ch=5, base=24), 5, tr5, va5),
        ("UNet_4ch_O1_Clean", StandardUNet(in_ch=4, base=24), 4, tr4, va4),
    ]
    trained, meta = {}, {}
    for name, net, ch, tr_l, va_l in specs:
        net, m = train_model(name, net, tr_l, va_l, device, epochs=20, use_area_loss=False)
        torch.save(net.state_dict(), OUT / f"{name}.pt")
        trained[name] = (net, ch)
        meta[name] = m

    eval_res = evaluate_all_heldout(trained, device)
    report = dict(
        o1_train_views=len(train_5ch), o1_val_views=len(val_5ch),
        o1_val78_gate_ablation=val78,
        training=meta,
        evaluation=eval_res,
    )
    (OUT / "o1_consistent_control_summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved Step 5 O1-clean consistent-mask control to {OUT / 'o1_consistent_control_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
