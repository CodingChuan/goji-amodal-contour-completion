"""Evaluate downloaded AISFormer predictions (aisformer_predictions.zip) using the
EXACT same metric functions, splits, and C++ longest inscribed segment solver as
Table 1A/1B/3A/3B (without touching any existing archived results or manuscript files).

Usage:
  python experiments/runners/evaluate_aisformer_results.py \
      experiments/results/aisformer_baseline_v1/aisformer_predictions.zip
"""
from __future__ import annotations

import ast
import csv
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step2_baselines import chord, clean_mask
from experiments.runners.run_draft5_cv_step6_official_sam_yolo import _load_heldout_cases
from experiments.runners.run_draft5_cv_step2_baselines import EXCLUDED_CLEAR

B = ROOT / "experiments/results/draft5_cv_upgrade_v1"
OUT = ROOT / "experiments/results/aisformer_baseline_v1"


def _pick(f: Path, names: list[str], ns: dict):
    t = ast.parse(f.read_text())
    t.body = [x for x in t.body if isinstance(x, ast.FunctionDef) and x.name in names]
    exec(compile(t, str(f), "exec"), ns)


def main():
    zip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (OUT / "aisformer_predictions.zip")
    assert zip_path.is_file(), f"Missing {zip_path}"

    pred_dir = OUT / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(pred_dir)

    meta = json.loads((pred_dir / "aisformer_run_meta.json").read_text())
    print("=== AISFormer Run Metadata ===")
    print(json.dumps(meta, indent=2))

    ns = {"np": np, "cv2": cv2, "binary_erosion": binary_erosion, "distance_transform_edt": distance_transform_edt}
    _pick(ROOT / "experiments/runners/run_draft5_cv_step8_p1_rigor_closure.py",
          ["compute_contour_metrics", "_mask_to_1px_contour", "_mask_to_boundary_band"], ns)
    _pick(B / "paired_shape_review_v1/compare.py", ["curve", "turn"], ns)
    compute_contour_metrics = ns["compute_contour_metrics"]
    curve, turn = ns["curve"], ns["turn"]

    # Leaf masks binding for controlled R_vis / R_hid
    bind = {}
    for j in (208, 209):
        p = next((ROOT / "experiments/results/draft5_contour_endpoint_v1").glob(f"*run{j}*/frozen_inputs.json"))
        for r in json.loads(p.read_text())["rows"]:
            if 571 <= r["id"] <= 620:
                bind[(j, r["id"])] = ROOT / r["ready"]["path"]

    cases_210, cases_sev, valid_4occ = _load_heldout_cases()
    all_cases = []
    for c in cases_210:
        if c["group"] == "clear" and c["id"] in EXCLUDED_CLEAR:
            continue
        all_cases.append(c)
    for c in cases_sev:
        c2 = dict(c)
        c2["group"] = "severe"
        c2["reference"] = None
        all_cases.append(c2)

    rows = []
    unscreened_err = {"natural_mild": [], "body10": [], "body30": [], "endpoint30": [], "severe": [], "pooled_199": []}
    for c in all_cases:
        g, i = c["group"], int(c["id"])
        npy_p = pred_dir / "masks" / f"{g}_{i}_aisformer.npy"
        raw = np.unpackbits(np.load(npy_p)).reshape(256, 256).astype(bool)
        # Apply identical post-processing as all other neural baselines: largest component + hole fill
        m = clean_mask(raw) if raw.any() else raw

        rec = dict(group=g, id=i, nonempty=int(m.any()), passed=0,
                   iou=None, dice=None, visible=None, hidden=None,
                   assd=None, hd95=None, turn8=None, turn12=None,
                   mae=None, mape=None)

        if m.any():
            cv = curve(m)
            rec["turn8"] = float(turn(cv, 8))
            rec["turn12"] = float(turn(cv, 12))
            ln = chord(m, c["tr"]) if m.sum() >= 10 else None
            if ln is not None:
                err = abs(ln["length_px"] - c["ref_len"])
                rec["mae"] = float(err)
                rec["mape"] = float(100.0 * err / c["ref_len"])
                if g in unscreened_err:
                    if g == "severe" or (i, g) in valid_4occ:
                        unscreened_err[g].append(err)
                        if g != "severe":
                            unscreened_err["pooled_199"].append(err)

        if g in ("clear", "body10", "body30", "endpoint30"):
            with np.load(bind[(209 if g == "endpoint30" else 208, i)]) as z:
                gt = z["reference"].astype(bool)
                leaf = np.zeros_like(gt) if g == "clear" else z["light_leaf" if g == "body10" else "heavy_leaf"].astype(bool)
            out = compute_contour_metrics(m, gt)
            inter = (m & gt).sum()
            prec = float(inter / max(1, m.sum()))
            recl = float(inter / max(1, gt.sum()))
            rec["iou"] = float(out["mask_iou"])
            rec["dice"] = float(2 * inter / max(1, m.sum() + gt.sum()))
            rec["passed"] = int(m.any() and rec["iou"] >= 0.85 and prec >= 0.90 and recl >= 0.90)
            if m.any():
                rec["assd"] = float(out["assd_px"])
                rec["hd95"] = float(out["hd95_px"])
            if g != "clear":
                rec["visible"] = float(100 * (m & gt & ~leaf).sum() / max(1, (gt & ~leaf).sum()))
                rec["hidden"] = float(100 * (m & gt & leaf).sum() / max(1, (gt & leaf).sum()))
        rows.append(rec)

    out_csv = OUT / "aisformer_images.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== AISFormer Summary (Exact Match to Table 1A/1B Metrics) ===")
    summary = {}
    for g in ("clear", "body10", "body30", "endpoint30", "natural_mild", "severe"):
        sub = [r for r in rows if r["group"] == g]
        s = {"n": len(sub), "nonempty": sum(r["nonempty"] for r in sub), "pass": sum(r["passed"] for r in sub)}
        for k in ("iou", "dice", "visible", "hidden", "turn8", "turn12", "assd", "hd95", "mae", "mape"):
            vals = [r[k] for r in sub if r[k] is not None]
            s[k] = round(float(np.mean(vals)), 4) if vals else None
        summary[g] = s
        print(f"  {g:12s} | n={s['n']} ne={s['nonempty']} pass={s['pass']} | "
              f"IoU={s['iou']} Rvis={s['visible']} Rhid={s['hidden']} "
              f"T8={s['turn8']} T12={s['turn12']} ASSD={s['assd']} HD95={s['hd95']} "
              f"MAE={s['mae']} MAPE={s['mape']}")

    print("\n=== Unscreened Pooled Length MAE (px) ===")
    for k, vals in unscreened_err.items():
        if vals:
            print(f"  {k:12s}: n={len(vals)}, MAE={np.mean(vals):.2f} px")

    (OUT / "aisformer_summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    print(f"\nSaved {out_csv} and aisformer_summary.json")


if __name__ == "__main__":
    main()
