#!/usr/bin/env python3
"""Step 10: Verify 100% bit-exact mask equivalence and benchmark Tier-1 fast inference
across all 285 evaluation conditions (45 clear + 50 body10 + 50 body30 + 50 endpoint30
+ 50 natural_mild + 40 natural_severe).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step8_p1_rigor_closure import STEP3B_CKPT, _load_heldout_cases
from stereo_goji.draft5_fast_inference import FastAutoPipeline

CF_MASKS = ROOT / "experiments/results/draft5_cv_upgrade_v1/contour_first_v1/masks"
OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step10_fast_inference"


def load_ref_mask(grp: str, cid: int) -> np.ndarray:
    arr = np.load(CF_MASKS / f"{grp}_{cid}_auto.npy")
    return np.unpackbits(arr).reshape(256, 256).astype(bool)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases_210, cases_sev, _ = _load_heldout_cases()
    all_cases = [
        dict(c, eval_group="clear") for c in cases_210 if c["group"] == "clear" and c["clear_screened"]
    ] + [
        dict(c, eval_group=c["group"]) for c in cases_210 if c["group"] != "clear"
    ] + [
        dict(c, eval_group="severe") for c in cases_sev
    ]
    assert len(all_cases) == 285

    pipe = FastAutoPipeline(STEP3B_CKPT)
    # Warmup 2 calls (excluded from timing)
    for c in all_cases[:2]:
        pipe.run(c["rgb"], c["raw"], c["tr"])

    by_group = {g: {"model_ms": [], "chord_ms": [], "total_ms": [], "exact": 0, "n": 0, "mismatches": []}
                for g in ("clear", "natural_mild", "body10", "body30", "endpoint30", "severe")}

    for c in all_cases:
        g = c["eval_group"]
        ref_m = load_ref_mask(g, c["id"])
        pred_m, _, timing, _ = pipe.run(c["rgb"], c["raw"], c["tr"])
        if isinstance(timing, float):
            timing = dict(model_ms=timing, chord_ms=0.0, total_ms=timing)
        eq = bool(np.array_equal(pred_m, ref_m))
        by_group[g]["n"] += 1
        by_group[g]["exact"] += int(eq)
        if not eq:
            diff_px = int((pred_m ^ ref_m).sum())
            by_group[g]["mismatches"].append(dict(id=c["id"], diff_px=diff_px))
        by_group[g]["model_ms"].append(timing["model_ms"])
        by_group[g]["chord_ms"].append(timing["chord_ms"])
        by_group[g]["total_ms"].append(timing["total_ms"])

    summary = {"groups": {}, "overall_all285": {}}
    all_model, all_chord, all_total = [], [], []
    total_exact, total_n = 0, 0

    for g, d in by_group.items():
        all_model.extend(d["model_ms"])
        all_chord.extend(d["chord_ms"])
        all_total.extend(d["total_ms"])
        total_exact += d["exact"]
        total_n += d["n"]
        summary["groups"][g] = dict(
            n=d["n"],
            bit_exact=f"{d['exact']}/{d['n']} ({100.0*d['exact']/d['n']:.2f}%)",
            mismatches=d["mismatches"],
            model_med_ms=round(float(np.median(d["model_ms"])), 2),
            chord_med_ms=round(float(np.median(d["chord_ms"])), 2),
            total_med_ms=round(float(np.median(d["total_ms"])), 2),
            total_mean_ms=round(float(np.mean(d["total_ms"])), 2),
        )

    summary["overall_all285"] = dict(
        n=total_n,
        bit_exact=f"{total_exact}/{total_n} ({100.0*total_exact/total_n:.2f}%)",
        model_med_ms=round(float(np.median(all_model)), 2),
        chord_med_ms=round(float(np.median(all_chord)), 2),
        total_med_ms=round(float(np.median(all_total)), 2),
        total_mean_ms=round(float(np.mean(all_total)), 2),
    )

    out_json = OUT / "fast_benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
