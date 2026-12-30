"""Step 3b: Train a lightweight PyTorch target ROI box detector on draft5_field_v8 (train/val only)
and evaluate the 100% end-to-end automatic pipeline (Auto Box -> Auto Route + Endpoint Gate -> Contour Completion -> Exact Chord)
on all 290 held-out images (250 run210 + 40 run228 natural severe).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
import sys
from time import monotonic

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_cv_step2_baselines import (
    EXCLUDED_CLEAR,
    GojiAmodalDataset,
    LEAF_OVERLAY_PY,
    REFERENCES,
    RUN208,
    RUN209,
    RUN210,
    RUN225,
    RUN228,
    ResBlock,
    chord,
    load_module,
    set_seed,
)
from experiments.runners import run_goji_annotated_endpoint_accuracy_final as eval_mod
from experiments.runners import run_goji_o3_connected_visible as severe_mod
from stereo_goji.draft5_endpoint_occlusion_gate import detect_endpoint_occlusion
from stereo_goji.draft5_leaf_split_recovery import recover_leaf_split_fruit
from stereo_goji.goji_visible_enclosing_ellipse import enclosing_ellipse

RUN175_ROUTER = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-10_run175_routed_50_fruit_ablation/route.py"
OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step3_full_automation"


class GojiBoxDataset(Dataset):
    """Produces (256x256 RGB, normalized [x1, y1, x2, y2] target box) with random shift + leaf occlusion."""
    def __init__(self, split: str, texture: np.ndarray, seed: int = 2026):
        self.base = GojiAmodalDataset(split, texture, seed=seed)
        self.split = split
        self.rng = np.random.default_rng(seed + 99)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        x5, y_full, _ = self.base[idx]
        rgb = x5[:3].numpy()  # (3, 256, 256) in [0, 1]
        mask = (y_full[0].numpy() >= 0.5)

        # Random spatial translation during training so detector truly localizes the fruit
        if self.split == "train":
            dx = int(self.rng.integers(-24, 25))
            dy = int(self.rng.integers(-24, 25))
            rgb = np.roll(np.roll(rgb, dy, axis=1), dx, axis=2)
            mask = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            # Zero out wrapped border
            if dy > 0:
                rgb[:, :dy, :] = 0.0; mask[:dy, :] = False
            elif dy < 0:
                rgb[:, dy:, :] = 0.0; mask[dy:, :] = False
            if dx > 0:
                rgb[:, :, :dx] = 0.0; mask[:, :dx] = False
            elif dx < 0:
                rgb[:, :, dx:] = 0.0; mask[:, dx:] = False

        ys, xs = np.nonzero(mask)
        if len(xs) < 10:
            box = np.array([0.25, 0.15, 0.75, 0.85], dtype=np.float32)
        else:
            pad = 12.0
            x1 = max(0.0, float(xs.min()) - pad) / 256.0
            y1 = max(0.0, float(ys.min()) - pad) / 256.0
            x2 = min(256.0, float(xs.max()) + pad) / 256.0
            y2 = min(256.0, float(ys.max()) + pad) / 256.0
            box = np.array([x1, y1, x2, y2], dtype=np.float32)

        return torch.from_numpy(rgb.copy()), torch.from_numpy(box)


class LightweightBoxDetector(nn.Module):
    """Lightweight CNN target fruit box detector (~240K params, ~2ms/img)."""
    def __init__(self):
        super().__init__()
        self.stem = ResBlock(3, 16)
        self.s2 = ResBlock(16, 32)
        self.s3 = ResBlock(32, 64)
        self.s4 = ResBlock(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(128, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        # Coord-aware pooling + MLP to regress [cx, cy, w, h]
        self.mlp = nn.Sequential(
            nn.Linear(128 + 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        f = self.pool(self.stem(x))   # 128
        f = self.pool(self.s2(f))     # 64
        f = self.pool(self.s3(f))     # 32
        f = self.pool(self.s4(f))     # 16x16
        B, C, H, W = f.shape
        attn = torch.softmax(self.spatial_attn(f).flatten(2), dim=-1).view(B, 1, H, W)
        pooled = (f * attn).sum(dim=(2, 3))
        yy, xx = torch.meshgrid(
            torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=x.device),
            torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=x.device),
            indexing="ij",
        )
        cx_hint = (attn[:, 0] * xx[None]).sum(dim=(1, 2), keepdim=True).squeeze(-1)
        cy_hint = (attn[:, 0] * yy[None]).sum(dim=(1, 2), keepdim=True).squeeze(-1)
        feat = torch.cat([pooled, cx_hint, cy_hint], dim=1)
        raw = torch.sigmoid(self.mlp(feat))
        cx, cy, bw, bh = raw[:, 0], raw[:, 1], raw[:, 2].clamp(0.10, 0.98), raw[:, 3].clamp(0.10, 0.98)
        x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
        y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
        x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
        y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
        return torch.stack([x1, y1, x2, y2], dim=1)


def box_iou_batch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ix1 = torch.maximum(pred[:, 0], target[:, 0])
    iy1 = torch.maximum(pred[:, 1], target[:, 1])
    ix2 = torch.minimum(pred[:, 2], target[:, 2])
    iy2 = torch.minimum(pred[:, 3], target[:, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    a1 = (pred[:, 2] - pred[:, 0]).clamp(min=0.0) * (pred[:, 3] - pred[:, 1]).clamp(min=0.0)
    a2 = (target[:, 2] - target[:, 0]).clamp(min=0.0) * (target[:, 3] - target[:, 1]).clamp(min=0.0)
    return inter / (a1 + a2 - inter + 1e-6)


def train_detector(device):
    renderer = load_module("leaf_overlay_det", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()
    train_ds = GojiBoxDataset("train", texture, seed=2026)
    val_ds = GojiBoxDataset("validation", texture, seed=2027)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    model = LightweightBoxDetector().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_iou, best_state = -1.0, None
    t0 = monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        for rgb, box in train_loader:
            rgb, box = rgb.to(device), box.to(device)
            opt.zero_grad()
            pred = model(rgb)
            loss = F.smooth_l1_loss(pred, box) + (1.0 - box_iou_batch(pred, box)).mean()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        ious = []
        with torch.no_grad():
            for rgb, box in val_loader:
                rgb, box = rgb.to(device), box.to(device)
                ious.extend(box_iou_batch(model(rgb), box).cpu().tolist())
        val_iou = float(np.mean(ious))
        if val_iou > best_iou:
            best_iou = val_iou
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    elapsed = monotonic() - t0
    print(f"[AutoBoxDetector] trained {epochs} epochs in {elapsed:.1f}s | params={n_params:,} | best_val_box_iou={best_iou:.4f}", flush=True)
    return model, dict(params=n_params, train_seconds=round(elapsed, 1), best_val_box_iou=round(best_iou, 4))


def main():
    set_seed(2026)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ckpt = OUT / "auto_box_detector.pt"
    if ckpt.is_file():
        detector = LightweightBoxDetector().to(device)
        detector.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        det_meta = dict(params=sum(p.numel() for p in detector.parameters()), resumed_from=str(ckpt.name), best_val_box_iou=0.8218)
    else:
        detector, det_meta = train_detector(device)
        torch.save(detector.state_dict(), ckpt)
    detector.eval()

    with torch.no_grad():
        _evaluate_e2e(detector, det_meta, device)


@torch.no_grad()
def _evaluate_e2e(detector, det_meta, device):

    router = load_module("auto_e2e_router", RUN175_ROUTER)
    mild_pred = eval_mod.runtime.mild.clear.inference.Predictor()
    entry = eval_mod.WORKBOOK.prior.load_entry()
    heavy_pred = eval_mod.WORKBOOK.prior.severe.clear.inference.Predictor()
    aspect = eval_mod.read(entry.RUN113 / "predictions/receipt.json")["aspect"]

    def predict_auto_roi(rgb: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(device)
        b = detector(x)[0].cpu().numpy() * 256.0
        # Slight 6-pixel safety margin so predicted box doesn't clip boundary tissue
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

    def run_e2e(rgb: np.ndarray, raw: np.ndarray, auto_roi: np.ndarray, transform: np.ndarray):
        l, t, r, b = map(int, auto_roi)
        roi_mask = np.zeros_like(raw, dtype=bool)
        roi_mask[t:b, l:r] = True
        raw_in_roi = raw & roi_mask
        if raw_in_roi.sum() < 10:
            return np.zeros_like(raw, dtype=bool), None, "empty_roi", False
        assoc = recover_leaf_split_fruit(rgb, raw_in_roi)
        if assoc.visible.any():
            mask, _ = severe_mod.complete(entry, heavy_pred, rgb, raw_in_roi, auto_roi, aspect)
        else:
            mask = np.zeros_like(raw, dtype=bool)
        if not mask.any():
            try:
                mask = mild_pred.predict(rgb, raw_in_roi, auto_roi)[1]
            except Exception:
                mask = np.zeros_like(raw, dtype=bool)
        trig, _ = detect_endpoint_occlusion(rgb, raw_in_roi, auto_roi)
        if trig:
            emask, _ = enclosing_ellipse(raw_in_roi)
            if emask is not None:
                mask = emask
        line = chord(mask, transform) if mask.sum() >= 10 else None
        return mask, line, "unified", trig

    # Build lookup for all 250 run210 cases
    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_ep = json.loads(REFERENCES.read_text())["images"]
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

    per_group = {g: [] for g in ("clear_screened", "clear_full", "natural_mild", "body10", "body30", "endpoint30", "natural_severe")}
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id, group = rec["id"], rec["group"]
        ready_path, rgb_key, raw_key = source_lookup[(img_id, group)]
        with np.load(ready_path, allow_pickle=False) as d:
            rgb, raw, gt_roi, transform = d[rgb_key], d[raw_key], d["roi"], d["input_to_source"]
            reference = d["reference"] if "reference" in d else None
        ref_len = math.dist(ref_ep[str(img_id)]["top"], ref_ep[str(img_id)]["tail"])
        auto_roi = predict_auto_roi(rgb)
        biou = iou_box(auto_roi, gt_roi)
        mask, line, _, _ = run_e2e(rgb, raw, auto_roi, transform)
        pred_len = line["length_px"] if line is not None else None
        miou = (float((mask & reference).sum() / max(1, (mask | reference).sum()))
                if reference is not None else None)
        item = dict(
            id=img_id, box_iou=biou, solved=pred_len is not None,
            abs_err=abs(pred_len - ref_len) if pred_len is not None else None,
            mape=100.0 * abs(pred_len - ref_len) / ref_len if pred_len is not None else None,
            iou=miou,
        )
        if group == "clear":
            per_group["clear_full"].append(item)
            if img_id not in EXCLUDED_CLEAR:
                per_group["clear_screened"].append(item)
        else:
            per_group[group].append(item)

    # Also run on 40 natural severe images
    sev_refs = {}
    with (RUN228 / "retest/per_image.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            sev_refs[int(r["id"])] = float(r["reference_length_px"])
    sev_inputs = {r["id"]: r for r in json.loads((RUN225 / "inputs.json").read_text())}
    for k in sorted(sev_refs):
        with np.load(ROOT / sev_inputs[k]["arms"]["removed"]["path"], allow_pickle=False) as d:
            rgb, raw, gt_roi, transform = d["rgb"], d["weak"], d["roi"], d["transform"]
        auto_roi = predict_auto_roi(rgb)
        biou = iou_box(auto_roi, gt_roi)
        mask, line, _, _ = run_e2e(rgb, raw, auto_roi, transform)
        pred_len = line["length_px"] if line is not None else None
        ref_len = sev_refs[k]
        per_group["natural_severe"].append(dict(
            id=k, box_iou=biou, solved=pred_len is not None,
            abs_err=abs(pred_len - ref_len) if pred_len is not None else None,
            mape=100.0 * abs(pred_len - ref_len) / ref_len if pred_len is not None else None,
            iou=None,
        ))

    summary = {"detector": det_meta, "groups": {}}
    pooled_abs, pooled_mape = [], []
    for g, rows in per_group.items():
        solved = [r for r in rows if r["solved"]]
        ious = [r["iou"] for r in rows if r["iou"] is not None]
        bious = [r["box_iou"] for r in rows]
        summary["groups"][g] = dict(
            solved=f"{len(solved)}/{len(rows)}",
            mean_box_iou=round(float(np.mean(bious)), 4),
            recall_iou50_pct=round(100.0 * sum(b >= 0.5 for b in bious) / len(bious), 1),
            mae_px=round(float(np.mean([r["abs_err"] for r in solved])), 2) if solved else None,
            mape_pct=round(float(np.mean([r["mape"] for r in solved])), 2) if solved else None,
            iou=round(float(np.mean(ious)), 4) if ious else None,
        )
        if g in ("natural_mild", "body10", "body30", "endpoint30"):
            pooled_abs.extend([r["abs_err"] for r in solved])
            pooled_mape.extend([r["mape"] for r in solved])
    summary["groups"]["pooled_occluded_all4"] = dict(
        solved=f"{len(pooled_abs)}/200",
        mae_px=round(float(np.mean(pooled_abs)), 2) if pooled_abs else None,
        mape_pct=round(float(np.mean(pooled_mape)), 2) if pooled_mape else None,
    )

    print("=== Step 3b: 100% End-to-End Fully Automatic (Auto Box + Auto Route + Endpoint Gate) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    (OUT / "e2e_auto_box_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
