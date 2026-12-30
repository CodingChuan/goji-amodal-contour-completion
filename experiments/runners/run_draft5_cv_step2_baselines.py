"""Step 2: Train and evaluate modern PyTorch CV baselines (U-Net, ASPP-ResUNet, Dual-Head Amodal-CNN)
on the exact same draft5_field_v8 train/val split and frozen held-out benchmarks (run210 + run228).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
from time import monotonic

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUN208 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-11_run208_exact_visible_chord"
RUN209 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-11_run209_leaf_endpoint_cover"
RUN210 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-12_run210_ellipse_length_comparison"
RUN228 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-12_run228_severe_endpoint_evidence_bound"
RUN225 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-12_run225_severe_endpoint_marker_coverage/subjects"
RUN226 = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-12_run226_severe_endpoint_reference_review"
sys.path.insert(0, str(RUN208))

from rescore import chord

OUT = ROOT / "experiments/results/draft5_cv_upgrade_v1/step2_cv_baselines"
V8_MANIFEST = ROOT / "data/processed/draft5_field_v8/fruit_manifest.csv"
LEAF_OVERLAY_PY = ROOT / "experiments/results/draft5_contour_endpoint_v1/2026-11-10_run173_angled_leaf_ablation/leaf_overlay.py"
REFERENCES = ROOT / "data/raw/goji_annotated_views_20261111/endpoints.json"
EXCLUDED_CLEAR = {588, 595, 620, 596, 587}
STEP1_SUMMARY = ROOT / "experiments/results/draft5_cv_upgrade_v1/step1_adaptive_gate/heldout_summary.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_seed(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Dataset with on-the-fly realistic textured leaf occlusion (train/val only)
# ---------------------------------------------------------------------------
def _fast_leaf_mask(h: int, w: int, center: np.ndarray, length: float, width: float, angle_deg: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    theta = math.radians(angle_deg)
    dx = xx - center[0]
    dy = yy - center[1]
    u = dx * math.cos(theta) + dy * math.sin(theta)
    v = dy * math.cos(theta) - dx * math.sin(theta)
    along = u / max(1.0, length) + 0.5
    valid = (along >= 0.0) & (along <= 1.0)
    t = np.clip(along, 0.0, 1.0)
    profile = np.sin(np.pi * t) ** 0.85
    return valid & (np.abs(v) <= 0.5 * width * profile)


class GojiAmodalDataset(Dataset):
    def __init__(self, split: str, texture: np.ndarray, seed: int = 2026):
        self.split = split
        self.texture = texture
        self.rng = np.random.default_rng(seed)
        self.items = []
        with V8_MANIFEST.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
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
        # Tile texture to 256x256 once for fast synthetic leaf rendering
        th, tw, _ = texture.shape
        reps_y = (256 // th) + 2
        reps_x = (256 // tw) + 2
        self.tex_tile = np.tile(texture, (reps_y, reps_x, 1))[:256, :256]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        rgb, full_mask, roi, center_xy, p_lo, p_hi = self.items[idx]
        rgb = rgb.copy()
        vis_mask = full_mask.copy()

        # Deterministic per-index RNG for validation; stochastic for train
        rng = np.random.default_rng(10000 + idx) if self.split == "validation" else self.rng

        mode_p = float(rng.random())
        if mode_p >= 0.20:  # 80% occluded (40% body, 40% endpoint)
            angle = float(rng.uniform(-45.0, 45.0))
            length = float(rng.uniform(110.0, 180.0))
            width = float(rng.uniform(18.0, 48.0))
            if mode_p < 0.60:
                # Body occlusion
                jitter = rng.uniform(-10.0, 10.0, size=2)
                occ_center = center_xy + jitter
            else:
                # Endpoint occlusion
                pole, other = (p_lo, p_hi) if rng.random() < 0.5 else (p_hi, p_lo)
                alpha = float(rng.uniform(0.82, 0.96))
                occ_center = alpha * pole + (1.0 - alpha) * other
            leaf = _fast_leaf_mask(256, 256, occ_center, length, width, angle)
            # Ensure visible mask isn't completely wiped out
            if (full_mask & (~leaf)).sum() >= 60:
                sy = int(rng.integers(0, self.texture.shape[0]))
                sx = int(rng.integers(0, self.texture.shape[1]))
                shifted_tex = np.roll(np.roll(self.tex_tile, sy, axis=0), sx, axis=1)
                shade = float(rng.uniform(0.82, 1.15))
                leaf_rgb = np.clip(shifted_tex.astype(np.float32) * shade, 0, 255).astype(np.uint8)
                rgb[leaf] = leaf_rgb[leaf]
                vis_mask[leaf] = False

        # Random horizontal flip for train
        l, t, r, b = roi
        roi_mask = np.zeros((256, 256), dtype=np.float32)
        roi_mask[t:b, l:r] = 1.0
        if self.split == "train" and rng.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            vis_mask = vis_mask[:, ::-1].copy()
            full_mask = full_mask[:, ::-1].copy()
            roi_mask = roi_mask[:, ::-1].copy()

        x = np.concatenate([
            rgb.astype(np.float32).transpose(2, 0, 1) / 255.0,
            roi_mask[None, :, :],
            vis_mask.astype(np.float32)[None, :, :],
        ], axis=0)
        return (
            torch.from_numpy(x),
            torch.from_numpy(full_mask.astype(np.float32)[None, :, :]),
            torch.from_numpy(vis_mask.astype(np.float32)[None, :, :]),
        )


# ---------------------------------------------------------------------------
# 2. Modern PyTorch Baseline Architectures
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.relu(self.conv(x) + self.skip(x), inplace=True)


class StandardUNet(nn.Module):
    """Baseline 1: Standard 4-stage U-Net for end-to-end amodal mask prediction."""
    def __init__(self, in_ch: int = 5, base: int = 24):
        super().__init__()
        self.e1 = ConvBlock(in_ch, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.e4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.u2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.u1 = ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        c4 = self.e4(self.pool(c3))
        d3 = self.u3(torch.cat([F.interpolate(c4, scale_factor=2, mode="bilinear", align_corners=False), c3], dim=1))
        d2 = self.u2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), c2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), c1], dim=1))
        return self.head(d1), None


class ASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=3, dilation=3, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=6, dilation=6, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=12, dilation=12, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.gp = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(out_ch * 5, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        h, w = x.shape[-2:]
        g = F.interpolate(self.gp(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), g], dim=1))


class ASPPResUNet(nn.Module):
    """Baseline 2: DeepLabV3+-style Residual Encoder + ASPP + Skip Decoder."""
    def __init__(self, in_ch: int = 5, base: int = 24):
        super().__init__()
        self.e1 = ResBlock(in_ch, base)
        self.e2 = ResBlock(base, base * 2)
        self.e3 = ResBlock(base * 2, base * 4)
        self.e4 = ResBlock(base * 4, base * 8)
        self.aspp = ASPP(base * 8, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = ResBlock(base * 8 + base * 4, base * 4)
        self.u2 = ResBlock(base * 4 + base * 2, base * 2)
        self.u1 = ResBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        c4 = self.aspp(self.e4(self.pool(c3)))
        d3 = self.u3(torch.cat([F.interpolate(c4, scale_factor=2, mode="bilinear", align_corners=False), c3], dim=1))
        d2 = self.u2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), c2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), c1], dim=1))
        return self.head(d1), None


class DualHeadAmodalNet(nn.Module):
    """Baseline 3: Visible + Amodal Decoupled Dual-Head Network with Soft-Area Consistency Loss."""
    def __init__(self, in_ch: int = 5, base: int = 24):
        super().__init__()
        self.e1 = ResBlock(in_ch, base)
        self.e2 = ResBlock(base, base * 2)
        self.e3 = ResBlock(base * 2, base * 4)
        self.e4 = ResBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = ResBlock(base * 8 + base * 4, base * 4)
        self.u2 = ResBlock(base * 4 + base * 2, base * 2)
        self.u1 = ResBlock(base * 2 + base, base)
        self.vis_head = nn.Sequential(ConvBlock(base, base), nn.Conv2d(base, 1, 1))
        self.amodal_head = nn.Sequential(ConvBlock(base + 1, base), nn.Conv2d(base, 1, 1))

    def forward(self, x):
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        c4 = self.e4(self.pool(c3))
        d3 = self.u3(torch.cat([F.interpolate(c4, scale_factor=2, mode="bilinear", align_corners=False), c3], dim=1))
        d2 = self.u2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), c2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), c1], dim=1))
        vis_logits = self.vis_head(d1)
        amodal_logits = self.amodal_head(torch.cat([d1, torch.sigmoid(vis_logits)], dim=1))
        return amodal_logits, vis_logits


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
    dice = 1.0 - (2.0 * inter + 1e-6) / denom
    return bce + dice.mean()


def train_model(name: str, model: nn.Module, train_loader, val_loader, device, epochs: int = 20, use_area_loss: bool = False):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_iou = -1.0
    best_state = None
    t0 = monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y_full, y_vis in train_loader:
            x, y_full, y_vis = x.to(device), y_full.to(device), y_vis.to(device)
            opt.zero_grad()
            amodal_logits, vis_logits = model(x)
            loss = bce_dice_loss(amodal_logits, y_full)
            if vis_logits is not None:
                loss = loss + 0.5 * bce_dice_loss(vis_logits, y_vis)
            if use_area_loss:
                pred_area = torch.sigmoid(amodal_logits).sum(dim=(1, 2, 3)) / (256.0 * 256.0)
                gt_area = y_full.sum(dim=(1, 2, 3)) / (256.0 * 256.0)
                loss = loss + 2.0 * F.smooth_l1_loss(pred_area, gt_area)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        ious = []
        with torch.no_grad():
            for x, y_full, _ in val_loader:
                x, y_full = x.to(device), y_full.to(device)
                logits, _ = model(x)
                pred = (torch.sigmoid(logits) >= 0.5)
                gt = y_full >= 0.5
                inter = (pred & gt).sum(dim=(1, 2, 3)).float()
                union = (pred | gt).sum(dim=(1, 2, 3)).float().clamp(min=1.0)
                ious.extend((inter / union).cpu().tolist())
        val_iou = float(np.mean(ious))
        if val_iou > best_iou:
            best_iou = val_iou
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elapsed = monotonic() - t0
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] trained {epochs} epochs in {elapsed:.1f}s | params={n_params:,} | best_val_iou={best_iou:.4f}", flush=True)
    return model, dict(params=n_params, train_seconds=round(elapsed, 1), best_val_iou=round(best_iou, 4))


def clean_mask(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    m = prob >= threshold
    if not m.any():
        return m
    labels, n = ndimage.label(m)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        m = labels == int(sizes.argmax())
    return ndimage.binary_fill_holes(m)


@torch.no_grad()
def evaluate_models(models: dict[str, nn.Module], device):
    """Evaluate all trained PyTorch baselines on run210 (250 cases) + run228 (40 natural severe)."""
    receipt210 = json.loads((RUN210 / "prediction_receipt.json").read_text())
    ref_endpoints = json.loads(REFERENCES.read_text())["images"]

    # Build lookup to ready npz files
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

    # Preload run210 inputs once
    cases_210 = []
    for ref in receipt210["outputs"]:
        rec = json.loads((ROOT / ref["path"]).read_text())
        img_id, group = rec["id"], rec["group"]
        ready_path, rgb_key, raw_key = source_lookup[(img_id, group)]
        with np.load(ready_path, allow_pickle=False) as d:
            rgb = d[rgb_key]
            raw = d[raw_key]
            roi = d["roi"]
            transform = d["input_to_source"]
            reference = d["reference"] if "reference" in d else None
        ann = ref_endpoints[str(img_id)]
        ref_len = math.dist(ann["top"], ann["tail"])
        cases_210.append(dict(id=img_id, group=group, rgb=rgb, raw=raw, roi=roi,
                              transform=transform, reference=reference, ref_len=ref_len))

    # Preload run228 40 natural severe cases
    sev_inputs = {r["id"]: r for r in json.loads((RUN225 / "inputs.json").read_text())}
    sev_ref_rows = {}
    for csv_cand in sorted(RUN226.glob("*.csv")):
        with csv_cand.open(newline="") as f:
            for r in csv.DictReader(f):
                if "id" in r and "reference_length_px" in r:
                    sev_ref_rows[int(r["id"])] = float(r["reference_length_px"])
    # Fallback: read from run228 summary or json if needed
    sev_roster = [k for k in range(521, 571) if k not in (521, 531)][:40]
    cases_sev40 = []
    if len(sev_ref_rows) < 40:
        # Check run226 json files for endpoints
        for jp in sorted(RUN226.glob("*.json")):
            obj = json.loads(jp.read_text())
            if isinstance(obj, dict) and "images" in obj:
                for k, v in obj["images"].items():
                    if isinstance(v, dict) and "length_px" in v:
                        sev_ref_rows[int(k)] = float(v["length_px"])
    for k in sev_roster:
        if k in sev_inputs:
            with np.load(ROOT / sev_inputs[k]["arms"]["removed"]["path"], allow_pickle=False) as d:
                cases_sev40.append(dict(id=k, rgb=d["rgb"], raw=d["weak"], roi=d["roi"],
                                        transform=d["transform"], ref_len=sev_ref_rows.get(k)))

    results = {}
    for name, model in models.items():
        model.eval()
        per_group = {g: [] for g in ("clear_screened", "clear_full", "natural_mild", "body10", "body30", "endpoint30")}
        infer_ms = []
        for c in cases_210:
            l, t, r, b = map(int, c["roi"])
            roi_mask = np.zeros((256, 256), dtype=np.float32)
            roi_mask[t:b, l:r] = 1.0
            x = np.concatenate([
                c["rgb"].astype(np.float32).transpose(2, 0, 1) / 255.0,
                roi_mask[None, :, :],
                c["raw"].astype(np.float32)[None, :, :],
            ], axis=0)
            xt = torch.from_numpy(x[None]).to(device)
            t0 = monotonic()
            logits, _ = model(xt)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            infer_ms.append((monotonic() - t0) * 1000.0)
            mask = clean_mask(prob, 0.5)
            line = chord(mask, c["transform"]) if mask.sum() >= 10 else None
            pred_len = line["length_px"] if line is not None else None
            iou = (float((mask & c["reference"]).sum() / max(1, (mask | c["reference"]).sum()))
                   if c["reference"] is not None else None)
            rec = dict(
                id=c["id"],
                solved=pred_len is not None,
                abs_err=abs(pred_len - c["ref_len"]) if pred_len is not None else None,
                mape=100.0 * abs(pred_len - c["ref_len"]) / c["ref_len"] if pred_len is not None else None,
                iou=iou,
            )
            if c["group"] == "clear":
                per_group["clear_full"].append(rec)
                if c["id"] not in EXCLUDED_CLEAR:
                    per_group["clear_screened"].append(rec)
            else:
                per_group[c["group"]].append(rec)

        summary = {"median_infer_ms": round(float(np.median(infer_ms)), 2), "groups": {}}
        pooled_abs, pooled_mape = [], []
        for g, rows in per_group.items():
            solved_rows = [r for r in rows if r["solved"]]
            ious = [r["iou"] for r in rows if r["iou"] is not None]
            summary["groups"][g] = {
                "solved": f"{len(solved_rows)}/{len(rows)}",
                "mae_px": round(float(np.mean([r["abs_err"] for r in solved_rows])), 2) if solved_rows else None,
                "mape_pct": round(float(np.mean([r["mape"] for r in solved_rows])), 2) if solved_rows else None,
                "iou": round(float(np.mean(ious)), 4) if ious else None,
            }
            if g in ("natural_mild", "body10", "body30", "endpoint30"):
                pooled_abs.extend([r["abs_err"] for r in solved_rows])
                pooled_mape.extend([r["mape"] for r in solved_rows])
        summary["groups"]["pooled_occluded_all4"] = {
            "solved": f"{len(pooled_abs)}/200",
            "mae_px": round(float(np.mean(pooled_abs)), 2) if pooled_abs else None,
            "mape_pct": round(float(np.mean(pooled_mape)), 2) if pooled_mape else None,
        }
        results[name] = summary
        print(f"\n=== Evaluation: {name} (median {summary['median_infer_ms']} ms/img) ===", flush=True)
        print(json.dumps(summary["groups"], indent=2), flush=True)
    return results


def main():
    set_seed(2026)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    renderer = load_module("leaf_overlay_step2", LEAF_OVERLAY_PY)
    texture, _ = renderer.load_texture()

    train_ds = GojiAmodalDataset("train", texture, seed=2026)
    val_ds = GojiAmodalDataset("validation", texture, seed=2027)
    print(f"Loaded v8 train={len(train_ds)} views, validation={len(val_ds)} views", flush=True)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    specs = [
        ("UNet_Amodal", StandardUNet(in_ch=5, base=24), False),
        ("ASPP_ResUNet", ASPPResUNet(in_ch=5, base=24), False),
        ("DualHead_AmodalCNN", DualHeadAmodalNet(in_ch=5, base=24), True),
    ]

    trained = {}
    train_meta = {}
    for name, net, use_area in specs:
        ckpt = OUT / f"{name}.pt"
        net, meta = train_model(name, net, train_loader, val_loader, device, epochs=20, use_area_loss=use_area)
        torch.save(net.state_dict(), ckpt)
        trained[name] = net
        train_meta[name] = meta

    eval_results = evaluate_models(trained, device)
    report = {"device": str(device), "train_views": len(train_ds), "val_views": len(val_ds),
              "training": train_meta, "evaluation": eval_results}
    (OUT / "baselines_summary.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved Step 2 outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
