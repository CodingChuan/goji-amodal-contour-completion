#!/usr/bin/env python3
"""Run the frozen shoulder-cap mask and artificial-occlusion pilot."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_automatic_contour import digest, write_json
from stereo_goji.draft5_automatic_contour import complete_fruit_contour
from stereo_goji.draft5_internal_chord import longest_internal_chord_optimized, supercover_pixels
from stereo_goji.draft5_shoulder_tangent_cap import reconstruct_shoulder_cap

MANIFEST = ROOT / 'data/processed/draft5_field_v8/fruit_manifest.csv'
OUTPUT = ROOT / 'experiments/results/draft5_contour_endpoint_v1/2026-11-08_run18_shoulder_cap_batch_trial'
CONTRACT = 'docs/experiment_plans/draft5_contour_endpoint_v1/shoulder_tangent_cap_batch_trial.md'
LIMIT_SECONDS = 120


def sample_rows():
    with MANIFEST.open(newline='') as source:
        train = [row for row in csv.DictReader(source) if row['split'] == 'train' and row['fruit_id'] not in {'2', '7'}]
    return sorted(train, key=lambda row: hashlib.sha256(f"shoulder-batch-v1:{row['fruit_id']}".encode()).hexdigest())[:12]


def read_bound(row, side, kind):
    path = ROOT / row[f'{side}_{kind}_path']
    if digest(path) != row[f'{side}_{kind}_sha256']:
        raise ValueError(f'input hash mismatch: {path}')
    with Image.open(path) as img:
        array = np.array(img.convert('RGB' if kind == 'image' else 'L'))
    if array.shape[:2] != (256, 256) or (kind == 'mask' and not np.isin(array, (0, 255)).all()):
        raise ValueError(f'invalid input dimensions or mask values: {path}')
    return array


def readout(mask):
    if np.count_nonzero(mask) < 2:
        return {'valid': False, 'reason': 'insufficient foreground'}
    result = longest_internal_chord_optimized(mask, time_limit_seconds=0.8)
    chord = result.chord
    if not (result.optimality_proven and chord.valid):
        return {'valid': False, 'reason': chord.reason or result.status}
    if not all(mask[y, x] for x, y in supercover_pixels(chord.start_xy, chord.end_xy)):
        raise RuntimeError('certified chord crosses background')
    return {'valid': True, 'length_px': chord.length_px, 'endpoints_xy': [chord.start_xy, chord.end_xy]}


def reconstruct(mask):
    started = time.monotonic()
    try:
        cap = reconstruct_shoulder_cap(mask.astype(np.uint8) * 255)
    except ValueError as exc:
        return None, {'valid': False, 'reason': str(exc)}
    body = (mask & ~cap.excluded_fragments) | cap.removed_from_cap
    if (ndimage.label(cap.silhouette)[1] != 1 or
            np.any((cap.silhouette ^ body) & ~cap.cap_region)):
        raise RuntimeError('cap changed subject outside the permitted region or is disconnected')
    return cap, {'valid': True, 'added': int(cap.added.sum()), 'removed_from_cap': int(cap.removed_from_cap.sum()),
                 'excluded_fragments': int(cap.excluded_fragments.sum()), 'fit_seconds': time.monotonic()-started}


def occluders(body):
    pixels = np.argwhere(body).astype(float)
    center = pixels.mean(axis=0)
    centered = pixels - center
    _, axes = np.linalg.eigh(centered.T @ centered)
    axial = axes[:, 1] * (-1 if axes[0, 1] > 0 else 1)
    lateral = axes[:, 0]
    across = centered @ lateral
    q05, mid, q95 = np.percentile(across, [5, 50, 95])
    width = float(q95-q05)
    y, x = np.ogrid[:body.shape[0], :body.shape[1]]
    dy, dx = y-center[0], x-center[1]
    u = dy*axial[0] + dx*axial[1]
    v = dy*lateral[0] + dx*lateral[1]
    top = float((centered @ axial).max())
    for label, half_width, depth in [('small', 0.10, 0.35), ('large', 0.20, 0.50)]:
        yield label, (np.abs(v-mid) <= half_width*width) & (u >= top-depth*width)


def iou(reference, estimate):
    union = np.count_nonzero(reference | estimate)
    return float(np.count_nonzero(reference & estimate) / union) if union else None


def length_errors(reference, measured):
    if not (reference['valid'] and measured['valid']):
        return {}
    a = np.array(reference['endpoints_xy']); b = np.array(measured['endpoints_xy'])
    return {'length_abs_error_px': abs(measured['length_px']-reference['length_px']),
            'endpoint_mean_error_px': float(min(np.linalg.norm(a-b, axis=1).mean(),
                                                np.linalg.norm(a-b[::-1], axis=1).mean()))}


def render_view(rgb, mask, cap, title):
    points = np.argwhere(mask)
    y0, x0 = np.maximum(points.min(axis=0)-12, 0)
    y1, x1 = np.minimum(points.max(axis=0)+13, mask.shape)
    crop = (x0, y0, x1, y1)
    box = Image.new('RGB', (214, 155), '#f3f5f8')
    draw = ImageDraw.Draw(box)
    draw.text((7, 6), title, fill='#253041')
    source = ImageOps.contain(Image.fromarray(rgb).crop(crop), (104, 130), Image.Resampling.LANCZOS)
    if cap is not None:
        sx, sy = source.width/(x1-x0), source.height/(y1-y0)
        ImageDraw.Draw(source).line([((x-x0+0.5)*sx, (y-y0+0.5)*sy) for x, y in cap.curve_xy], fill='#69ffe1', width=2)
    binary = mask if cap is None else cap.silhouette
    result = ImageOps.contain(Image.fromarray(binary.astype(np.uint8)*255).crop(crop), (104, 130))
    box.paste(source, (53-source.width//2, 22))
    box.paste(result, (160-result.width//2, 22))
    return box


def paired_summary(records):
    output = defaultdict(dict)
    for severity in ('small', 'large'):
        cases = [case for view in records for case in view['controlled'] if case['severity'] == severity]
        counts = output[severity]
        counts.update(views=len(cases), reconstructed=sum(case['cap']['valid'] for case in cases))
        for key in ('whole_iou', 'hidden_region_iou', 'length_abs_error_px', 'endpoint_mean_error_px'):
            paired = [(case['visible'][key], case['completed'][key]) for case in cases
                      if key in case['visible'] and key in case['completed']]
            counts[key] = {'paired_views': len(paired), 'visible_mean': float(np.mean([a for a,b in paired])) if paired else None,
                           'completed_mean': float(np.mean([b for a,b in paired])) if paired else None}
    return dict(output)


def main():
    started = time.monotonic()
    OUTPUT.mkdir(exist_ok=False)
    sources = [CONTRACT, 'stereo_goji/draft5_shoulder_tangent_cap.py', 'stereo_goji/draft5_automatic_contour.py',
               'stereo_goji/draft5_internal_chord.py', 'experiments/runners/run_draft5_automatic_contour.py',
               'experiments/runners/run_draft5_shoulder_cap_batch_trial.py']
    for source in sources:
        target = OUTPUT/'source_snapshot'/source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/source, target)
    rows = sample_rows()
    write_json(OUTPUT/'selection.json', {'manifest_sha256': digest(MANIFEST), 'fruit_ids': [r['fruit_id'] for r in rows],
                                       'views': [{k: v for k,v in r.items() if k in {'fruit_id','split'} or
                                                  k.startswith(('left_image_', 'left_mask_', 'right_image_', 'right_mask_'))}
                                                 for r in rows]})
    records = []
    sheet = Image.new('RGB', (4*214, 6*155), '#f3f5f8')
    for row in rows:
        for side in ('left', 'right'):
            view = f"{row['fruit_id']}_{side}"
            mask = read_bound(row, side, 'mask') > 0
            rgb = read_bound(row, side, 'image')
            cap, natural = reconstruct(mask)
            if cap is not None:
                Image.fromarray(cap.silhouette.astype(np.uint8)*255).save(OUTPUT/f'{view}_cap.png')
                natural['line'] = readout(cap.silhouette)
            index = len(records)
            sheet.paste(render_view(rgb, mask, cap, f"{view}  |  {'completed' if cap else 'no output'}"),
                        ((index % 4)*214, (index // 4)*155))
            record = {'view': view, 'natural': natural, 'controlled': []}
            try:
                body = complete_fruit_contour(mask.astype(np.uint8)*255).observed_body
            except ValueError as exc:
                record['controlled_rejection'] = str(exc)
            else:
                ref = readout(body)
                for severity, region in occluders(body):
                    hidden = body & region
                    visible = body & ~region
                    case = {'severity': severity, 'hidden_pixels': int(hidden.sum()), 'reference_line': ref,
                            'cap': {'valid': False, 'reason': 'empty occlusion'}, 'visible': {}, 'completed': {}}
                    if hidden.any():
                        fitted, case['cap'] = reconstruct(visible)
                        line = readout(visible)
                        case['visible'] = {'whole_iou': iou(body, visible), 'hidden_region_iou': 0.0,
                                           **length_errors(ref, line), 'line': line}
                        if fitted is not None:
                            line = readout(fitted.silhouette)
                            case['completed'] = {'whole_iou': iou(body, fitted.silhouette),
                                                 'hidden_region_iou': iou(hidden, fitted.silhouette & region),
                                                 **length_errors(ref, line), 'line': line}
                    record['controlled'].append(case)
            records.append(record)
            write_json(OUTPUT/'progress.json', records)
            if time.monotonic()-started > LIMIT_SECONDS:
                raise TimeoutError('120 second trial budget reached')
    sheet.save(OUTPUT/'natural_contact_sheet.png')
    write_json(OUTPUT/'summary.json', {'views': records, 'controlled_paired': paired_summary(records),
                                      'elapsed_seconds': time.monotonic()-started, 'data_role': 'train-only development',
                                      'model_updates': 0, 'views_attempted': len(records)})
    print(f'completed trial: {len(records)} views in {time.monotonic()-started:.3f} seconds')


if __name__ == '__main__':
    main()
