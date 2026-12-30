#!/usr/bin/env python3
"""Run bounded contour estimation on the four fixed training views."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners.run_draft5_occlusion_pair_preflight_20261108 import load_bound_view_records, load_pixels
from stereo_goji.draft5_automatic_contour import complete_fruit_contour
from stereo_goji.draft5_internal_chord import longest_internal_chord_optimized, supercover_pixels

RESULTS = ROOT / 'experiments/results/draft5_contour_endpoint_v1'
OUTPUT = RESULTS / '2026-11-08_run16_auto_contour_completion'
BASELINE = RESULTS / '2026-11-08_run10_chord_optimized/summary.json'
SOURCES = (
    'docs/experiment_plans/draft5_contour_endpoint_v1/automatic_rolling_disk_development.md',
    'stereo_goji/draft5_automatic_contour.py',
    'stereo_goji/draft5_internal_chord.py',
    'tests/test_draft5_automatic_contour.py',
    'experiments/runners/run_draft5_occlusion_pair_preflight_20261108.py',
    'experiments/runners/run_draft5_automatic_contour.py',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def panels(rgb, mask, estimate, chord):
    observed = np.repeat(mask[:, :, None], 3, axis=2)
    annotated = np.repeat((estimate.silhouette.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
    annotated[estimate.added] = (246, 160, 55)
    annotated[estimate.excluded] = (98, 143, 223)
    readout = Image.fromarray(estimate.silhouette.astype(np.uint8) * 255).convert('RGB')
    if chord is not None:
        draw = ImageDraw.Draw(readout)
        draw.line([chord.start_xy, chord.end_xy], fill=(235, 71, 79), width=2)
        for x, y in (chord.start_xy, chord.end_xy):
            draw.ellipse((x-3, y-3, x+3, y+3), fill=(70, 210, 181))
    return [Image.fromarray(rgb), Image.fromarray(observed), Image.fromarray(annotated), readout]


def main():
    started = time.monotonic()
    OUTPUT.mkdir(exist_ok=False)
    for source in SOURCES:
        copy = OUTPUT / 'source_snapshot' / source
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, copy)
    _, rows = load_bound_view_records()
    assert len(rows) == 4 and all(row['split'] == 'train' for row in rows)
    previous = {row['sha256']: row for row in json.loads(BASELINE.read_text())['results']}
    sheet = Image.new('RGB', (1064, 1160), '#f7f8fa')
    labels = ImageDraw.Draw(sheet)
    labels.text((10, 8), 'Orange: filled pixels     Blue: excluded fragments     Red: exact internal line', fill='#283344')
    records = []
    for i, row in enumerate(rows):
        rgb, mask = load_pixels(row)
        name = f"{row['fruit_id']:03d}_{row['view']}"
        case = {'view': name, 'split': row['split'], 'input_rgb': row['ready_rgb_path'],
                'input_rgb_sha256': row['ready_rgb_sha256'], 'input_mask': row['ready_weak_target_path'],
                'input_mask_sha256': row['ready_weak_target_sha256']}
        case_dir = OUTPUT / name
        case_dir.mkdir()
        try:
            estimate = complete_fruit_contour(mask)
        except ValueError as exc:
            case['contour_rejection'] = str(exc)
            records.append(case)
            continue
        assert np.all(estimate.silhouette[estimate.observed_body])
        Image.fromarray(estimate.silhouette.astype(np.uint8) * 255).save(case_dir / 'completed_mask.png')
        Image.fromarray(estimate.added.astype(np.uint8) * 255).save(case_dir / 'added_pixels.png')
        Image.fromarray(estimate.excluded.astype(np.uint8) * 255).save(case_dir / 'excluded_fragments.png')
        case.update(radius_px=estimate.radius_px, added_pixels=int(estimate.added.sum()),
                    excluded_pixels=int(estimate.excluded.sum()))
        baseline = previous.get(case['input_mask_sha256'])
        if baseline and baseline['valid'] and baseline['optimality_proven']:
            case['visible_mask_longest_line_px'] = baseline['length_px']
        outcome = longest_internal_chord_optimized(estimate.silhouette, time_limit_seconds=15)
        case['chord'] = asdict(outcome)
        chord = outcome.chord if outcome.optimality_proven and outcome.chord.valid else None
        if chord is not None:
            assert all(estimate.silhouette[y, x] for x, y in supercover_pixels(chord.start_xy, chord.end_xy))
            case['completed_mask_longest_line_px'] = chord.length_px
        titles = (f'{name} | Source RGB', 'Existing mask', 'Automatic completion',
                  f'Exact internal line: {chord.length_px:.2f} px' if chord else 'Internal line unavailable')
        y = 31 + 280 * i
        for j, (title, image) in enumerate(zip(titles, panels(rgb, mask, estimate, chord))):
            x = 10 + 264 * j
            labels.text((x, y), title, fill='#283344')
            sheet.paste(image, (x, y+16))
        records.append(case)
        write_json(OUTPUT / 'progress.json', records)
        if time.monotonic() - started > 90:
            raise TimeoutError('automatic contour preflight exceeded budget')
    sheet.save(OUTPUT / 'automatic_contours.png')
    summary = {'status': 'automatic_contour_development_completed', 'views': records,
               'baseline_summary_sha256': digest(BASELINE), 'coordinate_grid': '256x256 ready image pixels',
               'elapsed_seconds': time.monotonic() - started, 'model_updates': 0}
    write_json(OUTPUT / 'summary.json', summary)
    print(summary['status'], len(records))


if __name__ == '__main__':
    main()
