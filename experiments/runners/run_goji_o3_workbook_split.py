"""Re-run the same O3 entry on all workbook-assigned views, with fruit-level roles."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_o3_all_views as prior
from experiments.runners import run_natural_goji_visual_length_readout as readout

OUT = prior.PARENT / '2026-11-11_run191_o3_workbook_split'
SOURCE = prior.ROSTER.with_name('o3_views.tsv')
SPLIT = ROOT / 'data/splits/draft5_contour_endpoint_v1/split_assignments.csv'
ANNOTATIONS = prior.SUPPLEMENT / 'source_candidates.json'
BASE = prior.BASE
ROLE_COUNTS = {'train': 78, 'validation': 12, 'test': 10}
MAX_FORWARDS = 500
MAX_SECONDS = 180


def check(ref):
    assert BASE.digest(ROOT / ref['path']) == ref['sha256'], ref['path']


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(entry):
    receipt = SOURCE.with_name('receipt.txt')
    for digest, path in (line.split(maxsplit=1) for line in receipt.read_text().splitlines()[2:5]):
        check({'path': path, 'sha256': digest})
    raw_rows = prior.table(SOURCE)
    split = {row['fruit_id']: row for row in csv_rows(SPLIT) if row['workbook_occlusion_grade'] == 'O3'}
    assert len(raw_rows) == 100 and len(split) == 50
    assert len({(row['fruit_id'], row['view']) for row in raw_rows}) == 100
    assert {row['fruit_id'] for row in raw_rows} == set(split)
    assert {row['fruit_id'] for row in raw_rows if row['role'] == 'unassigned'} == {'191', '492', '500'}
    annotation_receipt = BASE.read_json(prior.SUPPLEMENT / 'enrollment.json')
    assert BASE.digest(ANNOTATIONS) == annotation_receipt['candidate_sha256']
    records = {row['view']: row for row in BASE.read_json(ANNOTATIONS)['rows']}
    records.update((key, rec) for key, rec, _ in prior.severe.records())
    for role in ('validation', 'test'):
        records.update((key, rec) for key, rec, _ in entry.run118.records(role))

    results = []
    for row in raw_rows:
        fruit, side, role = row['fruit_id'], row['view'], row['role']
        key = f'{fruit}_{side}'
        assigned = split[fruit]
        assert assigned['original_split'] == role and row['workbook_grade'] == 'O3'
        assert assigned[f'{side}_image_sha256'] == row['source_sha256']
        assert assigned[f'{side}_image_path'] == row['source_path']
        for stem in ('source', 'mask'):
            check({'path': row[f'{stem}_path'], 'sha256': row[f'{stem}_sha256']})
        rec = records[key]
        assert rec['source_image_sha256'] == row['source_sha256']
        assert rec['source_image_path'] == row['source_path'] and rec['split'] == role
        results.append((dict(row, key=key, evaluation_group='validation' if role == 'unassigned' else role), rec))
    assert Counter(row['evaluation_group'] for row, _ in results) == ROLE_COUNTS
    return results


def matches(row, rgb, mask):
    ref_rgb = BASE.open_bound(ROOT / row['rgb']['path'], row['rgb']['sha256'], 'RGB')
    ref_mask = BASE.open_bound(ROOT / row['mask']['path'], row['mask']['sha256'], 'L')
    return np.array_equal(rgb, ref_rgb) and np.array_equal(mask, ref_mask > 0)


@torch.no_grad()
def predict():
    entry = prior.load_entry()
    items = collect(entry)
    source_prediction_path = prior.OUT / 'predictions/receipt.json'
    old = {row['key']: row for row in BASE.read_json(source_prediction_path)['rows']}
    assert len(old) == 87 and set(old) <= {row['key'] for row, _ in items}
    inputs = [row for row, _ in items]
    save_csv(OUT / 'assignments.csv', inputs)
    BASE.write_new(OUT / 'enrollment.json', {
        'rows': inputs,
        'bindings': [prior.ref(path) for path in (Path(__file__).resolve(), Path(prior.__file__),
                     OUT / 'contract.md', OUT / 'assignments.csv', SOURCE, SPLIT, ANNOTATIONS,
                     prior.RECOVERY, source_prediction_path, prior.OUT / 'view_results.csv')],
    })
    output = OUT / 'predictions'
    output.mkdir()
    generator, gen_sha, *_ = prior.severe.replay.load_frozen_weak_generator(ROOT / 'stereo_goji/visible_mask.py')
    assert gen_sha == BASE.read_json(prior.severe.OUT / 'predictions/receipt.json')['generator_sha256']
    aspect = BASE.read_json(entry.RUN113 / 'predictions/receipt.json')['aspect']
    predictor = prior.severe.clear.inference.Predictor()
    assert predictor.device.type == 'mps'
    start, count = time.monotonic(), 0

    def track(*_):
        nonlocal count
        count += 1
        if count > MAX_FORWARDS or time.monotonic() - start > MAX_SECONDS:
            raise RuntimeError('inference exceeded budget')

    predictor.leaf.register_forward_hook(track)
    predictor.association.register_forward_hook(track)
    control_order = {key: i for i, key in enumerate(entry.VIEWS)}
    items.sort(key=lambda item: control_order.get(item[0]['key'], len(control_order)))
    results, review = [], []
    for row, rec in items:
        if time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError('inference exceeded wall time')
        key = row['key']
        rgb, raw, box, route = prior.prepare(row, rec, generator)
        roi = np.asarray(box, dtype=np.int32) + (10, 10, -10, -10)
        visible, baseline, mask, action = entry.composed(predictor, rgb, raw, roi, aspect)
        mask = np.asarray(mask, dtype=bool)
        assert rgb.shape[:2] == raw.shape == mask.shape == visible.shape == baseline.shape, key
        closed = bool(ndimage.label(mask)[1] == 1 and np.array_equal(mask, ndimage.binary_fill_holes(mask)))
        same = key in old and matches(old[key], rgb, mask)
        if key in control_order and (not same or not closed):
            raise RuntimeError(f'verified control differs: {key}')
        rgb_path, mask_path = output / f'{key}_rgb.png', output / f'{key}_mask.png'
        Image.fromarray(rgb).save(rgb_path)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        action.pop('_run118_composed_mask')
        result = dict(key=key, role=row['role'], evaluation_group=row['evaluation_group'], closed=closed,
                      identical_prior=same, source_sha256=row['source_sha256'], weak_sha256=row['mask_sha256'],
                      rgb=prior.ref(rgb_path), mask=prior.ref(mask_path), route=route, action=action)
        BASE.write_new(output / f'{key}.json', result)
        results.append(result)
        if not same:
            review.append((key, rgb, mask, box))
        print(key, f'closed={closed}', f'identical_prior={same}', f'forwards={count}', flush=True)
    assert time.monotonic() - start <= MAX_SECONDS
    BASE.write_new(output / 'receipt.json', dict(rows=results, forwards=count, seconds=time.monotonic() - start))
    prior.render(OUT, review)


def summarize():
    enrolled = BASE.read_json(OUT / 'enrollment.json')
    for ref in enrolled['bindings']:
        check(ref)
    receipt = BASE.read_json(OUT / 'predictions/receipt.json')
    assert receipt['forwards'] <= MAX_FORWARDS and receipt['seconds'] <= MAX_SECONDS
    assert (OUT / 'stderr.log').stat().st_size == 0
    predictions = {row['key']: row for row in receipt['rows']}
    assert len(predictions) == len(receipt['rows']) == 100
    assert set(predictions) == {row['key'] for row in enrolled['rows']}
    old = {row['view']: row for row in csv_rows(prior.OUT / 'view_results.csv')}
    old_predictions = {row['key']: row for row in BASE.read_json(prior.OUT / 'predictions/receipt.json')['rows']}
    new_path = OUT / 'visual_review.tsv'
    new = {row['view']: row for row in prior.table(new_path)}
    assert set(new) == {key for key, row in predictions.items() if not row['identical_prior']}

    geometry_folder = OUT / 'length_overlays'
    geometry_folder.mkdir()
    results = []
    for row in enrolled['rows']:
        key = row['key']
        pred = predictions[key]
        assert row['source_sha256'] == pred['source_sha256'] and row['mask_sha256'] == pred['weak_sha256']
        for ref in (pred['rgb'], pred['mask']):
            check(ref)
        if pred['identical_prior']:
            assert old_predictions[key]['source_sha256'] == pred['source_sha256']
            assert matches(old_predictions[key], BASE.open_bound(ROOT / pred['rgb']['path'], pred['rgb']['sha256'], 'RGB'),
                           BASE.open_bound(ROOT / pred['mask']['path'], pred['mask']['sha256'], 'L') > 0)
            status, reason, basis = old[key]['review_status'], old[key]['reason'], 'identical_prior'
        else:
            status, reason, basis = new[key]['status'], new[key]['reason'], 'new_visual_review'
        assert status in readout.RECOGNITION and reason
        result = dict(view=key, fruit_id=row['fruit_id'], workbook_grade='O3', evaluation_group=row['evaluation_group'],
                      original_role=row['role'], source_path=row['source_path'], review_status=status, review_source=basis,
                      reason=reason, geometry_status='not_requested', length_px=None, endpoints_xy=None, line_overlay='',
                      rgb_path=pred['rgb']['path'], mask_path=pred['mask']['path'])
        if status == 'recognized':
            assert pred['closed'], key
            spec = dict(view=key, validity='valid', recognition_status=status,
                        mask_path=pred['mask']['path'], mask_sha256=pred['mask']['sha256'],
                        image_path=pred['rgb']['path'], image_sha256=pred['rgb']['sha256'])
            line = readout.read_line(spec)
            result.update(geometry_status=line['status'], length_px=line['length_px'], endpoints_xy=line['endpoints_xy'])
            if line['status'] == 'drawn':
                (x0, y0), (x1, y1) = line['endpoints_xy']
                assert math.isclose(math.hypot(x1 - x0, y1 - y0), line['length_px'], abs_tol=1e-12)
                overlay = geometry_folder / f'{key}.png'
                readout.draw_line(spec, line, overlay)
                result['line_overlay'] = str(overlay.relative_to(ROOT))
        results.append(result)

    def metrics(rows):
        by_fruit = defaultdict(list)
        for row in rows:
            by_fruit[row['fruit_id']].append(row['geometry_status'] == 'drawn')
        assert all(len(values) == 2 for values in by_fruit.values())
        measurable = sum(sum(values) for values in by_fruit.values())
        return dict(views=len(rows), measurable=measurable, fraction=measurable / len(rows),
                    fruits=len(by_fruit), fruits_any=sum(any(v) for v in by_fruit.values()),
                    fruits_both=sum(all(v) for v in by_fruit.values()))

    assert Counter(row['evaluation_group'] for row in results) == ROLE_COUNTS
    by_group = {group: metrics([r for r in results if r['evaluation_group'] == group]) for group in ROLE_COUNTS}
    overall = metrics(results)
    assert len(list(geometry_folder.glob('*.png'))) == overall['measurable']
    save_csv(OUT / 'view_results.csv', results)
    BASE.write_new(OUT / 'summary.json', dict(
        groups=by_group, overall=overall, threshold=0.8, passed=overall['fraction'] >= 0.8,
        identical_prior=sum(row['identical_prior'] for row in predictions.values()),
        prediction_forwards=receipt['forwards'], prediction_seconds=receipt['seconds'],
        bindings=[prior.ref(path) for path in (OUT / 'enrollment.json', OUT / 'predictions/receipt.json',
                  OUT / 'view_results.csv', new_path)],
    ))
    print(by_group, overall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('predict', 'summarize'))
    args = parser.parse_args()
    if args.mode == 'predict':
        predict()
    else:
        summarize()
