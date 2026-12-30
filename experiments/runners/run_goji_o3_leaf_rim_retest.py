"""Repeat the workbook O3 evaluation with a fixed, local fruit-rim repair."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_o3_workbook_split as baseline
from stereo_goji import natural_goji_leaf_rim_repair as repair

BASE = baseline.BASE
OUT = baseline.prior.PARENT / '2026-11-11_run192_o3_boundary_repair'
REFERENCE = baseline.OUT / 'predictions/receipt.json'
DEVELOPMENT = OUT / 'development_local/receipt.json'


def files():
    return [Path(__file__).resolve(), Path(repair.__file__).resolve(), REFERENCE,
            baseline.OUT / 'view_results.csv', baseline.OUT / 'assignments.csv',
            DEVELOPMENT, OUT / 'development_review.tsv', OUT / 'contract.md']


def review_table(path):
    return {row['view']: row for row in baseline.prior.table(path)}


def verify_development():
    previous = {row['view']: row for row in baseline.csv_rows(baseline.OUT / 'view_results.csv')}
    report = BASE.read_json(DEVELOPMENT)
    for ref in report['bindings']:
        baseline.check(ref)
    dev = {row['view']: row for row in report['rows']}
    assert len(dev) == 78 and all(previous[key]['evaluation_group'] == 'train' for key in dev)
    decisions = review_table(OUT / 'development_review.tsv')
    assert set(decisions) == {key for key, row in dev.items() if row['changed_pixels']}
    recovered, regressions = [], []
    for key, judgment in decisions.items():
        mask = dev[key]['mask']
        baseline.check(mask)
        old = previous[key]
        if old['review_status'] == 'recognized' and judgment['status'] != 'recognized':
            regressions.append(key)
        if old['review_status'] != 'recognized' and judgment['status'] == 'recognized':
            recovered.append(key)
        if judgment['status'] == 'recognized':
            spec = dict(view=key, validity='valid', recognition_status='recognized',
                        mask_path=mask['path'], mask_sha256=mask['sha256'])
            assert baseline.readout.read_line(spec)['status'] == 'drawn', key
    assert len(recovered) >= 2 and not regressions
    return dev, decisions


def comparison(folder, cases):
    for start in range(0, len(cases), 6):
        canvas = Image.new('RGB', (1380, 900), '#edf1f5')
        draw = ImageDraw.Draw(canvas)
        for i, (key, rgb, old, new, box) in enumerate(cases[start:start+6]):
            x, y = (i % 3)*460, (i // 3)*450
            draw.text((x+10,y+6), key, fill='black')
            for j, mask in enumerate((old, new)):
                over = rgb.copy()
                over[mask & ~ndimage.binary_erosion(mask)] = (0,255,255) if j else (255,192,0)
                BASE.place(canvas, over, x+j*230, y+28, 230, 405, box)
        canvas.save(folder / f'comparison_{start//6+1:02d}.png')


@torch.no_grad()
def predict():
    dev, _ = verify_development()
    entry = baseline.prior.load_entry()
    items = baseline.collect(entry)
    old = {row['key']: row for row in BASE.read_json(REFERENCE)['rows']}
    assert set(old) == {row['key'] for row, _ in items}
    frozen = [baseline.prior.ref(path) for path in files()]
    BASE.write_new(OUT / 'frozen.json', {'bindings': frozen, 'eligible': len(items), 'threshold': .8})
    folder = OUT / 'predictions'
    folder.mkdir()
    generator, sha, *_ = baseline.prior.severe.replay.load_frozen_weak_generator(ROOT / 'stereo_goji/visible_mask.py')
    assert sha == BASE.read_json(baseline.prior.severe.OUT / 'predictions/receipt.json')['generator_sha256']
    aspect = BASE.read_json(entry.RUN113 / 'predictions/receipt.json')['aspect']
    predictor = baseline.prior.severe.clear.inference.Predictor()
    assert predictor.device.type == 'mps'
    start, count = time.monotonic(), 0

    def track(*_):
        nonlocal count
        count += 1
        if count > 500 or time.monotonic() - start > 180:
            raise RuntimeError('formal retest budget exhausted')

    predictor.association.register_forward_hook(track)
    predictor.leaf.register_forward_hook(track)
    items.sort(key=lambda item: (item[0]['evaluation_group'] != 'train', item[0]['key']))
    outputs, cases = [], []
    for row, rec in items:
        if time.monotonic() - start > 180:
            raise TimeoutError('formal retest wall limit exceeded')
        key = row['key']
        rgb, raw, box, route = baseline.prior.prepare(row, rec, generator)
        roi = np.asarray(box) + (10, 10, -10, -10)
        _, _, current, _ = entry.composed(predictor, rgb, raw, roi, aspect)
        current = np.asarray(current, dtype=bool)
        assert baseline.matches(old[key], rgb, current), key
        assert old[key]['source_sha256'] == row['source_sha256'], key
        proposed, action = repair.repair_leaf_rim(rgb, current, roi)
        changed = int(np.count_nonzero(current != proposed))
        assert not (current & ~proposed).any(), key
        closed = bool(ndimage.label(proposed)[1] == 1 and np.array_equal(proposed, ndimage.binary_fill_holes(proposed)))
        if key in dev:
            assert changed == dev[key]['changed_pixels'], key
            if changed:
                expected = dev[key]['mask']
                assert np.array_equal(proposed, BASE.open_bound(ROOT / expected['path'], expected['sha256'], 'L') > 0), key
        mask = old[key]['mask']
        if changed:
            assert closed, key
            path = folder / f'{key}.png'
            Image.fromarray(proposed.astype(np.uint8) * 255).save(path)
            mask = baseline.prior.ref(path)
            if key not in dev:
                cases.append((key, rgb, current, proposed, box))
        result = dict(key=key, group=row['evaluation_group'], changed_pixels=changed, closed=closed,
                      rgb=old[key]['rgb'], mask=mask, action=action, route=route)
        BASE.write_new(folder / f'{key}.json', result)
        outputs.append(result)
        print(key, changed, count, flush=True)
    BASE.write_new(folder / 'receipt.json', dict(rows=outputs, forwards=count, seconds=time.monotonic()-start))
    comparison(OUT, cases)


def summarize():
    frozen = BASE.read_json(OUT / 'frozen.json')
    for ref in frozen['bindings']:
        baseline.check(ref)
    assert (OUT / 'predict_stderr.log').stat().st_size == 0
    receipt = BASE.read_json(OUT / 'predictions/receipt.json')
    outputs = {row['key']: row for row in receipt['rows']}
    assert len(outputs) == len(receipt['rows']) == 100 and receipt['forwards'] <= 500 and receipt['seconds'] <= 180
    dev, decisions = verify_development()
    check_path = OUT / 'held_out_review.tsv'
    new = review_table(check_path)
    assert set(new) == {key for key, row in outputs.items() if row['changed_pixels'] and key not in dev}
    decisions.update(new)
    rows, gains, losses = [], [], []
    geometry = OUT / 'length_overlays'
    geometry.mkdir()
    for source in baseline.csv_rows(baseline.OUT / 'view_results.csv'):
        key = source['view']
        pred = outputs[key]
        assert source['evaluation_group'] == pred['group']
        for ref in (pred['rgb'], pred['mask']):
            baseline.check(ref)
        row = dict(source, baseline_status=source['review_status'], baseline_geometry=source['geometry_status'],
                   changed_pixels=pred['changed_pixels'], mask_path=pred['mask']['path'])
        if key in decisions:
            judgment = decisions[key]
            assert judgment['status'] in baseline.readout.RECOGNITION and judgment['reason']
            row.update(review_status=judgment['status'], reason=judgment['reason'], review_source='paired_visual_review',
                       geometry_status='not_requested', length_px=None, endpoints_xy=None, line_overlay='')
            if judgment['status'] == 'recognized':
                assert pred['closed'], key
                spec = dict(view=key, validity='valid', recognition_status='recognized',
                            mask_path=pred['mask']['path'], mask_sha256=pred['mask']['sha256'],
                            image_path=pred['rgb']['path'], image_sha256=pred['rgb']['sha256'])
                line = baseline.readout.read_line(spec)
                row.update(geometry_status=line['status'], length_px=line['length_px'], endpoints_xy=line['endpoints_xy'])
                if line['status'] == 'drawn':
                    overlay = geometry / f'{key}.png'
                    baseline.readout.draw_line(spec, line, overlay)
                    row['line_overlay'] = str(overlay.relative_to(ROOT))
        assert bool(row['line_overlay']) == (row['geometry_status'] == 'drawn')
        if row['geometry_status'] != row['baseline_geometry']:
            (gains if row['geometry_status'] == 'drawn' else losses).append(key)
        rows.append(row)
    grouped = defaultdict(Counter)
    for row in rows:
        count = grouped[row['evaluation_group']]
        count.update(total=1, baseline=row['baseline_geometry']=='drawn', repaired=row['geometry_status']=='drawn')
    assert {k:v['total'] for k,v in grouped.items()} == baseline.ROLE_COUNTS
    baseline.save_csv(OUT / 'view_results.csv', rows)
    total = sum(row['geometry_status']=='drawn' for row in rows)
    BASE.write_new(OUT / 'summary.json', dict(groups=grouped, total=100, repaired=total, threshold=.8,
                   meets_threshold=total>=80, gains=gains, losses=losses, forwards=receipt['forwards'],
                   review_binding=baseline.prior.ref(check_path), result_binding=baseline.prior.ref(OUT/'view_results.csv')))
    print(dict(grouped), total, 'gains:', gains, 'losses:', losses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('predict','summarize'))
    if parser.parse_args().mode == 'predict':
        predict()
    else:
        summarize()
