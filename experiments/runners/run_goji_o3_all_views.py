"""Run the verified severe-occlusion entry on every eligible workbook view."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_natural_goji_severe_development as severe
from stereo_goji.draft5_application_test_rgb import prepare_application_test_rgb

PARENT = severe.OUT.parent
OUT = PARENT / '2026-11-11_run190_o3_all_views'
ROSTER = PARENT / '2026-11-09_run132_o3_workbook_roster/status_after_source_screen.tsv'
PREFLIGHT = PARENT / '2026-11-09_run130_o3_composed_acceptance_preflight'
RECOVERY = PARENT / '2026-11-09_run130_recovery01_saved_output_audit/continuation_receipt.json'
HISTORICAL = PARENT / '2026-11-09_run128_o3_bridge_repair_matrix'
SUPPLEMENT = PARENT / '2026-11-09_run133_o3_workbook_supplemental_validation/source_screen'
BASE = severe.base
MAX_FORWARDS = 435
MAX_SECONDS = 180


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def ref(path):
    return {'path': str(path.relative_to(ROOT)), 'sha256': BASE.digest(path)}


def load_entry():
    receipt = BASE.read_json(RECOVERY)
    assert receipt['status'] == 'saved_output_audit_passed' and receipt['views'] == 10
    assert receipt['all_saved_outputs_pixel_identical_to_run128']
    driver = PREFLIGHT / 'run.py'
    ledger = PREFLIGHT / 'frozen.sha256'
    assert BASE.digest(driver) == receipt['run130_bindings']['runner_sha256']
    assert BASE.digest(ledger) == receipt['run130_bindings']['frozen_ledger_sha256']
    for line in ledger.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert BASE.digest(ROOT / name.strip()) == digest, name
    spec = importlib.util.spec_from_file_location('goji_verified_o3_entry', driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def roster(entry):
    screened = {row['view']: row for row in table(OUT / 'test_source_screen.tsv')}
    rows = table(ROSTER)
    assert len(rows) == 100
    keys = {f"{row['fruit_id']}_{row['view']}" for row in rows}
    assert len(keys) == 100
    assert set(screened) == {f"{row['fruit_id']}_{row['view']}" for row in rows if row['role'] == 'test'}
    annotations = BASE.read_json(SUPPLEMENT / 'source_candidates.json')
    enrollment = BASE.read_json(SUPPLEMENT / 'enrollment.json')
    assert BASE.digest(SUPPLEMENT / 'source_candidates.json') == enrollment['candidate_sha256']
    assert BASE.digest(SUPPLEMENT / 'classification.tsv') == enrollment['classification_sha256']
    supplemental = {row['view']: row for row in annotations['rows']}
    records = {key: rec for key, rec, _ in severe.records()}
    for role in ('validation', 'test'):
        records.update((key, rec) for key, rec, _ in entry.run118.records(role))
    for row in rows:
        key = f"{row['fruit_id']}_{row['view']}"
        row['key'] = key
        if row['role'] == 'test':
            row['source_category'] = screened[key]['category']
            row['source_screen_reason'] = screened[key]['reason']
        for stem in ('source', 'mask'):
            assert BASE.digest(ROOT / row[f'{stem}_path']) == row[f'{stem}_sha256'], (key, stem)
        if row['source_category'] == 'severe':
            rec = supplemental[key] if row['role'] == 'unassigned' else records[key]
            assert rec['split'] == row['role']
            assert rec['source_image_path'] == row['source_path']
            assert rec['source_image_sha256'] == row['source_sha256']
            yield row, rec
        else:
            yield row, None


def prepare(row, rec, generator):
    original = BASE.open_bound(ROOT / row['source_path'], row['source_sha256'], 'RGB')
    if row['role'] == 'unassigned':
        annotation = {**rec, 'review_status': 'automatic_rgb_supported'}
        prepared = prepare_application_test_rgb(original, annotation, source_image_sha256=row['source_sha256'])
        rgb, rec = prepared.ready_rgb, prepared.metadata
    else:
        sha = rec.get('ready_rgb_sha256') or rec['ready_rgb_file_sha256']
        rgb = BASE.open_bound(ROOT / rec['ready_rgb_path'], sha, 'RGB')
    meta = rec['preprocessing']
    weak = BASE.open_bound(ROOT / row['mask_path'], row['mask_sha256'], 'L')
    weak, route = severe.replay.refresh_source_mask(
        original, weak, meta['candidate_bbox_xyxy_exclusive'], generator,
    )
    raw = BASE.crop_mask(weak, meta) > 0
    box = BASE.bounds(rec)
    return rgb, raw, box, route


def render(folder, items):
    font = ImageFont.truetype(severe.replay.FONT, 18)
    for start in range(0, len(items), 6):
        page = Image.new('RGB', (1200, 940), '#eaf0f4')
        draw = ImageDraw.Draw(page)
        for i, (key, rgb, mask, box) in enumerate(items[start:start + 6]):
            x, y = i % 3 * 400, i // 3 * 470
            draw.text((x + 10, y + 8), key, font=font, fill='#203a4b')
            over = rgb.copy()
            over[mask & ~ndimage.binary_erosion(mask)] = (20, 244, 255)
            for j, data in enumerate((rgb, over, mask.astype(np.uint8) * 255)):
                BASE.place(page, data, x + j * 133, y + 40, 133, 405, box)
        page.save(folder / f'review_{start // 6 + 1:02d}.png')


@torch.no_grad()
def main():
    entry = load_entry()
    inputs = list(roster(entry))
    material = [(row, rec) for row, rec in inputs if rec is not None]
    assert len(material) == 87
    old = {row['view']: row for row in BASE.read_json(HISTORICAL / 'predictions/receipt.json')['rows']}
    assert set(old) == {row['key'] for row, _ in material if row['role'] == 'train'}
    output = OUT / 'predictions'
    output.mkdir()
    BASE.write_new(OUT / 'enrollment.json', {
        'binding': [ref(path) for path in (Path(__file__).resolve(), ROSTER, OUT / 'contract.md',
                                            OUT / 'test_source_screen.tsv', RECOVERY,
                                            HISTORICAL / 'predictions/receipt.json')],
        'rows': [row for row, _ in inputs],
    })
    predictor = severe.clear.inference.Predictor()
    assert predictor.device.type == 'mps'
    generator, gen_sha, *_ = severe.replay.load_frozen_weak_generator(ROOT / 'stereo_goji/visible_mask.py')
    assert gen_sha == BASE.read_json(severe.OUT / 'predictions/receipt.json')['generator_sha256']
    aspect = BASE.read_json(entry.RUN113 / 'predictions/receipt.json')['aspect']
    count = 0
    start = time.monotonic()

    def track(*_):
        nonlocal count
        count += 1
        if count > MAX_FORWARDS or time.monotonic() - start > MAX_SECONDS:
            raise RuntimeError('inference exceeded authorized budget')

    predictor.leaf.register_forward_hook(track)
    predictor.association.register_forward_hook(track)
    order = {key: i for i, key in enumerate(entry.VIEWS)}
    material.sort(key=lambda item: order.get(item[0]['key'], len(order)))
    rows, review = [], []
    for row, rec in material:
        if time.monotonic() - start > MAX_SECONDS:
            raise TimeoutError('inference exceeded authorized wall time')
        key = row['key']
        rgb, raw, box, route = prepare(row, rec, generator)
        roi = np.asarray(box, dtype=np.int32) + (10, 10, -10, -10)
        visible, baseline, mask, action = entry.composed(predictor, rgb, raw, roi, aspect)
        mask = np.asarray(mask, dtype=bool)
        assert rgb.shape[:2] == raw.shape == mask.shape == visible.shape == baseline.shape, key
        closed = bool(ndimage.label(mask)[1] == 1 and np.array_equal(mask, ndimage.binary_fill_holes(mask)))
        same = None
        if key in old:
            expected = old[key]['mask']
            same = bool(np.array_equal(mask, BASE.open_bound(ROOT / expected['path'], expected['sha256'], 'L') > 0))
        if key in order and (not same or not closed):
            raise RuntimeError(f'verified production control differs: {key}')
        rgb_path, mask_path = output / f'{key}_rgb.png', output / f'{key}_mask.png'
        Image.fromarray(rgb).save(rgb_path)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        action.pop('_run118_composed_mask')
        result = dict(key=key, role=row['role'], closed=closed, same_historical=same,
                      source_sha256=row['source_sha256'], weak_sha256=row['mask_sha256'],
                      rgb=ref(rgb_path), mask=ref(mask_path), input_route=route, action=action)
        rows.append(result)
        BASE.write_new(output / f'{key}.json', result)
        if not same:
            review.append((key, rgb, mask, box))
        print(key, f'closed={closed}', f'same_historical={same}', f'forwards={count}', flush=True)
    assert time.monotonic() - start <= MAX_SECONDS
    BASE.write_new(output / 'receipt.json', dict(rows=rows, forwards=count, seconds=time.monotonic() - start))
    render(OUT, review)


if __name__ == '__main__':
    main()
