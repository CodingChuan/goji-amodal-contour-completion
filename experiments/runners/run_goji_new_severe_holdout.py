"""Evaluate a source-bound batch with the fixed severe-occlusion workflow."""
from argparse import ArgumentParser
import csv
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import build_draft5_application_test_candidates as candidates
from experiments.runners import run_goji_natural_unified_evaluation as evaluation
from experiments.runners import run_goji_o3_pipeline_ablation as severe
from stereo_goji.draft5_application_test_rgb import prepare_application_test_rgb

BASE, WORKBOOK = evaluation.BASE, evaluation.WORKBOOK
OUT = evaluation.PARENT / '2026-11-11_run201_new_severe_views'
INTAKE = ROOT / 'data/raw/goji_severe_holdout_20261111/intake.json'
ROSTER = [str(i) for i in range(501, 521)]


def read(path):
    return BASE.read_json(path)


def load(ref, mode):
    return BASE.open_bound(ROOT / ref['path'], ref['sha256'], mode)


def save_png(data, path):
    with path.open('xb') as file:
        Image.fromarray(data).save(file, format='PNG')
    return WORKBOOK.prior.ref(path)


def frozen_generator():
    module = WORKBOOK.prior.severe
    generator, sha, *_ = module.replay.load_frozen_weak_generator(ROOT / 'stereo_goji/visible_mask.py')
    assert sha == read(module.OUT / 'predictions/receipt.json')['generator_sha256']
    return generator


def prep():
    original = read(INTAKE)['rows']
    assert [row['view'] for row in original] == ROSTER
    prepared = OUT / 'registered'
    prepared.mkdir()
    generator = frozen_generator()
    outputs = []
    for row in original:
        key = row['view']
        rgb = load(row, 'RGB')
        annotation = candidates.propose_view_candidate(rgb, dict(
            fruit_id=int(key), view=key, split='new_evaluation', review_token=key,
            source_image_path=row['path'], source_image_sha256=row['sha256'],
        ))
        print(key, annotation['bbox_xyxy_exclusive'], annotation['failure_reason'], flush=True)
        record = dict(view=key, source=row, annotation=annotation)
        if annotation['bbox_xyxy_exclusive'] is not None:
            annotation['review_status'] = 'automatic_rgb_supported'
            ready = prepare_application_test_rgb(rgb, annotation, source_image_sha256=row['sha256'])
            meta = ready.metadata['preprocessing']
            weak = generator(Image.fromarray(rgb), box=meta['candidate_bbox_xyxy_exclusive'])
            mask = BASE.crop_mask(weak, meta)
            box = np.array(BASE.bounds(ready.metadata))
            record.update(rgb=save_png(ready.ready_rgb, prepared / f'{key}_rgb.png'),
                          weak=save_png(mask.astype(np.uint8) * 255, prepared / f'{key}_weak.png'),
                          metadata=ready.metadata, roi=(box + (10, 10, -10, -10)).tolist(),
                          preview_box=box.tolist(), weak_pixels=int(mask.sum()))
        outputs.append(record)
    refs = [INTAKE, OUT / 'contract.md', Path(__file__),
            Path(candidates.__file__), ROOT / 'stereo_goji/draft5_application_test_rgb.py',
            ROOT / 'stereo_goji/visible_mask.py']
    BASE.write_new(OUT / 'enrollment.json', dict(rows=outputs,
                    bindings=[WORKBOOK.prior.ref(path) for path in refs]))
    for page, start in enumerate(range(0, len(outputs), 10), 1):
        sheet = Image.new('RGB', (1200, 488), '#f0f3f5')
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(outputs[start:start+10]):
            x, y = 240 * (index % 5), 244 * (index // 5)
            draw.text((x+7, y+4), record['view'], fill='#243746')
            if 'rgb' in record:
                registered = load(record['rgb'], 'RGB')
                l, t, r, b = record['roi']
                view = Image.fromarray(registered)
                ImageDraw.Draw(view).rectangle((l, t, r, b), outline='#ffff52', width=1)
                sheet.paste(view.resize((224, 224), Image.Resampling.NEAREST), (x+6, y+18))
        sheet.save(OUT / f'registered_{page:02}.jpg', quality=92)


@torch.no_grad()
def predict():
    enrollment = read(OUT / 'enrollment.json')
    for ref in enrollment['bindings']:
        WORKBOOK.check(ref)
    approved = read(OUT / 'source_review.json')
    assert approved['enrollment_sha256'] == BASE.digest(OUT / 'enrollment.json')
    assert [row['view'] for row in enrollment['rows']] == ROSTER == approved['eligible_views']
    assert all(row['weak_pixels'] > 1 for row in enrollment['rows'])
    entry = WORKBOOK.prior.load_entry()
    final = read(evaluation.run_file(195, 'predictions/receipt.json'))
    for ref in final['bindings']:
        WORKBOOK.check(ref)
    expected = {r['view']: r for r in final['rows']}
    model = WORKBOOK.prior.severe.clear.inference.Predictor()
    generator = frozen_generator()
    aspect = read(entry.RUN113 / 'predictions/receipt.json')['aspect']
    historic = {row['key']: (row, rec) for row, rec in WORKBOOK.collect(entry)
                if row['key'] in {'98_right', '97_right'}}
    assert set(historic) == {'98_right', '97_right'}
    start, calls = monotonic(), 0

    def count(*_):
        nonlocal calls
        calls += 1
        if calls > 110 or monotonic() - start > 180:
            raise TimeoutError('fixed new evaluation budget exceeded')

    model.association.register_forward_hook(count)
    model.leaf.register_forward_hook(count)
    for key, (row, rec) in historic.items():
        rgb, weak, box, _ = WORKBOOK.prior.prepare(row, rec, generator)
        result = severe.complete(entry, model, rgb, weak, np.array(box)+(10, 10, -10, -10), aspect)[1]
        assert WORKBOOK.matches(expected[key], rgb, result), key
        print(f'Historical control {key}: pixel-identical', flush=True)
    BASE.write_new(OUT / 'preflight.json', dict(views=list(historic), forwards=calls))
    pred = OUT / 'predictions'
    pred.mkdir()
    queue, rows = [], []
    for row in enrollment['rows']:
        key = row['view']
        rgb = load(row['rgb'], 'RGB')
        weak = load(row['weak'], 'L') > 0
        _, mask, _ = severe.complete(entry, model, rgb, weak, np.array(row['roi']), aspect)
        assert mask.shape == (256, 256)
        ref = save_png(mask.astype(np.uint8) * 255, pred / f'{key}_mask.png')
        closed = severe.closed(mask)
        record = dict(view=key, rgb=row['rgb'], mask=ref, closed=closed,
                      source=row['source'], preview_box=row['preview_box'])
        BASE.write_new(pred / f'{key}.json', record)
        rows.append(record)
        queue.append((key, rgb, mask, row['preview_box']))
        print(key, 'closed=', closed, 'forwards=', calls, flush=True)
    BASE.write_new(OUT / 'predictions.json', dict(rows=rows, forwards=calls, elapsed_s=monotonic()-start,
        bindings=[WORKBOOK.prior.ref(path) for path in (
            OUT / 'enrollment.json', OUT / 'source_review.json', OUT / 'preflight.json',
            evaluation.run_file(195, 'predictions/receipt.json'), Path(severe.__file__),
        )]))
    review = OUT / 'review'
    review.mkdir()
    severe.pages(review, queue)


def score():
    receipt = read(OUT / 'predictions.json')
    for ref in receipt['bindings']:
        WORKBOOK.check(ref)
    rows = receipt['rows']
    assert [row['view'] for row in rows] == ROSTER and receipt['forwards'] <= 110
    review_path = OUT / 'visual_review.tsv'
    with review_path.open(encoding='utf-8', newline='') as file:
        votes = list(csv.DictReader(file, delimiter='\t'))
    assert [row['view'] for row in votes] == ROSTER
    output = OUT / 'length_overlays'
    output.mkdir()
    results = []
    for row, vote in zip(rows, votes):
        key = row['view']
        for field in ('source', 'rgb', 'mask'):
            WORKBOOK.check(row[field])
        status = vote['status']
        assert vote['reason'] and status in ('recognized', 'unrecognized', 'unresolved'), key
        assert status != 'recognized' or row['closed'], key
        spec = dict(view=key, validity='valid', recognition_status=status,
                    mask_path=row['mask']['path'], mask_sha256=row['mask']['sha256'],
                    image_path=row['rgb']['path'], image_sha256=row['rgb']['sha256'],
                    display_crop_xyxy=row['preview_box'])
        line = WORKBOOK.readout.read_line(spec)
        overlay = None
        if line['status'] == 'drawn':
            assert math.isclose(math.dist(*line['endpoints_xy']), line['length_px'])
            path = output / f'{key}.png'
            WORKBOOK.readout.draw_line(spec, line, path)
            overlay = str(path.relative_to(ROOT))
        results.append(dict(view=key, review_status=status, reason=vote['reason'],
                            line_status=line['status'], length_px=line['length_px'],
                            endpoints_xy=line['endpoints_xy'], line_overlay=overlay,
                            source_path=row['source']['path'], rgb_path=row['rgb']['path'],
                            contour_path=row['mask']['path']))
    WORKBOOK.save_csv(OUT / 'view_results.csv', results)
    usable = sum(row['line_status'] == 'drawn' for row in results)
    BASE.write_new(OUT / 'summary.json', dict(eligible=20, usable=usable, rate=usable/20,
        meets_prespecified_80_percent=usable >= 16, training_updates=0,
        bindings=[WORKBOOK.prior.ref(path) for path in (
            OUT / 'predictions.json', review_path, OUT / 'view_results.csv',
        )]))
    print(f'Usable {usable}/20', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'predict', 'score'))
    {'prepare': prep, 'predict': predict, 'score': score}[parser.parse_args().stage]()
