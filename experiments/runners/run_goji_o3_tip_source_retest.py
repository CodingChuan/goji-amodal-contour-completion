"""Verify and evaluate a source-constrained fruit-tip refit on the fixed O3 roster."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_o3_distal_retest as earlier
from experiments.runners.run_natural_goji_visual_length_readout import read_line, draw_line
from stereo_goji import natural_goji_tip_source_refit as model

BASE = earlier.BASE
WORKBOOK = earlier.workbook
OUT = earlier.OUT.with_name('2026-11-11_run195_o3_tip_source_refit')
BEFORE = earlier.OUT
BASELINE = earlier.PRIOR


def roi_from_receipt(row, rec, rgb):
    if row['role'] == 'unassigned':
        source = BASE.open_bound(ROOT / row['source_path'], row['source_sha256'], 'RGB')
        prepared = WORKBOOK.prior.prepare_application_test_rgb(
            source, dict(rec, review_status='automatic_rgb_supported'), source_image_sha256=row['source_sha256'],
        )
        assert np.array_equal(prepared.ready_rgb, rgb), row['key']
        rec = prepared.metadata
    box = BASE.bounds(rec)
    return box, np.asarray(box) + (10,10,-10,-10)


def inputs():
    entry = WORKBOOK.prior.load_entry()
    rows = WORKBOOK.collect(entry)
    aspect = BASE.read_json(entry.RUN113/'predictions/receipt.json')['aspect']
    old = {r['key']:r for r in BASE.read_json(BASELINE/'predictions/receipt.json')['rows']}
    previous = {r['view']:r for r in BASE.read_json(BEFORE/'predictions/receipt.json')['rows']}
    assert len(rows) == len(old) == len(previous) == 100
    return rows, aspect, old, previous


def replay(stage):
    rows, aspect, old, previous = inputs()
    before_reviews = {r['view']:r for r in WORKBOOK.csv_rows(BEFORE/'view_results.csv')}
    dev_path = OUT/'development/receipt.json'
    dependencies = [Path(__file__).resolve(), Path(model.__file__).resolve(),
                    Path(earlier.distal.__file__).resolve(), OUT/'contract.md',
                    BASELINE/'predictions/receipt.json', BEFORE/'predictions/receipt.json', BEFORE/'view_results.csv']
    expected = {}
    if stage == 'predictions':
        dev = BASE.read_json(dev_path)
        for ref in dev['bindings']:
            WORKBOOK.check(ref)
        expected = {r['view']:r for r in dev['rows']}
        review = earlier.review_table(OUT/'development_review.tsv')
        assert set(review) == {key for key,r in expected.items() if r['changed']}
        for key, judgment in review.items():
            assert before_reviews[key]['review_status'] != 'recognized' or judgment['status'] == 'recognized'
            if judgment['status'] == 'recognized':
                ref = expected[key]['mask']
                spec = dict(view=key, validity='valid', recognition_status='recognized',
                            mask_path=ref['path'], mask_sha256=ref['sha256'])
                assert read_line(spec)['status'] == 'drawn', key
        dependencies += [dev_path, OUT/'development_review.tsv']
    else:
        rows = [(r,rec) for r,rec in rows if r['role']=='train']
    receipts = [WORKBOOK.prior.ref(path) for path in dependencies]
    if stage == 'predictions':
        BASE.write_new(OUT/'frozen.json',dict(bindings=receipts,expected_views=100))
    folder = OUT/stage
    folder.mkdir()
    results, panels = [], []
    for row, rec in rows:
        key = row['key']
        rgb = earlier.open_image(old[key]['rgb'],'RGB')
        current = earlier.open_image(old[key]['mask'],'L') > 0
        fallback = earlier.open_image(previous[key]['mask'],'L') > 0
        box, roi = roi_from_receipt(row,rec,rgb)
        repaired, action = model.refit_visible_tip(rgb,current,fallback,roi,aspect=aspect)
        changed = int((repaired!=fallback).sum())
        reference = previous[key]['mask']
        if changed:
            output = folder/f'{key}.png'
            Image.fromarray(repaired.astype(np.uint8)*255).save(output)
            reference=WORKBOOK.prior.ref(output)
            if stage=='development' or key not in expected:
                panels.append((key,rgb,fallback,repaired,box))
        if key in expected:
            assert changed == expected[key]['changed'] and reference['sha256']==expected[key]['mask']['sha256'],key
        results.append(dict(view=key,role=row['evaluation_group'],changed=changed,action=action,
                            mask=reference,rgb=old[key]['rgb']))
        if changed or stage=='predictions' or action['reason'] not in ('no_unique_leaf_separated_tip','no_supported_primary','no_primary_component'):
            print(key,changed,action,flush=True)
    assert len(results)==(78 if stage=='development' else 100)
    BASE.write_new(folder/'receipt.json',dict(rows=results,bindings=receipts,forwards=0))
    earlier.comparison(folder,panels)


def summarize():
    for ref in BASE.read_json(OUT/'frozen.json')['bindings']:
        WORKBOOK.check(ref)
    assert (OUT/'predict_stderr.log').stat().st_size==0
    predictions = {r['view']:r for r in BASE.read_json(OUT/'predictions/receipt.json')['rows']}
    previous = WORKBOOK.csv_rows(BEFORE/'view_results.csv')
    dev, holdout = (earlier.review_table(OUT/name) for name in ('development_review.tsv','retest_review.tsv'))
    assert not set(dev)&set(holdout)
    reviews = {**dev, **holdout}
    assert len(predictions)==len(previous)==100
    assert set(reviews)=={key for key,r in predictions.items() if r['changed']}
    overlays=OUT/'length_overlays'; overlays.mkdir()
    rows, gains, losses = [], [], []
    groups = defaultdict(Counter)
    for source in previous:
        key=source['view']; pred=predictions[key]
        assert pred['role']==source['evaluation_group']
        WORKBOOK.check(pred['mask'])
        row=dict(source,previous_status=source['review_status'],previous_geometry=source['geometry_status'],
                 changed_pixels=pred['changed'],mask_path=pred['mask']['path'])
        if key in reviews:
            review=reviews[key]
            assert review['status'] in WORKBOOK.readout.RECOGNITION and review['reason']
            row.update(review_status=review['status'],reason=review['reason'],review_source='paired_visual_review',
                       geometry_status='not_requested',length_px=None,endpoints_xy=None,line_overlay='')
            if review['status']=='recognized':
                spec=dict(view=key,validity='valid',recognition_status='recognized',mask_path=pred['mask']['path'],
                          mask_sha256=pred['mask']['sha256'],image_path=pred['rgb']['path'],image_sha256=pred['rgb']['sha256'])
                line=read_line(spec)
                row.update(geometry_status=line['status'],length_px=line['length_px'],endpoints_xy=line['endpoints_xy'])
                if line['status']=='drawn':
                    dest=overlays/f'{key}.png';draw_line(spec,line,dest);row['line_overlay']=str(dest.relative_to(ROOT))
        old=source['geometry_status']=='drawn';new=row['geometry_status']=='drawn'
        groups[pred['role']].update(total=1,previous=old,current=new)
        if old!=new: (gains if new else losses).append(key)
        rows.append(row)
    assert {k:v['total'] for k,v in groups.items()}==WORKBOOK.ROLE_COUNTS
    total=sum(r['geometry_status']=='drawn' for r in rows)
    WORKBOOK.save_csv(OUT/'view_results.csv',rows)
    BASE.write_new(OUT/'summary.json',dict(groups=groups,usable=total,total=100,
                   gains=gains,losses=losses,test_gate=groups['test']['current']>=8 and not losses,
                   bindings=[WORKBOOK.prior.ref(OUT/name) for name in ('view_results.csv','retest_review.tsv','predictions/receipt.json')]))
    print(dict(groups),total,gains,losses)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('development','predict','summarize'))
    mode=parser.parse_args().mode
    if mode=='summarize':
        summarize()
    else:
        replay('development' if mode=='development' else 'predictions')
