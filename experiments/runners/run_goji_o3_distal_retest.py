"""Replay fixed O3 evidence with the separately verified visible-tip recovery."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_o3_workbook_split as workbook
from experiments.runners.run_goji_o3_leaf_rim_retest import comparison, review_table
from stereo_goji import natural_goji_distal_lobe as distal
from stereo_goji import natural_goji_rim_ownership as shoulder

OUT = workbook.prior.PARENT / '2026-11-11_run194_o3_wide_leaf_recovery'
PRIOR = OUT.with_name('2026-11-11_run193_o3_ownership_retest')
DEVELOPMENT = OUT / 'development_second/receipt.json'
BASE = workbook.BASE


def open_image(ref, mode):
    return BASE.open_bound(ROOT / ref['path'], ref['sha256'], mode)


def finish(rgb, prior, roi, entry, aspect):
    return distal.complete_distal_lobe(
        rgb, prior, roi, joint_fit=entry.run118.joint_lobes._fit_joint,
        sparse_fit=entry.run118.fit_sparse, aspect=aspect,
    )


@torch.no_grad()
def predict():
    previous = {row['key']: row for row in BASE.read_json(PRIOR/'predictions/receipt.json')['rows']}
    reference = {row['view']: row for row in workbook.csv_rows(PRIOR/'view_results.csv')}
    assert len(previous) == len(reference) == 100 and set(previous) == set(reference)
    dev_receipt = BASE.read_json(DEVELOPMENT)
    for binding in dev_receipt['bindings']:
        workbook.check(binding)
    dev = {row['view']: row for row in dev_receipt['rows']}
    review = review_table(OUT/'development_review.tsv')
    assert set(review) == {key for key, row in dev.items() if row['changed']}
    assert sum(reference[key]['review_status']!='recognized' and row['status']=='recognized'
               for key,row in review.items()) >= 1
    assert all(reference[key]['review_status']!='recognized' or row['status']=='recognized' for key,row in review.items())
    for key,row in review.items():
        ref = dev[key]['mask']
        workbook.check(ref)
        if row['status']=='recognized':
            spec = dict(view=key, validity='valid', recognition_status='recognized', mask_path=ref['path'], mask_sha256=ref['sha256'])
            assert workbook.readout.read_line(spec)['status']=='drawn', key

    entry = workbook.prior.load_entry()
    assignments = workbook.collect(entry)
    assert set(previous)=={row['key'] for row,_ in assignments}
    dependencies = [Path(__file__).resolve(), Path(distal.__file__).resolve(), Path(shoulder.__file__).resolve(),
                    PRIOR/'predictions/receipt.json', PRIOR/'view_results.csv', DEVELOPMENT,
                    OUT/'development_review.tsv', OUT/'contract.md', OUT/'second_contract.md', OUT/'formal_protocol.md',
                    workbook.OUT/'assignments.csv', workbook.prior.PREFLIGHT/'frozen.sha256']
    BASE.write_new(OUT/'binding.json',dict(paths=[workbook.prior.ref(path) for path in dependencies],threshold=.8))
    aspect=BASE.read_json(entry.RUN113/'predictions/receipt.json')['aspect']
    generator, gen_sha, *_ = workbook.prior.severe.replay.load_frozen_weak_generator(ROOT/'stereo_goji/visible_mask.py')
    assert gen_sha == BASE.read_json(workbook.prior.severe.OUT/'predictions/receipt.json')['generator_sha256']
    predictor = workbook.prior.severe.clear.inference.Predictor()
    forwards = 0

    def count(*_):
        nonlocal forwards
        forwards += 1
        if forwards > 30:
            raise RuntimeError('representative preflight budget exhausted')

    predictor.leaf.register_forward_hook(count)
    predictor.association.register_forward_hook(count)
    actual = {row['key']:(row,rec) for row,rec in assignments if row['key'] in ('395_left','194_right','91_right')}
    assert len(actual)==3
    for key,(row,rec) in actual.items():
        rgb,raw,box,_=workbook.prior.prepare(row,rec,generator)
        roi=np.asarray(box)+(10,10,-10,-10)
        _,_,current,_=entry.composed(predictor,rgb,raw,roi,aspect)
        verified,_=shoulder.repair_leaf_rim(rgb,current,roi)
        assert workbook.matches(previous[key],rgb,verified),key
        proposed,_=finish(rgb,verified,roi,entry,aspect)
        ref=dev[key].get('mask',previous[key]['mask'])
        assert np.array_equal(proposed,open_image(ref,'L')>0),key
    BASE.write_new(OUT/'preflight.json',dict(views=sorted(actual),forwards=forwards))
    folder=OUT/'predictions';folder.mkdir()
    cases, results = [], []
    for row,rec in assignments:
        key=row['key']; item=previous[key]
        rgb=open_image(item['rgb'],'RGB')
        current=open_image(item['mask'],'L')>0
        if row['role']=='unassigned':
            photo=BASE.open_bound(ROOT/row['source_path'],row['source_sha256'],'RGB')
            prepared=workbook.prior.prepare_application_test_rgb(photo,dict(rec,review_status='automatic_rgb_supported'),
                                                                source_image_sha256=row['source_sha256'])
            assert np.array_equal(prepared.ready_rgb,rgb),key
            rec=prepared.metadata
        box=BASE.bounds(rec);roi=np.asarray(box)+(10,10,-10,-10)
        mask,action=finish(rgb,current,roi,entry,aspect)
        change=int((mask!=current).sum())
        if key in dev:
            assert change==dev[key]['changed'],key
            if change:
                assert np.array_equal(mask,open_image(dev[key]['mask'],'L')>0),key
        ref=item['mask']
        if change:
            output=folder/f'{key}.png'
            Image.fromarray(mask.astype(np.uint8)*255).save(output)
            ref=workbook.prior.ref(output)
            if key not in dev:
                cases.append((key,rgb,current,mask,box))
        results.append(dict(view=key,group=row['evaluation_group'],changed=change,action=action,mask=ref,rgb=item['rgb']))
        print(key,change,action,flush=True)
    assert len(results)==100
    BASE.write_new(folder/'receipt.json',dict(rows=results,forwards=forwards,local_replays=100))
    comparison(OUT,cases)


def summarize():
    bindings=BASE.read_json(OUT/'binding.json')
    for ref in bindings['paths']:
        workbook.check(ref)
    assert (OUT/'predict_stderr.log').stat().st_size==0
    receipt=BASE.read_json(OUT/'predictions/receipt.json')
    predictions={r['view']:r for r in receipt['rows']}
    assert len(predictions)==len(receipt['rows'])==100 and receipt['forwards']<=30
    dev=review_table(OUT/'development_review.tsv')
    review_path=OUT/'retest_review.tsv'
    retest=review_table(review_path)
    assert set(dev)|set(retest)=={key for key,row in predictions.items() if row['changed']}
    assert not set(dev)&set(retest)
    reviews={**dev,**retest}
    overlay=OUT/'length_overlays'; overlay.mkdir()
    results, gains, losses=[],[],[]
    counts=defaultdict(Counter)
    for row in workbook.csv_rows(PRIOR/'view_results.csv'):
        key=row['view']; pred=predictions[key]
        assert pred['group']==row['evaluation_group']
        for ref in (pred['mask'],pred['rgb']):
            workbook.check(ref)
        record=dict(row,previous_status=row['review_status'],previous_geometry=row['geometry_status'],
                    changed_pixels=pred['changed'],mask_path=pred['mask']['path'])
        if key in reviews:
            judgment=reviews[key]
            assert judgment['status'] in workbook.readout.RECOGNITION and judgment['reason']
            record.update(review_status=judgment['status'],reason=judgment['reason'],review_source='paired_visual_review',
                          geometry_status='not_requested',endpoints_xy=None,length_px=None,line_overlay='')
            if judgment['status']=='recognized':
                spec=dict(view=key,validity='valid',recognition_status='recognized',mask_path=pred['mask']['path'],
                          mask_sha256=pred['mask']['sha256'],image_path=pred['rgb']['path'],image_sha256=pred['rgb']['sha256'])
                line=workbook.readout.read_line(spec)
                record.update(geometry_status=line['status'],endpoints_xy=line['endpoints_xy'],length_px=line['length_px'])
                if line['status']=='drawn':
                    path=overlay/f'{key}.png'
                    workbook.readout.draw_line(spec,line,path)
                    record['line_overlay']=str(path.relative_to(ROOT))
        old=row['geometry_status']=='drawn'; new=record['geometry_status']=='drawn'
        if old!=new:
            (gains if new else losses).append(key)
        counts[pred['group']].update(total=1,previous=old,current=new)
        results.append(record)
    assert {group:value['total'] for group,value in counts.items()}==workbook.ROLE_COUNTS
    workbook.save_csv(OUT/'view_results.csv',results)
    usable=sum(row['geometry_status']=='drawn' for row in results)
    BASE.write_new(OUT/'summary.json',dict(total=100,usable=usable,groups=counts,gains=gains,losses=losses,
                   test_gate=counts['test']['current']>=8 and not losses,aggregate_gate=usable>=80,
                   bindings=[workbook.prior.ref(path) for path in (OUT/'view_results.csv',review_path,OUT/'predictions/receipt.json')]))
    print(dict(counts),usable,gains,losses)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('predict','summarize'))
    if parser.parse_args().mode=='predict':
        predict()
    else:
        summarize()
