"""Compare the O3 workflow with one ellipse on its associated visible fruit tissue."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.runners import run_goji_o3_pipeline_ablation as ablation
from experiments.runners import run_natural_goji_shoulder_contour as earlier_shoulder
from stereo_goji import natural_goji_leaf_rim_repair as rim
from stereo_goji import natural_goji_shape_prediction as shape
from stereo_goji.goji_visible_enclosing_ellipse import enclosing_ellipse

WORKBOOK=ablation.WORKBOOK
BASE=ablation.BASE
WORKFLOW=ablation.workflow
OUT=ablation.OUT.with_name('2026-11-11_run198_o3_shared_ellipse')


def raw_piece(raw, label, expected):
    components,_=ndimage.label(raw)
    part=components==label
    assert label>0 and part.sum()==expected
    return part


def collect_visible(entry,predictor,rgb,raw,roi,aspect):
    """Read the exact source arrays accepted by the active contour routes."""
    first=entry.run118
    codes={
        shape.predict_occluded_contour.__code__:'shape',
        earlier_shoulder.complete_upper_shoulder.__code__:'upper',
        first.joint_lobes.complete.__code__:'joint',
        first.recover_rgb.__code__:'rgb',
        rim.repair_leaf_rim.__code__:'rim',
        WORKFLOW.earlier.distal.complete_distal_lobe.__code__:'distal',
        WORKFLOW.model.refit_visible_tip.__code__:'tip',
    }
    log={tag:[] for tag in codes.values()}

    def observe(frame,event,result):
        if event!='return' or result is None:
            return
        name=codes.get(frame.f_code)
        if name is None:
            return
        local=frame.f_locals
        if name=='shape' and result[1] is not None and 'protected' in local:
            log[name].append((result[0],local['protected'],local['current']))
        if name=='upper' and result[2] and result[2]['route']=='small_red_shoulder_restored':
            log[name].append((result[0],local['part']))
        if name=='joint' and result[1]:
            action=result[1]
            log[name].append((result[0],raw_piece(local['raw'],action['part_label'],action['part_pixels'])))
        if name=='rgb' and result[1]:
            options=[mask for output,mask in log['joint'] if output is result[0]]
            assert len(options)==1
            log[name].append(options[0])
        if name=='rim' and result[1].get('route')=='leaf_supported_rim':
            log[name].append(local['selected'])
        if name=='distal' and result[1]['reason']=='distal_lobe_recovered':
            log[name].append(local['body']|local['part'])
        if name=='tip' and result[1]['reason']=='strong_core_recovered':
            log[name].append(local['body']|local['tip'])

    assert sys.getprofile() is None
    sys.setprofile(observe)
    try:
        visible,base,mask,action=entry.composed(predictor,rgb,raw,roi,aspect)
        shoulder,shoulder_action=WORKFLOW.earlier.shoulder.repair_leaf_rim(rgb,mask,roi)
        distal,distal_action=WORKFLOW.earlier.finish(rgb,shoulder,roi,entry,aspect)
        complete,tip_action=WORKFLOW.model.refit_visible_tip(rgb,shoulder,distal,roi,aspect=aspect)
    finally:
        sys.setprofile(None)
    sources={'initial_visible':visible}
    shape_sources=[(part,current) for output,part,current in log['shape'] if output is base]
    if shape_sources:
        part,current=shape_sources[-1]
        sources['visible_shape_anchors']=part
    else:
        current=base
    for output,part in log['upper']:
        if output is current:
            sources['visible_upper_shoulder']=part
    initial=action['run118_action']
    for name in ('joint','sparse'):
        branch=initial[name]
        if branch:
            sources[name]=raw_piece(raw,branch['part_label'],branch['part_pixels'])
    if initial['rgb']:
        assert len(log['rgb'])==1
        sources['rgb']=log['rgb'][0]
    bridge=action['run127_action']
    if bridge['route']=='same_leaf_anchor_sparse_fit':
        sources['leaf_bridge']=raw_piece(raw,bridge['part_label'],bridge['part_pixels'])
    if shoulder_action['route']=='leaf_supported_rim':
        assert len(log['rim'])==1
        sources['visible_rim']=log['rim'][0]
    if tip_action['reason']=='strong_core_recovered':
        assert len(log['tip'])==1
        sources['distal_core']=log['tip'][0]
    elif distal_action['reason']=='distal_lobe_recovered':
        assert len(log['distal'])==1
        sources['distal_lobe']=log['distal'][0]
    common=np.logical_or.reduce(list(sources.values()))
    return complete,common,{name:int(source.sum()) for name,source in sources.items()}


def save(mask,path):
    Image.fromarray(mask.astype(np.uint8)*255).save(path)
    return WORKBOOK.prior.ref(path)


@torch.no_grad()
def main():
    entry=WORKBOOK.prior.load_entry()
    rows=WORKBOOK.collect(entry)
    ref_path=WORKFLOW.OUT/'predictions/receipt.json'
    reference={r['view']:r for r in BASE.read_json(ref_path)['rows']}
    assert len(reference)==len(rows)==100 and set(reference)=={r['key'] for r,_ in rows}
    for ref in BASE.read_json(ref_path)['bindings']:
        WORKBOOK.check(ref)
    paths=(Path(__file__).resolve(),OUT/'contract.md',ref_path,WORKFLOW.OUT/'view_results.csv',
           WORKBOOK.OUT/'assignments.csv',ablation.OUT/'summary.json',
           ROOT/'stereo_goji/goji_visible_enclosing_ellipse.py')
    BASE.write_new(OUT/'binding.json',dict(paths=[WORKBOOK.prior.ref(path) for path in paths]))
    predictor=WORKBOOK.prior.severe.clear.inference.Predictor()
    generator,sha,*_=WORKBOOK.prior.severe.replay.load_frozen_weak_generator(ROOT/'stereo_goji/visible_mask.py')
    assert sha==BASE.read_json(WORKBOOK.prior.severe.OUT/'predictions/receipt.json')['generator_sha256']
    aspect=BASE.read_json(entry.RUN113/'predictions/receipt.json')['aspect']
    start=time.monotonic(); count=0
    def track(*_):
        nonlocal count
        count+=1
        if count>550 or time.monotonic()-start>180:
            raise TimeoutError('matched geometry budget exceeded')
    predictor.association.register_forward_hook(track)
    predictor.leaf.register_forward_hook(track)
    dest=OUT/'masks';dest.mkdir()
    results=[]; queue=[]
    pilot={'91_right','195_right','395_left'}
    rows.sort(key=lambda item:(item[0]['key'] not in pilot,int(item[0]['fruit_id']),item[0]['view']))
    for row,rec in rows:
        key=row['key']
        rgb,raw,box,_=WORKBOOK.prior.prepare(row,rec,generator)
        roi=np.array(box)+(10,10,-10,-10)
        full,common,parts=collect_visible(entry,predictor,rgb,raw,roi,aspect)
        assert WORKBOOK.matches(reference[key],rgb,full),key
        observed=save(common,dest/f'{key}_visible.png')
        ellipse,fit=enclosing_ellipse(common)
        result=dict(view=key,fruit=row['fruit_id'],group=row['evaluation_group'],
                    sources=parts,observed=observed,rgb=reference[key]['rgb'],full=reference[key]['mask'],
                    fit=fit,ellipse=None,exact=False)
        if ellipse is not None:
            assert not np.any(common&~ellipse)
            result['ellipse']=save(ellipse,dest/f'{key}_ellipse.png')
            result['exact']=bool(np.array_equal(ellipse,full))
            if not result['exact']:
                queue.append((key,rgb,ellipse,box))
        BASE.write_new(dest/f'{key}.json',result)
        results.append(result)
        if len(results)==3:
            assert {row['view'] for row in results}==pilot
            assert all(row['ellipse'] for row in results)
            BASE.write_new(OUT/'preflight.json',dict(views=sorted(pilot),full_exact=True,forwards=count))
        print(key,fit['reason'],parts,flush=True)
    BASE.write_new(OUT/'receipt.json',dict(rows=results,forwards=count,seconds=time.monotonic()-start))
    review=OUT/'review';review.mkdir()
    ablation.pages(review,queue)
    print('Review queued',len(queue),Counter(row['fit']['reason'] for row in results))

if __name__=='__main__':
    main()
