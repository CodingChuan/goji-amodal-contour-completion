"""Ablate the deployed leaf correction and complete contour on the fixed O3 roster."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_o3_tip_source_retest as workflow

BASE = workflow.BASE
WORKBOOK = workflow.WORKBOOK
OUT = workflow.OUT.with_name('2026-11-11_run197_o3_pipeline_ablation')
ARMS = ('complete', 'no_leaf_correction', 'visible_only')


def closed(mask):
    return bool(ndimage.label(mask)[1] == 1 and np.array_equal(mask, ndimage.binary_fill_holes(mask)))


def complete(entry, predictor, rgb, raw, roi, aspect):
    visible, _, mask, action = entry.composed(predictor, rgb, raw, roi, aspect)
    shoulder, _ = workflow.earlier.shoulder.repair_leaf_rim(rgb, mask, roi)
    distal, _ = workflow.earlier.finish(rgb, shoulder, roi, entry, aspect)
    result, _ = workflow.model.refit_visible_tip(rgb, shoulder, distal, roi, aspect=aspect)
    return visible, result, action


def pages(folder, queued):
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 17)
    for start in range(0, len(queued), 10):
        sheet = Image.new('RGB', (1680, 1060), '#edf0f4')
        draw = ImageDraw.Draw(sheet)
        for i, (key, rgb, mask, box) in enumerate(queued[start:start+10]):
            x, y = (i % 5)*336, (i // 5)*530
            draw.text((x+6,y+9), key, font=font, fill='#253747')
            overlay=rgb.copy()
            overlay[mask & ~ndimage.binary_erosion(mask)]=(0,255,255)
            for j, layer in enumerate((rgb,overlay)):
                BASE.place(sheet,layer,x+j*168,y+45,168,455,box)
        sheet.save(folder/f'page_{start//10+1:02d}.png')


@torch.no_grad()
def main():
    entry = WORKBOOK.prior.load_entry()
    inputs = WORKBOOK.collect(entry)
    old_path = workflow.OUT/'predictions/receipt.json'
    ref = {r['view']:r for r in BASE.read_json(old_path)['rows']}
    review = {r['view']:r for r in WORKBOOK.csv_rows(workflow.OUT/'view_results.csv')}
    assert len(ref)==len(review)==len(inputs)==100
    assert set(ref)==set(review)=={r['key'] for r,_ in inputs}
    for binding in BASE.read_json(old_path)['bindings']:
        WORKBOOK.check(binding)
    paths = [Path(__file__).resolve(), OUT/'contract.md',old_path,workflow.OUT/'view_results.csv',
             WORKBOOK.OUT/'assignments.csv',Path(workflow.earlier.shoulder.__file__).resolve(),
             Path(workflow.earlier.distal.__file__).resolve(),Path(workflow.model.__file__).resolve()]
    BASE.write_new(OUT/'binding.json',dict(paths=[WORKBOOK.prior.ref(p) for p in paths],arms=ARMS))
    prior=WORKBOOK.prior
    predictor=prior.severe.clear.inference.Predictor()
    correction=predictor.leaf
    assert predictor.device.type=='mps'
    assert not correction.training and not correction.baseline.training
    assert not any(p.requires_grad for p in correction.baseline.parameters())
    generator, sha, *_=prior.severe.replay.load_frozen_weak_generator(ROOT/'stereo_goji/visible_mask.py')
    assert sha == BASE.read_json(prior.severe.OUT/'predictions/receipt.json')['generator_sha256']
    aspect=BASE.read_json(entry.RUN113/'predictions/receipt.json')['aspect']
    counters=Counter()
    started=time.monotonic()

    def count(*_):
        counters['forwards']+=1
        if counters['forwards']>1050 or time.monotonic()-started>180:
            raise RuntimeError('O3 ablation budget exceeded')

    predictor.association.register_forward_hook(count)
    correction.baseline.register_forward_hook(count)
    stage = OUT/'predictions'; stage.mkdir()
    queues = {arm:[] for arm in ARMS[1:]}
    rows=[]
    pilot={'91_right','194_right','395_left'}
    inputs.sort(key=lambda item: (item[0]['key'] not in pilot,int(item[0]['fruit_id']),item[0]['view']))
    for source,rec in inputs:
        key=source['key']
        rgb,raw,box,_=prior.prepare(source,rec,generator)
        roi=np.asarray(box)+(10,10,-10,-10)
        visible, full, action=complete(entry,predictor,rgb,raw,roi,aspect)
        assert WORKBOOK.matches(ref[key],rgb,full),key
        with patch.object(predictor,'leaf',correction.baseline):
            _, uncorrected, _=complete(entry,predictor,rgb,raw,roi,aspect)
        assert predictor.leaf is correction
        row=dict(view=key,fruit=source['fruit_id'],group=source['evaluation_group'],arms={})
        for arm,mask in zip(ARMS,(full,uncorrected,visible)):
            different = int(np.count_nonzero(mask != full))
            record = dict(changed_pixels=different,closed=closed(mask),mask=ref[key]['mask'])
            if not different:
                record['review'] = review[key]['review_status']
            else:
                path=stage/f'{key}_{arm}.png'
                Image.fromarray(mask.astype(np.uint8)*255).save(path)
                record['mask']=prior.ref(path)
                if record['closed']:
                    queues[arm].append((key,rgb,mask,box))
                else:
                    record['review']='unrecognized'
            row['arms'][arm]=record
        row['rgb']=ref[key]['rgb']
        BASE.write_new(stage/f'{key}.json',row)
        rows.append(row)
        if len(rows)==len(pilot):
            assert {item['view'] for item in rows}==pilot
            BASE.write_new(OUT/'preflight.json',dict(views=sorted(pilot),full_exact=True,forwards=counters['forwards']))
        print(key,{arm:(record['changed_pixels'],record['closed'])
                   for arm,record in row['arms'].items()},flush=True)
    assert len(rows)==100
    BASE.write_new(stage/'receipt.json',dict(rows=rows,forwards=counters['forwards'],seconds=time.monotonic()-started))
    for arm,queued in queues.items():
        folder=OUT/arm;folder.mkdir()
        pages(folder,queued)
    print('Review queue:',{arm:len(queued) for arm,queued in queues.items()})


if __name__ == '__main__':
    main()
