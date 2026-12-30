"""Screen original O3 training photos and compare stages of frozen contour inference."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_natural_goji_clear_acceptance as clear

base, replay, contour = clear.base, clear.replay, clear.contour
OUT = clear.OUT.with_name('2026-11-09_run111_o3_natural_severe_development')
ACTIVE = clear.OUT.with_name('2026-11-09_run110_o2_dual_evidence')
V8 = ROOT/'data/metadata/draft5_field_v8/per_view_receipts.jsonl'
CATEGORIES = {'clear', 'light', 'severe', 'invalid', 'uncertain'}


def records():
    with base.SPLIT.open(encoding='utf-8-sig', newline='') as stream:
        assigned = {row['fruit_id'] for row in csv.DictReader(stream)
                    if (row['split'], row['occlusion_grade']) == ('train', 'O3')}
    with base.SOURCE.open(encoding='utf-8-sig', newline='') as stream:
        source = {row['fruit_id']:row for row in csv.DictReader(stream) if row['fruit_id'] in assigned}
    prepared = {(str(row['fruit_id']), row['view']):row
                for row in map(json.loads, V8.read_text().splitlines())
                if str(row['fruit_id']) in assigned}
    assert len(assigned) == len(source) == 39 and len(prepared) == 78
    for fruit in sorted(assigned, key=int):
        raw = source[fruit]
        assert (raw['split'], raw['occlusion_grade']) == ('train', 'O3')
        for side in ('left', 'right'):
            record = prepared[fruit, side]
            assert record['split'] == 'train'
            assert record['source_image_path'] == raw[f'{side}_image_path']
            assert record['source_image_sha256'] == raw[f'{side}_image_sha256']
            assert record['source_original_mask_sha256'] == raw[f'{side}_mask_sha256']
            yield f'{fruit}_{side}', record, raw


def fingerprint():
    receipt = ACTIVE/'predictions/receipt.json'
    known = base.read_json(receipt)['frozen']
    active_files = [ROOT/name for name in known
                    if name.startswith('stereo_goji/') or name.startswith('experiments/runners/')]
    for path in active_files:
        assert base.digest(path) == known[str(path.relative_to(ROOT))]
    old = base.read_json(clear.ACTIVE/'predictions/receipt.json')['frozen']
    for name, sha in old.items():
        path = ROOT/name
        if name.startswith('stereo_goji/') and path not in active_files:
            assert base.digest(path) == sha
            active_files.append(path)
    return contour.hashes([
        Path(__file__), OUT/'contract.md', clear.RUBRIC, receipt, base.SOURCE, base.SPLIT, V8,
        base.RUN44/'candidate.pt', base.RUN47/'candidate.pt',
        ROOT/'stereo_goji/visible_mask.py', *active_files,
    ])


def screen():
    folder = OUT/'source_screen'
    folder.mkdir(exist_ok=False)
    frozen = fingerprint()
    material = list(records())
    rows = []
    font = ImageFont.truetype(replay.FONT, 19)
    for start in range(0, len(material), 8):
        page = Image.new('RGB', (1280, 785), '#edf1f5')
        labels = ImageDraw.Draw(page)
        for j,(view,rec,_) in enumerate(material[start:start+8]):
            rgb = base.open_bound(ROOT/rec['source_image_path'], rec['source_image_sha256'], 'RGB')
            h,w = rgb.shape[:2]
            l,t,r,b = rec['preprocessing']['candidate_bbox_xyxy_exclusive']
            assert 0 <= l < r <= w and 0 <= t < b <= h
            x,y = j%4*320, j//4*390
            labels.text((x+9,y+9), f'{view}  frame margins {l},{t},{w-r},{h-b}',
                        font=font,fill='#253947')
            base.place(page,rgb,x,y+36,320,350,replay.photo_crop(rec,(w,h)))
            rows.append(dict(view=view,role='train',source_path=rec['source_image_path'],
                             source_sha256=rec['source_image_sha256'],
                             ready_rgb_sha256=rec['ready_rgb_sha256'],box=[l,t,r,b]))
        page.save(folder/f'original_{start//8+1:02d}.png')
    base.write_new(folder/'roster.json',dict(rows=rows,frozen=frozen))
    print('Bound original O3 training views:',len(rows))


def classifications():
    folder = OUT/'source_screen'
    enrollment = base.read_json(folder/'enrollment_receipt.json')
    path = folder/'classification.tsv'
    assert enrollment['classification_sha256']==base.digest(path)
    assert enrollment['roster_sha256']==base.digest(folder/'roster.json')
    with path.open(encoding='utf-8',newline='') as stream:
        rows = list(csv.DictReader(stream,delimiter='\t'))
    keyed = {row['view']:row for row in rows}
    assert len(rows)==len(keyed)==78
    assert all(row['category'] in CATEGORIES and row['reason'] for row in rows)
    assert set(keyed)=={view for view,_,_ in records()}
    return keyed, enrollment['classification_sha256']


def comparisons(folder, images):
    font = ImageFont.truetype(replay.FONT, 19)
    names = ('Input','Visible mask','Initial curve','Final curve','Final mask')
    for start in range(0,len(images),4):
        page = Image.new('RGB',(1500,4*255),'#edf1f5')
        draw = ImageDraw.Draw(page)
        for j,(view,rgb,visible,prior,mask,box) in enumerate(images[start:start+4]):
            y=j*255
            draw.text((8,y+4),view,font=font,fill='#253947')
            data = [rgb,visible.astype(np.uint8)*255]
            for layer in (prior,mask):
                overlay = rgb.copy()
                overlay[layer & ~ndimage.binary_erosion(layer)] = (25,232,246)
                data.append(overlay)
            data.append(mask.astype(np.uint8)*255)
            for k,(label,layer) in enumerate(zip(names,data)):
                x=k*300
                draw.text((x+96,y+30),label,font=font,fill='#253947')
                base.place(page,layer,x,y+56,300,189,box)
        page.save(folder/f'comparison_{start//4+1:02d}.png')


def predict():
    frozen = fingerprint()
    roster = base.read_json(OUT/'source_screen/roster.json')
    assert roster['frozen']==frozen
    eligibility, enrollment_sha = classifications()
    data = [item for item in records() if eligibility[item[0]]['category']=='severe']
    assert data
    folder = OUT/'predictions'
    folder.mkdir(exist_ok=False)
    predictor = clear.inference.Predictor()
    generator, generator_sha, _, _ = replay.load_frozen_weak_generator(ROOT/'stereo_goji/visible_mask.py')
    assert generator_sha == base.read_json(clear.ACTIVE/'predictions/receipt.json')['generator_sha256']
    forwards = 0
    started = time.monotonic()

    def count(*_):
        nonlocal forwards
        forwards += 1
        assert forwards<=268

    predictor.association.register_forward_hook(count)
    predictor.leaf.register_forward_hook(count)
    images, rows = [], []
    for view,rec,raw in data:
        assert time.monotonic()-started<=120
        rgb = base.open_bound(ROOT/rec['ready_rgb_path'],rec['ready_rgb_sha256'],'RGB')
        src = base.open_bound(ROOT/rec['source_image_path'],rec['source_image_sha256'],'RGB')
        side = rec['view']
        weak = base.open_bound(ROOT/raw[f'{side}_mask_path'],raw[f'{side}_mask_sha256'],'L')
        meta = rec['preprocessing']
        weak,route = replay.refresh_source_mask(src,weak,meta['candidate_bbox_xyxy_exclusive'],generator)
        roi = np.asarray(base.bounds(rec)) + (10,10,-10,-10)
        error = None
        try:
            prior,mask,_,action,visible = predictor.predict(rgb,base.crop_mask(weak,meta),roi)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            prior = mask = visible = np.zeros(rgb.shape[:2],dtype=bool)
            action = None
            error = f'{type(exc).__name__}: {exc}'
        files = {}
        for name,layer in (('prior',prior),('mask',mask),('visible',visible)):
            path = folder/f'{view}_{name}.png'
            Image.fromarray(layer.astype(np.uint8)*255).save(path)
            files[name] = {'path':str(path.relative_to(ROOT)), 'sha256':base.digest(path)}
        closed = ndimage.label(mask)[1]==1 and np.array_equal(mask,ndimage.binary_fill_holes(mask))
        rows.append(dict(view=view,role='train',source_sha256=rec['source_image_sha256'],
                         rgb_sha256=rec['ready_rgb_sha256'],input_route=route,closed=bool(closed),
                         error=error,action=action,changes=int((prior!=mask).sum()),**files))
        images.append((view,rgb,visible,prior,mask,base.bounds(rec)))
    assert frozen==fingerprint() and enrollment_sha==classifications()[1]
    comparisons(folder,images)
    base.write_new(folder/'receipt.json',dict(rows=rows,frozen=frozen,eligibility_sha256=enrollment_sha,
                    forwards=forwards,seconds=time.monotonic()-started,generator_sha256=generator_sha))
    print(f'Severe training views {len(rows)}, forwards {forwards}, errors {sum(row["error"] is not None for row in rows)}')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('screen','predict'))
    {'screen':screen,'predict':predict}[parser.parse_args().stage]()
