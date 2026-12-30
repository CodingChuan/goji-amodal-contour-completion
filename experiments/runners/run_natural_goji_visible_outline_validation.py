"""Validate an updated contour entry against frozen natural-goji cohorts."""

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
sys.path.insert(0, str(contour.DEV))
import run_o2_source_acceptance as light

OUT = clear.OUT.with_name('2026-11-09_run103_o1_instance_and_visible_support')
OLD = {
    'clear': clear.OUT,
    'light': clear.ACTIVE,
}
MODULE = ROOT/'stereo_goji/natural_goji_shape_prediction.py'
V8 = ROOT/'data/metadata/draft5_field_v8/per_view_receipts.jsonl'
PAIR_CHECK = ('6_right', '6_left', '342_left', '342_right', '358_right', '358_left')


def receipt(directory):
    return base.read_json(directory/'predictions/receipt.json')


def validate_originals():
    for line in (OUT/'frozen.sha256').read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        assert base.digest(ROOT/path.strip()) == sha, path
    old = receipt(clear.OUT)
    for path, sha in old['frozen'].items():
        original = OUT/'source_snapshot'/path if ROOT/path == MODULE else ROOT/path
        assert base.digest(original) == sha, path


def fingerprint():
    validate_originals()
    return contour.hashes([
        Path(__file__), MODULE, OUT/'contract.md', OUT/'development_roster.json',
        ROOT/'tests/test_natural_goji_shape_prediction.py', V8,
        *[directory/'predictions/receipt.json' for directory in OLD.values()],
    ])


def training_records():
    with base.SOURCE.open(encoding='utf-8-sig', newline='') as stream:
        by_id = {r['fruit_id']: r for r in csv.DictReader(stream)
                 if (r['split'],r['occlusion_grade']) == ('train','O1')}
    with base.SPLIT.open(encoding='utf-8-sig', newline='') as stream:
        assigned = {r['fruit_id'] for r in csv.DictReader(stream)
                    if (r['split'],r['occlusion_grade']) == ('train','O1')}
    assert set(by_id) == assigned
    roster = base.read_json(OUT/'development_roster.json')
    rows = {r['view']: r for r in roster['rows']}
    ready = {(str(r['fruit_id']),r['view']):r for r in map(json.loads,V8.read_text().splitlines())}
    assert 0 < len(rows) <= 12
    for view, item in rows.items():
        fruit, side = view.split('_')
        rec, raw = ready[fruit,side], by_id[fruit]
        assert rec['split'] == 'train'
        assert item['source_sha256'] == rec['source_image_sha256']
        yield view,rec,raw


def acceptance_records():
    parents = {key:{row['view']:row for row in receipt(path)['rows']} for key,path in OLD.items()}
    assert len(parents['clear']) == 135 and len(parents['light']) == 170
    for cohort, records in (
        ('clear', clear.records()), ('light', [*light.records(), *replay.roster()]),
    ):
        rows = {view:(rec,raw) for view,rec,raw in records if view in parents[cohort]}
        assert set(rows) == set(parents[cohort])
        if cohort == 'clear':
            keys = [*PAIR_CHECK,*[v for v in rows if v not in PAIR_CHECK]]
        else:
            keys = list(rows)
        for view in keys:
            yield cohort, view, *rows[view], parents[cohort][view]


def verify_mask(mask):
    assert ndimage.label(mask)[1] == 1
    assert np.array_equal(mask, ndimage.binary_fill_holes(mask))


def panels(folder, images, prefix):
    font = ImageFont.truetype(replay.FONT, 19)
    for start in range(0,len(images),6):
        page = Image.new('RGB',(1320,720),'#edf1f5')
        draw = ImageDraw.Draw(page)
        for j,(view,rgb,mask,before,box) in enumerate(images[start:start+6]):
            x,y = (j%3)*440,(j//3)*360
            draw.text((x+10,y+9),view,font=font,fill='#253947')
            views = [rgb]
            for data in (before,mask):
                if data is not None:
                    overlay = rgb.copy()
                    overlay[data & ~ndimage.binary_erosion(data)] = (25,232,246)
                    views.append(overlay)
            views.append(mask.astype(np.uint8)*255)
            for k,image in enumerate(views):
                width = 440//len(views)
                base.place(page,image,x+k*width,y+36,width,308,box)
        page.save(folder/f'{prefix}_{start//6+1:02d}.png')


def run(stage):
    frozen = fingerprint()
    development = stage == 'development'
    if not development:
        assert base.read_json(OUT/'development/receipt.json')['frozen'] == frozen
        development_review = base.read_json(OUT/'development/review.json')
        assert development_review['passed']
        assert development_review['receipt_sha256'] == base.digest(OUT/'development/receipt.json')
    directory = OUT/('development' if development else 'predictions')
    directory.mkdir(exist_ok=False)
    predictor = clear.inference.Predictor()
    generator, generator_sha, _, snapshot = replay.load_frozen_weak_generator(
        ROOT/'stereo_goji/visible_mask.py',
    )
    assert generator_sha == receipt(clear.ACTIVE)['generator_sha256']
    forwards = 0
    started = time.monotonic()
    ceiling = 48 if development else 690
    seconds = 60 if development else 210

    def count(*_):
        nonlocal forwards
        forwards += 1
        assert forwards <= ceiling

    predictor.association.register_forward_hook(count)
    predictor.leaf.register_forward_hook(count)
    material = [('development',v,rec,raw,None) for v,rec,raw in training_records()] if development else list(acceptance_records())
    rows, images = [], []
    for cohort, view, rec, raw, parent in material:
        assert time.monotonic()-started < seconds
        side = rec['view']
        rgb_sha = rec.get('ready_rgb_sha256') or rec['ready_rgb_file_sha256']
        rgb = base.open_bound(ROOT/rec['ready_rgb_path'],rgb_sha,'RGB')
        src = base.open_bound(ROOT/rec['source_image_path'],rec['source_image_sha256'],'RGB')
        weak = base.open_bound(ROOT/raw[f'{side}_mask_path'],raw[f'{side}_mask_sha256'],'L')
        meta = rec['preprocessing']
        weak, route = replay.refresh_source_mask(src,weak,meta['candidate_bbox_xyxy_exclusive'],generator)
        roi = np.asarray(base.bounds(rec)) + (10,10,-10,-10)
        _, mask, _, action, _ = predictor.predict(rgb,base.crop_mask(weak,meta),roi)
        verify_mask(mask)
        shape = (action or {}).get('shape_prediction') or {}
        before = None
        difference = None
        if parent is not None:
            assert parent['rgb_sha256'] == rgb_sha
            before = base.open_bound(ROOT/parent['mask_path'],parent['mask_sha256'],'L') > 0
            difference = int(np.count_nonzero(mask != before))
        if difference == 0:
            path = ROOT/parent['mask_path']
            sha = parent['mask_sha256']
        else:
            path = directory/f'{cohort}_{view}.png'
            Image.fromarray(mask.astype(np.uint8)*255).save(path)
            sha = base.digest(path)
        if difference != 0 or view in PAIR_CHECK:
            images.append((f'{cohort} {view}',rgb,mask,before,base.bounds(rec)))
        rows.append(dict(cohort=cohort,view=view,role=raw['split'],rgb_path=rec['ready_rgb_path'],
                         rgb_sha256=rgb_sha,source_sha256=rec['source_image_sha256'],
                         source_mask_sha256=raw[f'{side}_mask_sha256'],
                         input_route=route,action=action,changes=difference,
                         direct_refit=shape.get('route')=='direct_visible_outline',
                         mask_path=str(path.relative_to(ROOT)),mask_sha256=sha))
        if len(rows) == 6 and not development:
            assert {row['view'] for row in rows} == set(PAIR_CHECK)
            base.write_new(directory/'paired_checkpoint.json',dict(rows=rows,frozen=frozen))
        if len(rows) % 25 == 0:
            print(f'{stage}: {len(rows)}/{len(material)}, {forwards} forwards',flush=True)
    assert frozen == fingerprint()
    assert len(rows)==len(material)
    panels(directory,images,'review')
    base.write_new(directory/'receipt.json',dict(rows=rows,frozen=frozen,forwards=forwards,
        seconds=time.monotonic()-started,generator_sha256=generator_sha,generator_snapshot=snapshot))
    print(f'{stage}: {len(rows)} completed, {len(images)} review panels, {forwards} forwards')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('development','replay'))
    run(parser.parse_args().stage)
