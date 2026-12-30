"""Screen original O1 photos and run the current frozen contour entry."""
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
from experiments.runners import run_natural_goji_shape_contour as inference

base, contour, replay = inference.base, inference.contour, inference.replay
OUT = base.pairs.BASE / '2026-11-09_run102_o1_clear_contour_acceptance'
ACTIVE = OUT.with_name('2026-11-09_run101_o2_preserve_visible_core')
RUBRIC = ROOT/'docs/experiment_plans/draft5_contour_endpoint_v1/contour_recognition_acceptance_requirements.md'
CATEGORIES = {'clear', 'occluded', 'invalid', 'uncertain'}


def records():
    with base.SPLIT.open(encoding='utf-8-sig', newline='') as stream:
        ids = {r['fruit_id'] for r in csv.DictReader(stream)
               if (r['split'], r['occlusion_grade']) == ('test', 'O1')}
    with base.SOURCE.open(encoding='utf-8-sig', newline='') as stream:
        source = {r['fruit_id']:r for r in csv.DictReader(stream) if r['fruit_id'] in ids}
    prepared = {(str(r['fruit_id']), r['view']):r for r in map(json.loads, base.TEST_RGB.read_text().splitlines())
                if str(r['fruit_id']) in ids}
    assert len(ids) == len(source) == 70 and len(prepared) == 140
    for fruit in sorted(ids, key=int):
        raw = source[fruit]
        assert (raw['split'], raw['occlusion_grade']) == ('test', 'O1')
        for side in ('left', 'right'):
            rec = prepared[fruit, side]
            assert rec['split'] == 'test'
            assert rec['source_image_path'] == raw[f'{side}_image_path']
            assert rec['source_image_sha256'] == raw[f'{side}_image_sha256']
            yield f'{fruit}_{side}', rec, raw


def fingerprint():
    active = base.read_json(ACTIVE/'predictions/receipt.json')
    algorithm = [ROOT/name for name in active['frozen'] if name.startswith('stereo_goji/')
                 or name == str(Path(inference.__file__).relative_to(ROOT))]
    assert all(base.digest(p) == active['frozen'][str(p.relative_to(ROOT))] for p in algorithm)
    return contour.hashes([
        Path(__file__), OUT/'contract.md', RUBRIC, base.SOURCE, base.SPLIT, base.TEST_RGB,
        ACTIVE/'predictions/receipt.json', base.RUN44/'candidate.pt', base.RUN47/'candidate.pt',
        ROOT/'stereo_goji/visible_mask.py', *algorithm,
    ])


def screen():
    directory = OUT/'source_screen'
    directory.mkdir(exist_ok=False)
    items = list(records())
    rows = []
    font = ImageFont.truetype(replay.FONT, 19)
    for start in range(0, len(items), 10):
        page = Image.new('RGB', (1500, 830), '#edf1f5')
        labels = ImageDraw.Draw(page)
        for j,(view,rec,raw) in enumerate(items[start:start+10]):
            rgb = base.open_bound(ROOT/rec['source_image_path'], rec['source_image_sha256'], 'RGB')
            h,w = rgb.shape[:2]
            l,t,r,b = rec['preprocessing']['candidate_bbox_xyxy_exclusive']
            assert 0 <= l < r <= w and 0 <= t < b <= h
            x,y = (j%5)*300, (j//5)*415
            labels.text((x+12,y+8), f'{view}  margins {l},{t},{w-r},{h-b}', font=font, fill='#253947')
            base.place(page, rgb, x, y+34, 300, 369, replay.photo_crop(rec,(w,h)))
            rows.append(dict(view=view, source_path=rec['source_image_path'],
                             source_sha256=rec['source_image_sha256'],
                             ready_sha256=rec['ready_rgb_file_sha256'], split=raw['split'],
                             candidate_box=[l,t,r,b], original_size=[w,h]))
        page.save(directory/f'original_{start//10+1:02d}.png')
    base.write_new(directory/'roster.json', dict(rows=rows,frozen=fingerprint()))
    print(len(rows), 'original O1 views verified')


def classifications():
    path = OUT/'source_screen/classification.tsv'
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    keyed = {r['view']:r for r in rows}
    material = list(records())
    assert len(rows) == len(keyed) == len(material)
    assert set(keyed) == {view for view,_,_ in material}
    assert all(r['category'] in CATEGORIES and r['reason'] for r in rows)
    return path, keyed, material


def review_pages(directory, images):
    font = ImageFont.truetype(replay.FONT, 18)
    for start in range(0,len(images),6):
        page = Image.new('RGB',(1320,788),'#edf1f5')
        labels = ImageDraw.Draw(page)
        for i,(view,rgb,mask,box) in enumerate(images[start:start+6]):
            x,y=(i%3)*440,(i//3)*394
            labels.text((x+10,y+9),view,font=font,fill='#253947')
            overlay=rgb.copy()
            overlay[mask & ~ndimage.binary_erosion(mask)]=(25,232,246)
            for j,image in enumerate((rgb,overlay,mask.astype(np.uint8)*255)):
                base.place(page,image,x+j*146,y+36,146,344,box)
        page.save(directory/f'review_{start//6+1:02d}.png')


def predict():
    folder = OUT/'source_screen'
    roster = base.read_json(folder/'roster.json')
    assert fingerprint() == roster['frozen']
    classified, review, material = classifications()
    digest = base.digest(classified)
    assert base.read_json(folder/'enrollment_receipt.json')['classification_sha256'] == digest
    assert base.read_json(folder/'enrollment_receipt.json')['roster_sha256'] == base.digest(folder/'roster.json')
    directory = OUT/'predictions'
    directory.mkdir(exist_ok=False)
    predictor = inference.Predictor()
    generator, generator_sha, _, _ = replay.load_frozen_weak_generator(ROOT/'stereo_goji/visible_mask.py')
    expected = base.read_json(ACTIVE/'predictions/receipt.json')['generator_sha256']
    assert generator_sha == expected
    forwards = 0

    def count(*_):
        nonlocal forwards
        forwards += 1
        assert forwards <= 420

    predictor.association.register_forward_hook(count)
    predictor.leaf.register_forward_hook(count)
    started = time.monotonic()
    rows, images = [], []
    by_view = {r['view']:r for r in roster['rows']}
    for view, rec, raw in material:
        if review[view]['category'] != 'clear':
            continue
        assert time.monotonic()-started < 155
        side = rec['view']
        registered_sha = rec['ready_rgb_file_sha256']
        assert by_view[view]['ready_sha256'] == registered_sha
        rgb = base.open_bound(ROOT/rec['ready_rgb_path'], registered_sha, 'RGB')
        image = base.open_bound(ROOT/rec['source_image_path'],rec['source_image_sha256'],'RGB')
        weak = base.open_bound(ROOT/raw[f'{side}_mask_path'],raw[f'{side}_mask_sha256'],'L')
        meta = rec['preprocessing']
        weak, input_route = replay.refresh_source_mask(image,weak,meta['candidate_bbox_xyxy_exclusive'],generator)
        roi = np.asarray(base.bounds(rec)) + (10,10,-10,-10)
        error = None
        try:
            _,mask,_,action,_ = predictor.predict(rgb,base.crop_mask(weak,meta),roi)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            action = None
            error = f'{type(exc).__name__}: {exc}'
        closed = ndimage.label(mask)[1] == 1 and np.array_equal(mask,ndimage.binary_fill_holes(mask))
        path = directory/f'{view}.png'
        Image.fromarray(mask.astype(np.uint8)*255).save(path)
        rows.append(dict(view=view, role='test', input_route=input_route, action=action,
                         inference_error=error, closed=bool(closed), mask_sha256=base.digest(path),
                         mask_path=str(path.relative_to(ROOT)), rgb_sha256=registered_sha,
                         rgb_path=rec['ready_rgb_path'], source_sha256=rec['source_image_sha256']))
        images.append((view,rgb,mask,base.bounds(rec)))
    assert base.digest(classified) == digest and roster['frozen'] == fingerprint()
    assert len(rows) == sum(x['category']=='clear' for x in review.values())
    review_pages(directory, images)
    base.write_new(directory/'receipt.json', dict(rows=rows,forwards=forwards,
        seconds=time.monotonic()-started,classification_sha256=digest,frozen=roster['frozen']))
    print('Completed',len(rows),'enrolled views;',forwards,'forwards')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('screen','predict'))
    {'screen':screen,'predict':predict}[parser.parse_args().stage]()
