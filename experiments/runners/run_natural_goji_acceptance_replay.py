"""Replay the fixed light-occlusion cohort using the frozen contour candidate."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_natural_goji_target_contour_update as contour
from experiments.runners import run_natural_goji_visual_length_readout as length
from followup_candidate import refresh_source_mask
from stereo_goji.draft5_field_v6_data import load_frozen_weak_generator
from stereo_goji.natural_goji_target_core_lateral import separate_target_core_lateral

base = contour.base
OUT = base.pairs.BASE/'2026-11-08_run58_light_occlusion_acceptance_replay'
RESUME = base.pairs.BASE/'2026-11-08_run57_lateral_target_core'
RULES = ROOT/'docs/experiment_plans/natural_goji_light_visual_acceptance_v2.md'
PLAN = ROOT/'docs/experiment_plans/natural_goji_acceptance_replay_20261108.md'
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'


def roster():
    path = base.OUT/'source_screen/enrollment.json'
    enrollment = base.read_json(path)
    records = base.test_records()
    with base.SOURCE.open(encoding='utf-8-sig') as stream:
        source = {row['fruit_id']:row for row in csv.DictReader(stream) if row['split']=='test'}
    rows = []
    for view, item in enrollment.items():
        if item['status'] != 'light':
            continue
        fruit, side = view.split('_')
        record = records[fruit,side]
        assert record['ready_rgb_file_sha256'] == item['rgb_sha256']
        assert record['source_image_sha256'] == source[fruit][f'{side}_image_sha256']
        rows.append((view, record, source[fruit]))
    assert len(rows)==42
    return rows


def parents():
    old_path = contour.OUT/'diagnostic/receipt.json'
    resumed_path = RESUME/'diagnostic/receipt.json'
    old = base.read_json(old_path)
    resumed = base.read_json(resumed_path)
    assert resumed['parent_sha256']==base.digest(old_path)
    assert old['sources']==contour.hashes(ROOT/name for name in old['sources'])
    assert resumed['sources']==contour.hashes(ROOT/name for name in resumed['sources'])
    return old_path, resumed_path, old, resumed


def fingerprints():
    old, resumed, _, _ = parents()
    paths = [Path(__file__), RULES, PLAN, old, resumed, base.SOURCE, base.SPLIT, base.TEST_RGB,
             base.OUT/'source_screen/enrollment.json', Path(base.__file__),
             Path(length.__file__), ROOT/'stereo_goji/visible_mask.py',
             ROOT/'stereo_goji/draft5_field_v6_data.py',
             ROOT/'stereo_goji/draft5_leaf_split_recovery.py',
             ROOT/'stereo_goji/draft5_natural_leaf_fragment.py',
             ROOT/'stereo_goji/draft5_natural_leaf_fragment_dual_evidence.py',
             ROOT/'stereo_goji/natural_goji_dual_stream_leaf.py',
             ROOT/'stereo_goji/draft5_bilateral_local_tangent_leaf_rescue.py']
    return contour.hashes(paths)


def photo_crop(record, shape):
    l,t,r,b = record['preprocessing']['candidate_bbox_xyxy_exclusive']
    w,h = shape
    return max(l-40,0),max(t-40,0),min(r+40,w),min(b+40,h)


def screen():
    out = OUT/'source_screen'
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i,(view, rec, _) in enumerate(roster()):
        full = base.open_bound(ROOT/rec['source_image_path'],rec['source_image_sha256'],'RGB')
        h,w = full.shape[:2]
        l,t,r,b = rec['preprocessing']['candidate_bbox_xyxy_exclusive']
        assert 0<=l<r<=w and 0<=t<b<=h
        if i%7==0:
            page = Image.new('RGB',(1400,310),'#edf1f5')
            draw = ImageDraw.Draw(page)
        x = 200*(i%7)
        font = ImageFont.truetype(FONT,20)
        draw.text((x+12,6),view,font=font,fill='#213445')
        base.place(page,full,x,34,200,260,photo_crop(rec,(w,h)))
        if i%7==6:
            page.save(out/f'original_{i//7+1:02d}.png')
        rows.append(dict(view=view,source_image_path=rec['source_image_path'],
                         source_image_sha256=rec['source_image_sha256'],
                         ready_image_sha256=rec['ready_rgb_file_sha256'],
                         target_margin_px=[l,t,w-r,h-b]))
    base.write_new(out/'roster.json',dict(rows=rows,frozen=fingerprints(),role='revealed_regression'))
    print(len(rows),'source photos frozen for visual validity screen')


class Predictor(contour.Predictor):
    @torch.no_grad()
    def complete(self, rgb, raw, seen, probability, roi):
        associated, fragment = contour.associate_across_rgb_leaf(rgb,raw,seen,roi)
        if fragment:
            seen, removed = separate_target_core_lateral(seen,associated)
            fragment['attachment_trimmed_pixels'] = removed
            probability = None
        if probability is None:
            probability = base.predict_probability(self.leaf,self.device,rgb,seen)
        mask, outline, routes = contour.propose(rgb,seen,raw,probability)
        mask, _, arcs = contour.propose_arc(rgb,seen,probability,mask,outline)
        return seen, mask, [*routes,*arcs], fragment


def prior_outputs():
    _, _, old, resumed = parents()
    reusable = {row['view']:(contour.OUT/'diagnostic',row) for row in old['rows']}
    for row in resumed['rows']:
        reusable[row['view']] = RESUME/'diagnostic',row
    return reusable


@torch.no_grad()
def replay():
    started = time.monotonic()
    screen_dir = OUT/'source_screen'
    frozen = base.read_json(screen_dir/'roster.json')
    enrollment = base.read_json(screen_dir/'validity.json')
    assert frozen['frozen']==fingerprints()
    assert enrollment['roster_sha256']==base.digest(screen_dir/'roster.json')
    validity = {row['view']:row for row in enrollment['rows']}
    assert set(validity)=={row['view'] for row in frozen['rows']}
    assert all(row['status'] in {'valid','invalid'} and row['reason'] for row in validity.values())
    previous = prior_outputs()
    predictor = Predictor()
    generator, generator_sha, _, snapshot_sha = load_frozen_weak_generator(ROOT/'stereo_goji/visible_mask.py')
    out = OUT/'predictions'
    out.mkdir(exist_ok=False)
    rows, panels = [], []
    for i,(view,rec,source) in enumerate(roster()):
        if time.monotonic()-started > 180:
            raise TimeoutError('replay time limit exceeded')
        if validity[view]['status']=='invalid':
            rows.append(dict(view=view,status='invalid',reason=validity[view]['reason']))
            continue
        rgb = base.ready_rgb(rec)
        mask = None
        provenance = {}
        routes, fragment = [], None
        if view in previous:
            folder,row = previous[view]
            file = folder/f'{view}.png'
            mask = base.open_bound(file,row['mask_sha256'],'L')>0
            provenance = {'kind':'hash_reuse','path':str(file.relative_to(ROOT))}
        else:
            side = view.split('_')[1]
            raw_rgb = base.open_bound(ROOT/rec['source_image_path'],rec['source_image_sha256'],'RGB')
            weak = base.open_bound(ROOT/source[f'{side}_mask_path'],source[f'{side}_mask_sha256'],'L')
            meta = rec['preprocessing']
            if not np.isin(weak,(0,255)).all():
                raise ValueError(f'non-binary weak input: {view}')
            revised, route = refresh_source_mask(raw_rgb,weak,meta['candidate_bbox_xyxy_exclusive'],generator)
            raw = base.crop_mask(revised,meta)
            roi = np.asarray(base.bounds(rec)) + (10,10,-10,-10)
            provenance = {'kind':'source_inference','input_route':route,'weak_sha256':source[f'{side}_mask_sha256']}
            try:
                _, mask, routes, fragment = predictor.predict(rgb,raw,roi)
            except (ValueError, RuntimeError, ArithmeticError) as error:
                provenance['error'] = str(error)
        record = dict(view=view,status='predicted',input=provenance,actions=routes,fragment=fragment,
                      image_path=rec['ready_rgb_path'],image_sha256=rec['ready_rgb_file_sha256'],
                      display_crop_xyxy=base.bounds(rec))
        if mask is None or ndimage.label(mask)[1]!=1 or not np.array_equal(mask,ndimage.binary_fill_holes(mask)):
            record.update(status='failed_prediction')
            mask = np.zeros(rgb.shape[:2],dtype=bool)
        else:
            target = out/f'{view}.png'
            if provenance['kind']=='hash_reuse':
                shutil.copyfile(ROOT/provenance['path'],target)
            else:
                Image.fromarray(mask.astype(np.uint8)*255).save(target)
            record.update(mask_path=str(target.relative_to(ROOT)),mask_sha256=base.digest(target))
        rows.append(record)
        panels.append((view,rgb,mask,rec))
    for index in range(0,len(panels),6):
        page = Image.new('RGB',(1440,660),'#edf1f5')
        draw = ImageDraw.Draw(page)
        font = ImageFont.truetype(FONT,20)
        for j,(view,rgb,mask,rec) in enumerate(panels[index:index+6]):
            ox, oy = (j%3)*480,(j//3)*330
            draw.text((ox+9,oy+7),view,font=font,fill='#213445')
            overlay = rgb.copy()
            overlay[mask&~ndimage.binary_erosion(mask)] = (25,232,246)
            for k,image in enumerate((rgb,overlay,mask.astype(np.uint8)*255)):
                base.place(page,image,ox+k*160,oy+35,160,283,base.bounds(rec))
        page.save(out/f'review_{index//6+1:02d}.png')
    base.write_new(out/'receipt.json',dict(rows=rows,role='revealed_regression',
                   validity_sha256=base.digest(screen_dir/'validity.json'),
                   frozen=fingerprints(),generator_sha256=generator_sha,
                   generator_snapshot_sha256=snapshot_sha,seconds=time.monotonic()-started))
    print(len(rows),'rows;',sum(row['status']=='predicted' for row in rows),'closed masks;',
          sum(row.get('input',{}).get('kind')=='hash_reuse' for row in rows),'hash reuses')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('screen','replay'))
    {'screen':screen,'replay':replay}[parser.parse_args().stage]()
