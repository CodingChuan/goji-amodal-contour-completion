#!/usr/bin/env python3
"""Evaluate the unchanged leaf-recovery route beyond the development views."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from experiments.runners.run_draft5_shoulder_cap_batch_trial import MANIFEST, digest, read_bound, write_json
from stereo_goji.draft5_leaf_split_finish import finish_leaf_split
from stereo_goji.draft5_leaf_split_recovery import recover_leaf_split_fruit

BASE = ROOT/'experiments/results/draft5_contour_endpoint_v1'
OUT = BASE/'2026-11-08_run22_leaf_coverage_trial'
SPLITS = ROOT/'data/splits/draft5_field_v5/split_assignments.csv'
RUN18 = BASE/'2026-11-08_run18_shoulder_cap_batch_trial/selection.json'
REVIEW = ROOT/'docs/experiment_audits/draft5_contour_endpoint_v1/leaf_coverage_original_image_review.json'


def roster():
    excluded = {'2','7','399','495','481','276'} | set(json.loads(RUN18.read_text())['fruit_ids'])
    with SPLITS.open(newline='',encoding='utf-8-sig') as f:
        grades = {r['fruit_id']: r['occlusion_grade'] for r in csv.DictReader(f) if r['split']=='train'}
    with MANIFEST.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split']=='train' and r['fruit_id'] not in excluded]
    rows.sort(key=lambda r: hashlib.sha256(f"leaf-coverage-v1:{r['fruit_id']}".encode()).hexdigest())
    return [r for r in rows if grades[r['fruit_id']]=='O2'],[r for r in rows if grades[r['fruit_id']]=='O1'][:12]


def view_rows(rows):
    for row in rows:
        for side in ('left','right'):
            yield f"{row['fruit_id']}_{side}",read_bound(row,side,'image'),read_bound(row,side,'mask')>0


def crop_box(mask):
    points = np.argwhere(mask)
    if not len(points):
        return (0,0,mask.shape[1],mask.shape[0])
    y0,x0 = np.maximum(points.min(axis=0)-12,0)
    y1,x1 = np.minimum(points.max(axis=0)+13,mask.shape)
    return (x0,y0,x1,y1)


def preview(path, natural):
    sheet = Image.new('RGB',(1080,1000),'#f5f7f9')
    draw = ImageDraw.Draw(sheet)
    for i,(name,rgb,mask) in enumerate(view_rows(natural[:12])):
        x,y = (i%6)*180,(i//6)*250
        image = ImageOps.contain(Image.fromarray(rgb).crop(crop_box(mask)),(172,222))
        draw.text((x+5,y+5),name,fill='#252f40')
        sheet.paste(image,(x+(180-image.width)//2,y+23))
    sheet.save(path)


def occluded(rgb, reference, location, rate):
    coords = np.argwhere(reference).astype(float)
    center = coords.mean(axis=0)
    centered = coords-center
    _, axes = np.linalg.eigh(centered.T @ centered)
    axial = axes[:,1] * (-1 if axes[0,1]>0 else 1)
    lateral = np.array([axial[1],-axial[0]])
    u,v = centered @ axial,centered @ lateral
    low,mid,high = np.percentile(v,[5,50,95]); width = float(high-low)
    y,x = np.ogrid[:reference.shape[0],:reference.shape[1]]
    a = (y-center[0])*axial[0]+(x-center[1])*axial[1]
    b = (y-center[0])*lateral[0]+(x-center[1])*lateral[1]
    if location=='tip':
        score = ((a-np.percentile(u,85))/(0.20*width))**2+((b-mid)/(0.80*width))**2
    else:
        score = ((a-np.median(u))/(0.48*width))**2+((b-high)/(0.30*width))**2
    indices = np.flatnonzero(reference)
    wanted = max(1,round(len(indices)*rate))
    ranking = indices[np.argsort(score.ravel()[indices],kind='stable')]
    area = score <= score.ravel()[ranking[wanted-1]]
    area.ravel()[ranking[wanted:]] = False
    changed = rgb.copy()
    changed[area] = (65,102,35)
    return changed,reference & ~area,reference & area


def predict(rgb, mask):
    result = recover_leaf_split_fruit(rgb,mask)
    if result.status=='connected':
        finished = finish_leaf_split(result.visible,result.bridge)
        full = finished.silhouette | result.silhouette
        if ndimage.label(full)[1]!=1 or (full & ~result.visible).sum()/full.sum()>0.25:
            full = result.silhouette
    else:
        full = result.visible
    if not np.all(full[result.visible]):
        raise RuntimeError('visible selected component lost during completion')
    return result,full


def metrics(rows):
    if not rows:
        return {'n':0}
    return {'n':len(rows),'successful':sum(row['successful'] for row in rows),
            'accepted_association':sum(row['status']=='connected' for row in rows),
            'mean_visible_recall':float(np.mean([row['visible_recall'] for row in rows])),
            'mean_hidden_recall':float(np.mean([row['hidden_recall'] for row in rows])),
            'mean_iou':float(np.mean([row['iou'] for row in rows])),
            'reasons':dict(Counter(row['status'] for row in rows))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview',type=Path)
    args = parser.parse_args()
    natural,controlled = roster()
    if args.preview:
        preview(args.preview,natural)
        return
    started = time.monotonic()
    review = json.loads(REVIEW.read_text())
    expected = {f"{row['fruit_id']}_{side}" for row in natural[:12] for side in ('left','right')}
    assert set(review)==expected
    OUT.mkdir(exist_ok=False)
    for path in ('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_split_generalization_trial.md',
                 str(REVIEW.relative_to(ROOT)), 'experiments/runners/run_draft5_leaf_coverage_trial.py',
                 'stereo_goji/draft5_leaf_split_recovery.py','stereo_goji/draft5_leaf_split_finish.py',
                 'stereo_goji/draft5_shoulder_tangent_cap.py','stereo_goji/draft5_automatic_contour.py'):
        dest = OUT/'source_snapshot'/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/path,dest)
    write_json(OUT/'selection.json',{'v8_manifest_sha256':digest(MANIFEST),'split_sha256':digest(SPLITS),
                                     'o2_fruit_ids':[row['fruit_id'] for row in natural],
                                     'controlled_o1_fruit_ids':[row['fruit_id'] for row in controlled]})
    natural_rows = []
    for name,rgb,mask in view_rows(natural):
        result,full = predict(rgb,mask)
        natural_rows.append({'view':name,'status':result.status,'visible_added_to_primary':int(result.visible.sum()-np.bincount(ndimage.label(mask)[0][mask]).max()),
                             'added_pixels':int((full & ~result.visible).sum()),'original_image_review':review.get(name)})
        if result.status=='connected':
            path = OUT/'natural_connected'/name
            path.mkdir(parents=True)
            Image.fromarray(full.astype(np.uint8)*255).save(path/'completed.png')
            Image.fromarray(result.visible.astype(np.uint8)*255).save(path/'visible.png')
    write_json(OUT/'natural_views.json',natural_rows)
    cases = []
    for name,rgb,mask in view_rows(controlled):
        labeled,_ = ndimage.label(mask)
        sizes = np.bincount(labeled[mask]); sizes[0]=0
        reference = labeled==sizes.argmax()
        for location in ('tip','side'):
            for rate in (0.05,0.10,0.15):
                image,seen,hidden = occluded(rgb,reference,location,rate)
                result,full = predict(image,seen)
                cases.append({'view':name,'location':location,'nominal_rate':rate,
                              'actual_rate':float(hidden.sum()/reference.sum()),'visible_components':ndimage.label(seen)[1],
                              'status':result.status,'successful':bool(result.status=='connected' and np.any(full & hidden)),
                              'visible_recall':float((full & seen).sum()/seen.sum()),
                              'hidden_recall':float((full & hidden).sum()/hidden.sum()),
                              'iou':float((full & reference).sum()/(full | reference).sum())})
    write_json(OUT/'controlled_cases.json',cases)
    groups = {location:{str(rate):metrics([row for row in cases if row['location']==location and row['nominal_rate']==rate])
                        for rate in (0.05,0.10,0.15)} for location in ('tip','side')}
    topology = {key:metrics([row for row in cases if (row['visible_components']>1)==split])
                for key,split in [('split',True),('still_connected',False)]}
    reviews = {label:dict(Counter(row['status'] for row in natural_rows if row['original_image_review']==label))
               for label in sorted(set(review.values()))}
    write_json(OUT/'summary.json',{'natural_o2_views':len(natural_rows),'natural_status':dict(Counter(row['status'] for row in natural_rows)),
                                  'natural_review_status':reviews,'controlled_groups':groups,'controlled_topology':topology,
                                  'controlled_total':metrics(cases),'elapsed_seconds':time.monotonic()-started})
    print('natural views',len(natural_rows),'controlled cases',len(cases))


if __name__=='__main__':
    main()
