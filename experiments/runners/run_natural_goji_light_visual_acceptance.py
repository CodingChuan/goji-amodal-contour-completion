"""Integration, original-image enrollment, and inference for a locked visual test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from experiments.runners.run_draft5_natural_light_leaf_only_training import full_probability, pairs, preflight
from experiments.runners.run_draft5_natural_light_leaf_red_calibration import OUT as RUN44, load_model
from stereo_goji.draft5_leaf_split_recovery import recover_leaf_split_fruit
from stereo_goji.draft5_natural_leaf_fragment_dual_evidence import associate_with_dual_evidence
from stereo_goji.natural_goji_dual_stream_leaf import NaturalGojiDualStreamLeaf

DEV = ROOT/'work/temp/natural_light_leaf/outline_guides/automatic_visual_regression'
OUT = pairs.BASE/'2026-11-08_run48_natural_light_visual_acceptance'
RUN47 = pairs.BASE/'2026-11-08_run47_real_dual_stream_leaf_preflight'
TEST_RGB = ROOT/'data/metadata/draft5_application_test_v4/test_view_receipts.jsonl'
SOURCE = ROOT/'data/processed/draft5_field_v5/fruit_manifest.csv'
SPLIT = ROOT/'data/splits/draft5_field_v5/split_assignments.csv'
PLAN = ROOT/'docs/experiment_plans/natural_goji_light_visual_acceptance.md'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_new(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,indent=2,ensure_ascii=False)
        stream.write('\n')


def open_bound(path, expected, mode):
    if digest(path) != expected:
        raise ValueError(f'input hash mismatch: {path}')
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def predict_probability(model, device, rgb, mask):
    data, box = preflight.prepared(rgb,mask)
    x = torch.from_numpy(data[None].copy()).to(device,dtype=torch.float32)/255
    return full_probability(model(x)[0,0].sigmoid().cpu().numpy(),box)


def load_checkpoint(directory):
    path = directory/'candidate.pt'
    expected = read_json(directory/'output_hashes.json')['candidate.pt']
    if digest(path) != expected:
        raise ValueError(f'checkpoint hash mismatch: {path}')
    return torch.load(path,map_location='cpu',weights_only=True)


class Predictor:
    def __init__(self):
        sys.path.insert(0,str(DEV))
        from automatic_candidate import propose
        self.propose = propose
        torch.set_num_threads(2)
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable')
        self.device = torch.device('mps')
        self.association = load_model(load_checkpoint(RUN44), self.device)
        weights = load_checkpoint(RUN47)
        prefix = 'baseline.'
        self.leaf = NaturalGojiDualStreamLeaf(
            {key[len(prefix):]: val for key,val in weights.items() if key.startswith(prefix)})
        self.leaf.load_state_dict(weights)
        self.leaf.eval().to(self.device)

    @torch.no_grad()
    def __call__(self,rgb,raw):
        original = recover_leaf_split_fruit(rgb,raw)
        first = predict_probability(self.association,self.device,rgb,original.visible)
        seen = associate_with_dual_evidence(rgb,raw,first,original)
        probability = predict_probability(self.leaf,self.device,rgb,seen)
        predicted, _, routes = self.propose(rgb,seen,raw,probability)
        return seen,predicted,routes


def fingerprint():
    base = DEV.parent
    files = (Path(__file__), PLAN, DEV/'automatic_candidate.py', DEV/'probe_geometry.py',
             base/'seam_development_v3/candidate.py',base/'smooth_side_profiles.py',
             RUN44/'candidate.pt',RUN47/'candidate.pt')
    return {str(p.relative_to(ROOT)):digest(p) for p in files}


def integrate():
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    predictor = Predictor()
    rows,_,_ = pairs.input_roster()
    cases = []
    previous = read_json(DEV/'development_v1/receipt.json')
    for row in previous:
        if time.monotonic()-started>88:
            raise TimeoutError('integration budget exceeded')
        view = row['view']
        fruit,side = view.split('_')
        source = rows[fruit]
        rgb = pairs.read_bound(source,side,'image')
        raw = pairs.read_bound(source,side,'mask')>0
        with np.load(DEV/'bound_inputs'/f'{view}.npz',allow_pickle=False) as stored:
            seen_expected = stored['seen']
        seen,mask,actions = predictor(rgb,raw)
        reference = open_bound(DEV/'development_v1'/f'{view}_auto.png',row['output_sha256'],'L')>0
        cases.append(dict(view=view,seen_reproduced=bool(np.array_equal(seen,seen_expected)),
                          contour_reproduced=bool(np.array_equal(mask,reference)),actions=actions))
    complete = all(r['seen_reproduced'] and r['contour_reproduced'] for r in cases)
    write_new(OUT/'integration.json',dict(pass_all=complete,cases=cases,frozen=fingerprint(),
                                         elapsed_seconds=time.monotonic()-started))
    print('Integrated source path',sum(r['contour_reproduced'] for r in cases), '/',len(cases))
    if not complete:
        raise RuntimeError('source path does not reproduce development results')


def test_records():
    with SPLIT.open(encoding='utf-8-sig') as f:
        ids = {r['fruit_id'] for r in csv.DictReader(f) if r['split']=='test' and r['occlusion_grade']=='O2'}
    lines = (json.loads(line) for line in TEST_RGB.read_text().splitlines())
    refs = {(str(r['fruit_id']),r['view']):r for r in lines if str(r['fruit_id']) in ids}
    assert len(ids)==25 and len(refs)==50
    return refs


def bounds(row):
    meta = row['preprocessing']
    x0,y0,_,_ = meta['crop_xyxy_source_pixels']
    x1,y1,x2,y2 = meta['candidate_bbox_xyxy_exclusive']
    ratio = meta['output_size']/meta['context_size']
    return (int((x1-x0)*ratio)-10,int((y1-y0)*ratio)-10,
            int((x2-x0)*ratio)+10,int((y2-y0)*ratio)+10)


def ready_rgb(row):
    return open_bound(ROOT/row['ready_rgb_path'],row['ready_rgb_file_sha256'],'RGB')


def crop_mask(mask,meta):
    left,top,right,bottom = meta['crop_xyxy_source_pixels']
    return np.asarray(Image.fromarray(mask).crop((left,top,right,bottom)).resize(
        (meta['output_size'],)*2,Image.Resampling.NEAREST))>0


def place(sheet,data,x,y,w,h,crop):
    image = Image.fromarray(data).crop(crop)
    scale = min(w/image.width,h/image.height)
    image = image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.NEAREST)
    sheet.paste(image,(x+(w-image.width)//2,y))


def screen():
    integration = read_json(OUT/'integration.json')
    assert integration['pass_all'] and integration['frozen']==fingerprint()
    records = test_records()
    folder = OUT/'source_screen'
    folder.mkdir(exist_ok=False)
    roster=[]
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',21)
    for i,((fruit,side),row) in enumerate(sorted(records.items(),key=lambda x:(int(x[0][0]),x[0][1]))):
        view=f'{fruit}_{side}'
        if i%10==0:
            sheet = Image.new('RGB',(1000,600),'#edf1f5')
            draw = ImageDraw.Draw(sheet)
        x,y=200*(i%5),300*((i%10)//5)
        draw.text((x+12,y+8),view,font=font,fill='#263142')
        place(sheet,ready_rgb(row),x,y+38,200,252,bounds(row))
        if i%10==9:
            sheet.save(folder/f'original_{i//10+1}.png')
        roster.append(dict(view=view,rgb_sha256=row['ready_rgb_file_sha256']))
    write_new(folder/'original_roster.json',roster)
    print(len(roster),'RGB originals screened without prediction')


def run():
    started = time.monotonic()
    integration=read_json(OUT/'integration.json')
    assert integration['pass_all'] and integration['frozen']==fingerprint()
    plan=read_json(OUT/'source_screen/enrollment.json')
    roster=read_json(OUT/'source_screen/original_roster.json')
    by_view={r['view']:r for r in roster}
    assert set(by_view)==set(plan)
    selected=[r for r in roster if plan[r['view']]['status']=='light']
    assert selected
    with SOURCE.open(encoding='utf-8-sig') as stream:
        source={r['fruit_id']:r for r in csv.DictReader(stream) if r['split']=='test'}
    records=test_records()
    dest=OUT/'automatic_predictions'
    dest.mkdir(exist_ok=False)
    write_new(dest/'enrollment_binding.json',dict(roster=selected,source_review_sha256=digest(OUT/'source_screen/enrollment.json')))
    predictor=Predictor()
    results=[]
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
    for i,item in enumerate(selected):
        if time.monotonic()-started>118:
            raise TimeoutError('independent inference budget exceeded')
        view=item['view']
        fruit,side=view.split('_')
        rec=records[(fruit,side)]
        assert rec['ready_rgb_file_sha256']==item['rgb_sha256']
        raw=source[fruit]
        rgb=ready_rgb(rec)
        if i%4==0:
            sheet=Image.new('RGB',(900,1120),'#edf1f5')
            draw=ImageDraw.Draw(sheet)
        try:
            weak=open_bound(ROOT/raw[f'{side}_mask_path'],raw[f'{side}_mask_sha256'],'L')
            if not np.isin(weak,[0,255]).all():
                raise ValueError('input mask is not binary')
            mask_input=crop_mask(weak,rec['preprocessing'])
            _,mask,actions=predictor(rgb,mask_input)
            if ndimage.label(mask)[1]!=1 or not np.array_equal(mask,ndimage.binary_fill_holes(mask)):
                raise ValueError('outline is not single solid region')
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            results.append(dict(view=view,status='failed',reason=str(exc)))
            mask=np.zeros(rgb.shape[:2],dtype=bool)
        else:
            file=dest/f'{view}.png'
            Image.fromarray(mask.astype(np.uint8)*255).save(file)
            results.append(dict(view=view,status='predicted',mask_sha256=digest(file),actions=actions))
        overlay=rgb.copy()
        overlay[mask&~ndimage.binary_erosion(mask)]=(30,240,252)
        for j,(title,image) in enumerate([('Original',rgb),('Automatic outline',overlay),('Mask',mask.astype(np.uint8)*255)]):
            x,y=j*300,(i%4)*280
            draw.text((x+8,y+7),f'{view} | {title}',font=font,fill='#213449')
            place(sheet,image,x,y+35,300,234,bounds(rec))
        if i%4==3 or i==len(selected)-1:
            sheet.save(dest/f'review_{i//4+1}.png')
    write_new(dest/'prediction_receipt.json',dict(rows=results,frozen=fingerprint(),elapsed_seconds=time.monotonic()-started))
    print(len(results),'fixed independent views,',sum(r['status']=='predicted' for r in results),'solid automatic outputs')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['integrate','screen','run'])
    {'integrate':integrate,'screen':screen,'run':run}[parser.parse_args().stage]()
