#!/usr/bin/env python3
"""Mix observed leaf pixels with synthetic hidden-fruit training."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from experiments.runners.run_draft5_leaf_context_adjacent_negatives import (BASE,REVIEW,SEED,SPLITS,
    examples,input_roster,model_loss,natural_check,predict,prepared,quantify,read_bound,texture_sources,digest,write_json)
from experiments.runners.run_draft5_leaf_context_preflight import crop_for,SIDE
from experiments.runners.run_draft5_leaf_coverage_trial import roster
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT=BASE/'2026-11-08_run32_leaf_context_real_supervision'
PRIOR=BASE/'2026-11-08_run31_leaf_context_adjacent_leaf_negatives'
POLYGONS=ROOT/'docs/experiment_audits/draft5_contour_endpoint_v1/leaf_real_training_polygons.json'


def real_examples(rows,donors):
    natural,_=roster()
    donor_ids={d['view'].split('_')[0] for d in donors}
    no_overlap={name.split('_')[0] for name in json.loads(REVIEW.read_text())} | donor_ids
    fit=[row['fruit_id'] for row in natural[26:] if row['fruit_id'] not in no_overlap][:6]
    polygons=json.loads(POLYGONS.read_text())
    assert set(polygons)=={f'{fid}_{side}' for fid in fit for side in ('left','right')}
    items=[];records=[]
    for name,points in polygons.items():
        fid,side=name.split('_');rgb=read_bound(rows[fid],side,'image');seen=read_bound(rows[fid],side,'mask')>0
        r,g,b=rgb.astype(int).transpose(2,0,1)
        red=(r-g>=18)&(r-b>=10)
        marked=Image.new('L',(256,256));ImageDraw.Draw(marked).polygon(list(map(tuple,points)),fill=1)
        positive=ndimage.binary_erosion(np.asarray(marked)>0,iterations=2) & ~red
        negative=seen & red & ~positive
        box=crop_for(seen);x,_=prepared(rgb,seen)
        def scaled(mask):
            return np.asarray(Image.fromarray(mask.astype(np.uint8)).crop(box).resize((SIDE,SIDE),Image.Resampling.NEAREST))
        p,n=scaled(positive),scaled(negative)
        if not p.any() or not n.any():
            raise ValueError(f'no reliable real positive or negative pixels after cropping: {name}')
        items.append((x,p,n));records.append({'view':name,'leaf_pixels':int(p.sum()),'visible_fruit_pixels':int(n.sum()),
                                             'image_sha256':rows[fid][f'{side}_image_sha256']})
    return [torch.from_numpy(np.stack(a)) for a in zip(*items)],records


def main():
    started=time.monotonic();OUT.mkdir(exist_ok=False)
    for path in ('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_real_leaf_supervision.md',
                 'experiments/runners/run_draft5_leaf_context_real_supervision.py','stereo_goji/draft5_leaf_context.py',
                 str(POLYGONS.relative_to(ROOT)),str(REVIEW.relative_to(ROOT)),
                 'experiments/runners/run_draft5_leaf_context_adjacent_negatives.py'):
        p=OUT/'source_snapshot'/path;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/path,p)
    rows,fit,old=input_roster();exclude=set(fit+old)|{'2','7','399','495','481','276'}
    for number in (18,22,26,27,28,29,30,31):
        previous=json.loads((next(BASE.glob(f'2026-11-08_run{number}_*'))/'selection.json').read_text())
        for key in ('fruit_ids','o2_fruit_ids','controlled_o1_fruit_ids','fresh_fruits','check_fruits'):
            exclude.update(previous.get(key,[]))
    with SPLITS.open(newline='',encoding='utf-8-sig') as f:
        eligible=[r['fruit_id'] for r in csv.DictReader(f) if r['split']=='train' and r['occlusion_grade']=='O1' and r['fruit_id'] not in exclude]
    check=sorted(eligible,key=lambda fid:hashlib.sha256(f'leaf-context-v1:{fid}'.encode()).hexdigest())[:12]
    assert len(check)==12 and not set(check)&exclude
    train_tex,test_tex,donors=texture_sources(rows)
    (real_x,real_y,real_negative),partial=real_examples(rows,donors)
    inv=json.loads((PRIOR/'output_hashes.json').read_text());assert digest(PRIOR/'candidate.pt')==inv['candidate.pt']
    write_json(OUT/'selection.json',{'train_fruits':fit,'check_fruits':check,'partial_natural_supervision':partial,
                                     'donors':donors,'prior_checkpoint_sha256':inv['candidate.pt']})
    torch.set_num_threads(2);torch.manual_seed(SEED+389)
    if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    device=torch.device('mps');model=LeafContextNet()
    model.load_state_dict(torch.load(PRIOR/'candidate.pt',map_location='cpu',weights_only=True));model.to(device)
    inputs=[];targets=[]
    for _,_,_,image,seen,leaf,ref in examples(rows,fit,train_tex,SEED+389,True):
        x,y=prepared(image,seen,leaf,ref);inputs.append(x);targets.append(y)
    inputs=torch.from_numpy(np.stack(inputs));targets=torch.from_numpy(np.stack(targets))
    opt=torch.optim.AdamW(model.parameters(),lr=0.0007);rng=np.random.default_rng(SEED+390);progress=[]
    for step in range(384):
        i=rng.integers(len(inputs),size=12);j=rng.integers(len(real_x),size=4)
        image=torch.cat((inputs[i],real_x[j])).to(device=device,dtype=torch.float32)/255
        target=targets[i].to(device=device,dtype=torch.float32)
        p,n=(m[j].to(device=device,dtype=torch.float32) for m in (real_y,real_negative))
        opt.zero_grad(set_to_none=True);z=model(image);real=z[12:,0]
        loss=model_loss(z[:12],target)+.35*((F.softplus(-real)*p).sum()/p.sum()+(F.softplus(real)*n).sum()/n.sum())/2
        loss.backward();opt.step()
        if step%48==47:
            value=float(loss.detach().cpu());assert np.isfinite(value)
            progress.append({'updates':step+1,'loss':value,'elapsed_seconds':time.monotonic()-started});write_json(OUT/'progress.json',progress)
        if time.monotonic()-started>150:raise TimeoutError('training allocation exceeded')
    model.eval();torch.save(model.cpu().state_dict(),OUT/'candidate.pt');model.to(device)
    results=[]
    with torch.no_grad():
        for name,location,rate,img,seen,_,ref in examples(rows,check,test_tex,SEED+411,False):
            result=predict(model,device,img,seen)
            results.append({'view':name,'location':location,'rate':rate,**quantify(result,seen,ref)})
        groups=defaultdict(list)
        for row in results:
            groups[f"{row['location']}_{row['rate']:.2f}"].append(row)
        stats={k:{'n':len(rr),'recovered':sum(r['recovered'] for r in rr),'false_fill':sum(r['added']>0 for r in rr if not r['rate']),
                  'mean_iou':float(np.mean([r['iou'] for r in rr]))} for k,rr in groups.items()}
        precision=sum(r['correct'] for r in results)/max(1,sum(r['added'] for r in results))
        controls=[v for k,v in stats.items() if k.startswith(('clear','neighbor'))]
        required=[v for k,v in stats.items() if k.startswith(('tip','side')) and k not in {'side_0.02','side_0.03'}]
        gate=precision>=.8 and all(v['false_fill']<=1 for v in controls) and all(v['recovered']/v['n']>=.9 for v in required)
        write_json(OUT/'controlled_cases.json',results)
        if gate:
            from experiments.runners import run_draft5_leaf_context_thin_blades as reviewer
            reviewer.OUT=OUT
            field=natural_check(rows,model,device,json.loads(REVIEW.read_text()))
        else:field=[]
    write_json(OUT/'summary.json',{'groups':stats,'added_precision':precision,'controlled_gate_pass':gate,'natural':field,
                                  'elapsed_seconds':time.monotonic()-started,'updates':384})
    print('cases',len(results),'gate',gate,'natural',len(field))


if __name__=='__main__':
    main()
