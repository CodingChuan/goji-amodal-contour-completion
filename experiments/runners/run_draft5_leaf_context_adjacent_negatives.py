#!/usr/bin/env python3
"""Teach the leaf-aware candidate to distinguish adjacent leaves from occlusion."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from experiments.runners.run_draft5_leaf_context_thin_blades import (BASE,REVIEW,SEED,SPLITS,blade,digest,input_roster,
    largest,model_loss,natural_check,predict,prepared,quantify,read_bound,texture_sources,write_json)
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT=BASE/'2026-11-08_run31_leaf_context_adjacent_leaf_negatives'
RUNS={n:next(BASE.glob(f'2026-11-08_run{n}_*')) for n in (18,22,26,27,28,29,30)}


def neighbor(rgb,reference,placement,chip,rng):
    points=np.argwhere(reference).astype(float);center=points.mean(axis=0);points-=center
    _,vectors=np.linalg.eigh(points.T@points)
    axial=vectors[:,1]*(-1 if vectors[0,1]>0 else 1); lateral=vectors[:,0]*rng.choice([-1,1])
    along,across=points@axial,points@lateral
    width=float(np.diff(np.percentile(across,[5,95]))[0])
    s=float(np.percentile(along,78 if placement=='neighbor_shoulder' else 52))
    edge=float(np.max(across[np.abs(along-s)<=max(2,0.13*width)]))
    yy,xx=np.ogrid[:256,:256];dy,dx=yy-center[0],xx-center[1]
    u=dy*axial[0]+dx*axial[1]-s
    v=dy*lateral[0]+dx*lateral[1]-edge-0.12*width+rng.uniform(-.02,.06)*width
    vein=(v+rng.uniform(-.45,.45)*u)/(0.17*width)
    leaf=(u/(0.58*width))**2+vein**2<=1
    leaf &= ~reference
    y,x=np.where(leaf)
    if not len(y):
        raise ValueError('neighbor blade falls outside the image')
    region=(slice(y.min(),y.max()+1),slice(x.min(),x.max()+1))
    patch=np.asarray(Image.fromarray(chip).resize((x.max()-x.min()+1,y.max()-y.min()+1),Image.Resampling.BICUBIC),dtype=float)
    patch=patch*rng.uniform(.67,1.20)+rng.uniform(-9,9)+8*np.exp(-18*vein[region]**2)[:,:,None]
    patch+=rng.normal(0,1.6,patch.shape)
    image=rgb.copy();inside=leaf[region];image[region][inside]=np.clip(patch[inside],0,255).astype(np.uint8)
    return image,reference,leaf


def examples(rows,ids,textures,seed,training):
    rng=np.random.default_rng(seed)
    specs=[('clear',0),('neighbor_side',0),('neighbor_shoulder',0)]+([('clear',0)] if training else [])
    specs.extend((k,r) for k,rs in (('side',(0.02,0.03,0.05,0.10,0.15)),('tip',(0.05,0.10,0.15))) for r in rs)
    for fid in ids:
        for side in ('left','right'):
            rgb=read_bound(rows[fid],side,'image');ref=largest(read_bound(rows[fid],side,'mask')>0)
            for location,rate in specs:
                chip=textures[rng.integers(len(textures))]
                if location.startswith('neighbor'):
                    image,seen,leaf=neighbor(rgb,ref,location,chip,rng)
                    assert not (leaf & ref).any() and np.array_equal(image[ref],rgb[ref])
                else:
                    image,seen,leaf=blade(rgb,ref,location,rate,chip,rng)
                yield f'{fid}_{side}',location,rate,image,seen,leaf,ref


def main():
    started=time.monotonic();OUT.mkdir(exist_ok=False)
    for path in ('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_adjacent_leaf_negatives.md',
                 'experiments/runners/run_draft5_leaf_context_adjacent_negatives.py','stereo_goji/draft5_leaf_context.py',
                 'experiments/runners/run_draft5_leaf_context_thin_blades.py',str(REVIEW.relative_to(ROOT))):
        target=OUT/'source_snapshot'/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/path,target)
    rows,fit,old=input_roster();exclude=set(fit+old)|{'2','7','399','495','481','276'}
    for path in RUNS.values():
        previous=json.loads((path/'selection.json').read_text())
        for key in ('fruit_ids','o2_fruit_ids','controlled_o1_fruit_ids','fresh_fruits','check_fruits'):
            exclude.update(previous.get(key,[]))
    with SPLITS.open(newline='',encoding='utf-8-sig') as handle:
        eligible=[row['fruit_id'] for row in csv.DictReader(handle) if row['split']=='train' and row['occlusion_grade']=='O1' and row['fruit_id'] not in exclude]
    check=sorted(eligible,key=lambda fid:hashlib.sha256(f'leaf-context-v1:{fid}'.encode()).hexdigest())[:12]
    assert len(check)==12 and not set(check)&exclude
    train_tex,test_tex,donors=texture_sources(rows)
    upstream=json.loads((RUNS[28]/'output_hashes.json').read_text());assert digest(RUNS[28]/'candidate.pt')==upstream['candidate.pt']
    write_json(OUT/'selection.json',{'train_fruits':fit,'check_fruits':check,'donors':donors,'prior_checkpoint_sha256':upstream['candidate.pt']})
    torch.set_num_threads(2);torch.manual_seed(SEED+301)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    device=torch.device('mps');model=LeafContextNet()
    model.load_state_dict(torch.load(RUNS[28]/'candidate.pt',map_location='cpu',weights_only=True));model.to(device)
    xx=[];yy=[]
    for _,_,_,img,seen,leaf,ref in examples(rows,fit,train_tex,SEED+301,True):
        x,y=prepared(img,seen,leaf,ref);xx.append(x);yy.append(y)
    data=torch.from_numpy(np.stack(xx));labels=torch.from_numpy(np.stack(yy));del xx,yy
    opt=torch.optim.AdamW(model.parameters(),lr=0.001);rng=np.random.default_rng(SEED+302);progress=[]
    for step in range(384):
        ids=rng.integers(len(data),size=12)
        x=data[ids].to(device=device,dtype=torch.float32)/255;y=labels[ids].to(device=device,dtype=torch.float32)
        opt.zero_grad(set_to_none=True);loss=model_loss(model(x),y);loss.backward();opt.step()
        if step%48==47:
            value=float(loss.detach().cpu());assert np.isfinite(value)
            progress.append({'updates':step+1,'loss':value,'elapsed_seconds':time.monotonic()-started});write_json(OUT/'progress.json',progress)
        if time.monotonic()-started>150:
            raise TimeoutError('training allocation exceeded')
    model.eval();torch.save(model.cpu().state_dict(),OUT/'candidate.pt');model.to(device)
    collected=[]
    with torch.no_grad():
        for name,location,rate,img,seen,_,ref in examples(rows,check,test_tex,SEED+337,False):
            full=predict(model,device,img,seen)
            collected.append({'view':name,'location':location,'rate':rate,**quantify(full,seen,ref)})
        groups=defaultdict(list)
        for item in collected:
            groups[f"{item['location']}_{item['rate']:.2f}"].append(item)
        stats={k:{'n':len(rr),'recovered':sum(r['recovered'] for r in rr),'false_fill':sum(r['added']>0 for r in rr if not r['rate']),
                  'mean_iou':float(np.mean([r['iou'] for r in rr]))} for k,rr in groups.items()}
        precision=sum(r['correct'] for r in collected)/max(1,sum(r['added'] for r in collected))
        controls=[v for key,v in stats.items() if key.startswith(('clear','neighbor'))]
        required=[v for k,v in stats.items() if k.startswith(('tip','side')) and k not in {'side_0.02','side_0.03'}]
        gate=precision>=.8 and all(v['false_fill']<=1 for v in controls) and all(v['recovered']/v['n']>=.9 for v in required)
        write_json(OUT/'controlled_cases.json',collected)
        if gate:
            from experiments.runners import run_draft5_leaf_context_thin_blades as original_review
            original_review.OUT=OUT
            field=natural_check(rows,model,device,json.loads(REVIEW.read_text()))
        else:
            field=[]
    write_json(OUT/'summary.json',{'groups':stats,'added_precision':precision,'controlled_gate_pass':gate,'natural':field,
                                  'elapsed_seconds':time.monotonic()-started,'updates':384})
    print('cases',len(collected),'gate',gate,'natural',len(field))


if __name__=='__main__':
    main()
