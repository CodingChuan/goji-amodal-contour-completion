#!/usr/bin/env python3
"""Evaluate a leaf-context repair with elongated blades and tiny side gaps."""

from collections import defaultdict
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
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from experiments.runners.run_draft5_leaf_context_preflight import (BASE,RUN22,SEED,SPLITS,cover,digest,input_roster,
    largest,model_loss,postprocess,prepared,quantify,read_bound,texture_sources,write_json)
from experiments.runners.run_draft5_leaf_coverage_trial import roster
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT=BASE/'2026-11-08_run28_leaf_context_thin_blades'
RUN26=BASE/'2026-11-08_run26_leaf_context_preflight'
RUN27=BASE/'2026-11-08_run27_leaf_context_response_gate'
REVIEW=ROOT/'docs/experiment_audits/draft5_contour_endpoint_v1/leaf_context_thin_blades_original_review.json'


def blade(rgb,reference,location,rate,chip,rng):
    if not rate or rng.random()<0.30:
        return cover(rgb,reference,location,rate,chip,rng)
    p=np.argwhere(reference).astype(float); center=p.mean(axis=0); p-=center
    _,axis=np.linalg.eigh(p.T@p)
    a=axis[:,1]*(-1 if axis[0,1]>0 else 1); b=np.array([a[1],-a[0]])
    width=float(np.diff(np.percentile(p@b,[5,95]))[0])
    y,x=np.ogrid[:256,:256]; dy,dx=y-center[0],x-center[1]
    u=dy*a[0]+dx*a[1]; v=dy*b[0]+dx*b[1]
    sign=rng.choice([-1,1]); skew=rng.uniform(-0.58,0.58)
    if location=='side':
        u=u-np.percentile(p@a,rng.uniform(31,73))
        v=sign*v-np.percentile(sign*(p@b),97)-0.18*width
        along=u/(1.06*width); across=(v+skew*u)/(0.19*width)
    else:
        u=u-np.percentile(p@a,rng.uniform(81,92))
        v=v-np.median(p@b)
        along=v/(1.07*width); across=(u+skew*v)/(0.17*width)
    score=along**2+across**2
    points=np.flatnonzero(reference); count=max(1,round(rate*len(points)))
    ordered=points[np.argsort(score.ravel()[points],kind='stable')]
    leaf=score<=score.ravel()[ordered[count-1]];leaf.ravel()[ordered[count:]]=False
    assert int((leaf & reference).sum())==count
    ys,xs=np.where(leaf); box=(xs.min(),ys.min(),xs.max()+1,ys.max()+1)
    region=(slice(box[1],box[3]),slice(box[0],box[2]))
    texture=np.array(Image.fromarray(chip).resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.BICUBIC),float)
    shading=rng.uniform(.62,1.28)+.13*np.tanh(across[region])
    vein=9*np.exp(-18*across[region]**2)
    texture=texture*shading[:,:,None]+vein[:,:,None]+rng.uniform(-10,9)+rng.normal(0,1.9,texture.shape)
    result=rgb.copy(); mask=leaf[region];result[region][mask]=np.clip(texture[mask],0,255).astype(np.uint8)
    return result,reference & ~leaf,leaf


def matrix(rows,ids,textures,seed,training):
    rng=np.random.default_rng(seed)
    specs=[('clear',0)]+([('clear',0)] if training else [])+[(k,r) for k,rr in (
        ('side',(0.02,0.03,0.05,0.10,0.15)),('tip',(0.05,0.10,0.15))) for r in rr]
    for fid in ids:
        for side in ('left','right'):
            rgb=read_bound(rows[fid],side,'image'); ref=largest(read_bound(rows[fid],side,'mask')>0)
            for location,rate in specs:
                image,seen,leaf=blade(rgb,ref,location,rate,textures[rng.integers(len(textures))],rng)
                yield f'{fid}_{side}',location,rate,image,seen,leaf,ref


def filter_location(full,seen):
    labels,n=ndimage.label(full & ~seen)
    p=np.argwhere(seen).astype(float); center=p.mean(axis=0); p-=center
    _,eigen=np.linalg.eigh(p.T@p); axis=eigen[:,1]
    low,high=np.min(p@axis),np.max(p@axis)
    out=seen.copy()
    for i in range(1,n+1):
        added=labels==i
        relative=((np.argwhere(added)-center)@axis-low)/(high-low)
        at_side=(relative.min()>=0.20 and relative.max()<=0.80)
        if added.sum()/full.sum()>=(0.01 if at_side else 0.025):
            out |= added
    return out


def predict(model,device,img,seen):
    data,box=prepared(img,seen)
    z=model(torch.from_numpy(data[None].copy()).to(device=device,dtype=torch.float32)/255)[0].sigmoid().cpu().numpy()
    if not np.isfinite(z).all():
        raise RuntimeError('nonfinite model output')
    return filter_location(postprocess(z,seen,box),seen)


def natural_check(rows,model,device,review):
    results=[]; sheet=Image.new('RGB',(924,940),'#f6f8fa'); draw=ImageDraw.Draw(sheet)
    for i,(view,label) in enumerate(review.items()):
        fid,side=view.split('_');rgb=read_bound(rows[fid],side,'image');seen=read_bound(rows[fid],side,'mask')>0
        if label not in {'local_leaf_connected','leaf_split_visible_parts','no_clear_leaf_cover'}:
            results.append({'view':view,'label':label,'in_scope':False});continue
        full=predict(model,device,rgb,seen); added=full & ~seen
        assert np.all(full[seen])
        visible=np.repeat((seen.astype(np.uint8)*255)[:,:,None],3,axis=2);visible[added]=(249,163,41)
        p=np.argwhere(seen); y0,x0=np.maximum(p.min(axis=0)-10,0);y1,x1=np.minimum(p.max(axis=0)+11,256)
        cx,cy=(i%6)*154,(i//6)*235
        draw.text((cx+4,cy+5),f'{view} +{added.sum()}',fill='#263141')
        for j,a in enumerate((rgb,visible)):
            im=ImageOps.contain(Image.fromarray(a).crop((x0,y0,x1,y1)),(73,204),Image.Resampling.LANCZOS)
            sheet.paste(im,(cx+j*77+(77-im.width)//2,cy+22))
        results.append({'view':view,'label':label,'in_scope':True,'added':int(added.sum()),'predicted':bool(added.any())})
        Image.fromarray(full.astype(np.uint8)*255).save(OUT/f'{view}_prediction.png')
    sheet.save(OUT/'natural_visual_review.png')
    return results


def main():
    started=time.monotonic()
    OUT.mkdir(exist_ok=False)
    for path in ('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_thin_blades.md',str(REVIEW.relative_to(ROOT)),
                 'experiments/runners/run_draft5_leaf_context_thin_blades.py','experiments/runners/run_draft5_leaf_context_preflight.py',
                 'stereo_goji/draft5_leaf_context.py'):
        dest=OUT/'source_snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/path,dest)
    rows,fit,previous=input_roster()
    train_tex,check_tex,donors=texture_sources(rows)
    prior27=json.loads((RUN27/'selection.json').read_text())['fresh_fruits']
    prev=json.loads((RUN22/'selection.json').read_text())
    pre18=json.loads((BASE/'2026-11-08_run18_shoulder_cap_batch_trial/selection.json').read_text())
    excluded=set(fit+previous+prior27+prev['controlled_o1_fruit_ids']+prev['o2_fruit_ids']+pre18['fruit_ids'])|{'2','7','399','495','481','276'}
    with SPLITS.open(newline='',encoding='utf-8-sig') as f:
        unused=[row['fruit_id'] for row in csv.DictReader(f) if row['split']=='train' and row['occlusion_grade']=='O1' and row['fruit_id'] not in excluded]
    check=sorted(unused,key=lambda v:hashlib.sha256(f'leaf-context-v1:{v}'.encode()).hexdigest())[:12]
    natural,_=roster();donor_ids={row['view'].split('_')[0] for row in donors}
    fresh_natural=[row for row in natural[12:] if row['fruit_id'] not in donor_ids|set(fit)][:12]
    review=json.loads(REVIEW.read_text());assert len(check)==12 and set(review)=={f"{row['fruit_id']}_{side}" for row in fresh_natural for side in ('left','right')}
    inventory=json.loads((RUN26/'output_hashes.json').read_text());assert digest(RUN26/'candidate.pt')==inventory['candidate.pt']
    write_json(OUT/'selection.json',{'fit_fruits':fit,'check_fruits':check,'natural_review_sha256':digest(REVIEW),
                                     'donors':donors,'initialized_sha256':inventory['candidate.pt']})
    torch.set_num_threads(2);torch.manual_seed(SEED+137)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    device=torch.device('mps');model=LeafContextNet()
    model.load_state_dict(torch.load(RUN26/'candidate.pt',map_location='cpu',weights_only=True));model.to(device)
    inputs=[];targets=[]
    for _,_,_,image,seen,leaf,ref in matrix(rows,fit,train_tex,SEED+137,True):
        x,y=prepared(image,seen,leaf,ref);inputs.append(x);targets.append(y)
    data=torch.from_numpy(np.stack(inputs));truth=torch.from_numpy(np.stack(targets))
    opt=torch.optim.AdamW(model.parameters(),lr=0.001);rng=np.random.default_rng(SEED+138)
    progress=[]
    for step in range(384):
        idx=rng.integers(len(data),size=12)
        x=data[idx].to(device=device,dtype=torch.float32)/255;y=truth[idx].to(device=device,dtype=torch.float32)
        opt.zero_grad(set_to_none=True);loss=model_loss(model(x),y);loss.backward();opt.step()
        if step%48==47:
            number=float(loss.detach().cpu());assert np.isfinite(number)
            progress.append({'updates':step+1,'loss':number,'elapsed_seconds':time.monotonic()-started});write_json(OUT/'progress.json',progress)
        if time.monotonic()-started>155:
            raise TimeoutError('training allowance exceeded')
    model.eval();torch.save(model.cpu().state_dict(),OUT/'candidate.pt');model.to(device)
    results=[]
    with torch.no_grad():
        for name,location,rate,img,seen,_,ref in matrix(rows,check,check_tex,SEED+173,False):
            full=predict(model,device,img,seen)
            results.append({'view':name,'location':location,'rate':rate,**quantify(full,seen,ref)})
        groups=defaultdict(list)
        for item in results:
            groups[f"{item['location']}_{item['rate']:.2f}"].append(item)
        stats={key:{'n':len(cases),'recovered':sum(r['recovered'] for r in cases),
                     'false_fill':sum(r['added']>0 for r in cases if not r['rate']),
                     'mean_iou':float(np.mean([r['iou'] for r in cases]))} for key,cases in groups.items()}
        precision=sum(r['correct'] for r in results)/max(1,sum(r['added'] for r in results))
        required=[value for key,value in stats.items() if key not in {'clear_0.00','side_0.02','side_0.03'}]
        gate=precision>=0.80 and stats['clear_0.00']['false_fill']<=1 and all(v['recovered']/v['n']>=0.90 for v in required)
        write_json(OUT/'controlled_cases.json',results)
        original=natural_check(rows,model,device,review) if gate else []
    write_json(OUT/'summary.json',{'groups':stats,'added_precision':precision,'controlled_gate_pass':gate,
                                  'natural_views':original,'elapsed_seconds':time.monotonic()-started,'updates':384})
    print('training finished',len(results),'controlled cases, gate',gate,'natural records',len(original))


if __name__=='__main__':
    main()
