#!/usr/bin/env python3
"""Learn a leaf-aware completion candidate on independent, textured synthetic examples."""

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
from scipy import ndimage
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from experiments.runners.run_draft5_leaf_coverage_trial import BASE, MANIFEST, SPLITS, digest, read_bound, write_json
from stereo_goji.draft5_leaf_context import LeafContextNet
from stereo_goji.draft5_leaf_split_recovery import recover_leaf_split_fruit

OUT=BASE/'2026-11-08_run26_leaf_context_preflight'
RUN22=BASE/'2026-11-08_run22_leaf_coverage_trial'
SIDE=96
SEED=20261108
STEPS=256


def input_roster():
    dev=json.loads((RUN22/'selection.json').read_text())
    old=json.loads((BASE/'2026-11-08_run18_shoulder_cap_batch_trial/selection.json').read_text())
    exclude=set(dev['o2_fruit_ids']+dev['controlled_o1_fruit_ids']+old['fruit_ids']) | {'2','7','399','495','481','276'}
    with SPLITS.open(newline='',encoding='utf-8-sig') as stream:
        eligible={row['fruit_id'] for row in csv.DictReader(stream) if row['split']=='train' and row['occlusion_grade']=='O1'}
    with MANIFEST.open(newline='') as stream:
        all_rows={row['fruit_id']:row for row in csv.DictReader(stream) if row['split']=='train'}
    ids=sorted(eligible-exclude,key=lambda value:hashlib.sha256(f'leaf-context-v1:{value}'.encode()).hexdigest())
    assert len(ids)>=108
    return all_rows,ids[:96],ids[96:108]


def texture_sources(rows):
    inventory=json.loads((RUN22/'output_hashes.json').read_text())
    paths=sorted((RUN22/'natural_connected').iterdir(),key=lambda p:(int(p.name.split('_')[0]),p.name))
    train,test=[],[]
    metadata=[]
    for i,path in enumerate(paths):
        fid,side=path.name.split('_'); rgb=read_bound(rows[fid],side,'image')
        images=[]
        for key in ('visible.png','completed.png'):
            assert digest(path/key)==inventory[f'natural_connected/{path.name}/{key}']
            with Image.open(path/key) as image:
                images.append(np.array(image)>0)
        r,g,b=rgb.astype(int).transpose(2,0,1)
        eligible=images[1] & ~images[0] & (g-r>=3) & (g-b>=8)
        distances=ndimage.distance_transform_cdt(eligible,metric='chessboard')
        y,x=np.unravel_index(distances.argmax(),distances.shape)
        radius=min(7,int(distances[y,x])-1)
        if radius<1:
            raise ValueError('leaf texture source lacks a usable interior')
        chip=rgb[y-radius:y+radius+1,x-radius:x+radius+1]
        (train if i<6 else test).append(chip)
        metadata.append({'view':path.name,'role':'fit' if i<6 else 'check','chip_xy':[int(x),int(y)],
                         'radius':radius,'rgb_sha256':rows[fid][f'{side}_image_sha256']})
    assert len(train)==6 and len(test)==3
    assert not ({r['view'].split('_')[0] for r in metadata[:6]} & {r['view'].split('_')[0] for r in metadata[6:]})
    return train,test,metadata


def largest(mask):
    labels,_=ndimage.label(mask)
    sizes=np.bincount(labels.ravel()); sizes[0]=0
    return labels==sizes.argmax()


def cover(rgb,reference,location,ratio,chip,rng):
    if not ratio:
        return rgb,reference,np.zeros_like(reference)
    coords=np.argwhere(reference).astype(float)
    center=coords.mean(axis=0)
    points=coords-center
    _,axes=np.linalg.eigh(points.T @ points)
    u=axes[:,1]*(-1 if axes[0,1]>0 else 1)
    v=np.array([u[1],-u[0]])
    proj_u,proj_v=points@u,points@v
    left,right=np.percentile(proj_v,[5,95]); width=right-left
    y,x=np.ogrid[:reference.shape[0],:reference.shape[1]]
    a=(y-center[0])*u[0]+(x-center[1])*u[1]
    b=(y-center[0])*v[0]+(x-center[1])*v[1]
    sign=rng.choice([-1,1]); skew=rng.uniform(-0.45,0.45)
    if location=='side':
        a=a-np.percentile(proj_u,rng.uniform(36,64))
        b=sign*b-np.percentile(sign*proj_v,95)
        score=(a/(0.52*width))**2+((b+skew*a)/(0.30*width))**2
    else:
        a=a-np.percentile(proj_u,rng.uniform(80,90))
        b=b-np.median(proj_v)
        score=((a+skew*b)/(0.20*width))**2+(b/(0.74*width))**2
    indices=np.flatnonzero(reference)
    n=max(1,round(ratio*len(indices)))
    ranked=indices[np.argsort(score.ravel()[indices],kind='stable')]
    leaf=score<=score.ravel()[ranked[n-1]]
    leaf.ravel()[ranked[n:]]=False
    assert np.count_nonzero(leaf & reference)==n
    visible=reference & ~leaf
    yy,xx=np.where(leaf)
    box=(xx.min(),yy.min(),xx.max()+1,yy.max()+1)
    variation=np.array(Image.fromarray(chip).resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.BICUBIC),dtype=float)
    variation=variation*rng.uniform(0.72,1.26)+rng.uniform(-9,9)+rng.normal(0,1.4,variation.shape)
    result=rgb.copy()
    patch=result[box[1]:box[3],box[0]:box[2]]
    area=leaf[box[1]:box[3],box[0]:box[2]]
    patch[area]=np.clip(variation[area],0,255).astype(np.uint8)
    return result,visible,leaf


def crop_for(mask):
    coords=np.argwhere(mask)
    center=((coords.min(axis=0)+coords.max(axis=0))//2).astype(int)
    span=int(np.ptp(coords,axis=0).max())
    size=max(64,min(256,round(span*1.40)))
    y,x=np.clip(center-size//2,0,256-size)
    return (int(x),int(y),int(x+size),int(y+size))


def prepared(rgb,visible,leaf=None,reference=None):
    box=crop_for(visible)
    def crop(image,mode):
        return np.asarray(Image.fromarray(image).crop(box).resize((SIDE,SIDE),mode))
    v=crop(visible.astype(np.uint8)*255,Image.Resampling.NEAREST)
    data=np.concatenate((crop(rgb,Image.Resampling.BILINEAR),v[:,:,None]),axis=2).transpose(2,0,1)
    if leaf is None:
        return data,box
    truth=np.stack([crop(leaf.astype(np.uint8),Image.Resampling.NEAREST),
                    crop((reference & ~visible).astype(np.uint8),Image.Resampling.NEAREST)])
    return data,truth


def examples(rows,ids,texture,seed):
    rng=np.random.default_rng(seed)
    for fid in ids:
        for side in ('left','right'):
            rgb=read_bound(rows[fid],side,'image')
            reference=largest(read_bound(rows[fid],side,'mask')>0)
            for location,rate in [('clear',0),*((side,rate) for side in ('tip','side') for rate in (0.05,0.10,0.15))]:
                img,seen,leaf=cover(rgb,reference,location,rate,texture[rng.integers(len(texture))],rng)
                yield f'{fid}_{side}',location,rate,img,seen,leaf,reference


def model_loss(logits,truth):
    weights=1+truth*torch.tensor([2.,11.],device=logits.device)[None,:,None,None]
    bce=(F.binary_cross_entropy_with_logits(logits,truth,reduction='none')*weights).mean()
    prob=logits.sigmoid()
    dice=1-((2*(prob*truth).sum(dim=(-1,-2))+1)/(prob.sum(dim=(-1,-2))+truth.sum(dim=(-1,-2))+1)).mean()
    return bce+dice


def postprocess(logits,seen,box):
    x0,y0,x1,y1=box
    mask=np.zeros((256,256),dtype=bool)
    for channel in range(2):
        prob=np.asarray(Image.fromarray(logits[channel].astype(np.float32)).resize((x1-x0,y1-y0),Image.Resampling.BILINEAR))
        if channel==0:
            support=prob>=0.50
        else:
            mask[y0:y1,x0:x1]=support & (prob>=0.50)
    radius=max(2,round(0.25*min(np.ptp(np.where(seen)[0]),np.ptp(np.where(seen)[1]))))
    mask &= ~seen & (ndimage.distance_transform_edt(~seen)<=radius)
    labels,_=ndimage.label(mask | seen)
    main=np.bincount(labels[seen]); main[0]=0
    mask &= labels==main.argmax()
    if mask.sum()/(mask|seen).sum()>0.20:
        mask.fill(False)
    return mask | seen


def quantify(pred,seen,ref):
    if not np.all(pred[seen]):
        raise RuntimeError('observed pixels removed')
    added=pred & ~seen
    true=added & ref
    hidden=ref & ~seen
    return {'added':int(added.sum()),'correct':int(true.sum()),'hidden':int(hidden.sum()),
            'recovered':bool(hidden.any() and true.sum()>=0.10*hidden.sum()),
            'iou':float((pred & ref).sum()/(pred | ref).sum())}


def main():
    started=time.monotonic()
    OUT.mkdir(exist_ok=False)
    for source in ('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_completion_preflight.md',
                   'stereo_goji/draft5_leaf_context.py','experiments/runners/run_draft5_leaf_context_preflight.py'):
        target=OUT/'source_snapshot'/source
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/source,target)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable for frozen trial')
    device=torch.device('mps')
    rows,training,checking=input_roster()
    fit_texture,check_texture,donors=texture_sources(rows)
    write_json(OUT/'selection.json',{'train_fruits':training,'check_fruits':checking,'textures':donors,
                                      'manifest_sha256':digest(MANIFEST),'split_sha256':digest(SPLITS),
                                      'side':SIDE,'seed':SEED,'steps':STEPS})
    data=[]; truth=[]
    for _,_,_,rgb,seen,leaf,ref in examples(rows,training,fit_texture,SEED):
        x,y=prepared(rgb,seen,leaf,ref)
        data.append(x); truth.append(y)
    data=torch.from_numpy(np.stack(data)); truth=torch.from_numpy(np.stack(truth))
    model=LeafContextNet().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.002)
    rng=np.random.default_rng(SEED+1)
    losses=[]
    for step in range(STEPS):
        idx=rng.integers(len(data),size=12)
        x=data[idx].to(device=device,dtype=torch.float32)/255
        y=truth[idx].to(device=device,dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss=model_loss(model(x),y)
        loss.backward();optimizer.step()
        if step%32==31 or step==STEPS-1:
            observed=float(loss.detach().cpu())
            if not np.isfinite(observed):
                raise RuntimeError('nonfinite loss')
            losses.append({'step':step+1,'loss':observed,'elapsed_seconds':time.monotonic()-started})
            write_json(OUT/'progress.json',losses)
        if time.monotonic()-started>165:
            raise TimeoutError('training exceeded its wall-clock allowance')
    model.eval()
    torch.save(model.cpu().state_dict(),OUT/'candidate.pt')
    model.to(device)
    checked=[]
    with torch.no_grad():
        for view,location,rate,rgb,seen,leaf,ref in examples(rows,checking,check_texture,SEED+41):
            data,box=prepared(rgb,seen)
            logits=model(torch.from_numpy(data[None].copy()).to(device=device,dtype=torch.float32)/255)[0].sigmoid().cpu().numpy()
            if not np.isfinite(logits).all():
                raise RuntimeError('nonfinite prediction')
            completed=postprocess(logits,seen,box)
            baseline=recover_leaf_split_fruit(rgb,seen).silhouette | seen
            checked.append({'view':view,'location':location,'rate':rate,'new':quantify(completed,seen,ref),
                            'split_baseline':quantify(baseline,seen,ref),'visible_iou':float(seen.sum()/ref.sum())})
    write_json(OUT/'checked_cases.json',checked)
    groups=defaultdict(list)
    for row in checked:
        groups[f"{row['location']}_{row['rate']:.2f}"].append(row)
    scores={key:{'n':len(items),'recovered':sum(row['new']['recovered'] for row in items),
                 'baseline_recovered':sum(row['split_baseline']['recovered'] for row in items),
                 'mean_iou':float(np.mean([row['new']['iou'] for row in items])),
                 'visible_mean_iou':float(np.mean([row['visible_iou'] for row in items])),
                 'false_fill_controls':sum(row['new']['added']>0 for row in items if not row['rate'])} for key,items in groups.items()}
    precision=sum(row['new']['correct'] for row in checked)/max(1,sum(row['new']['added'] for row in checked))
    gate=all(value['recovered']/value['n']>=0.90 for key,value in scores.items() if not key.startswith('clear')) and precision>=0.80 and scores['clear_0.00']['false_fill_controls']<=1
    write_json(OUT/'summary.json',{'groups':scores,'added_precision':precision,'synthetic_gate_pass':gate,
                                  'steps_completed':STEPS,'elapsed_seconds':time.monotonic()-started})
    print(f'trained {STEPS} updates, evaluated {len(checked)} controlled cases, gate={gate}')


if __name__=='__main__':
    main()
