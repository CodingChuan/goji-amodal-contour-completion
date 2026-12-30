#!/usr/bin/env python3
"""Train paired front/behind leaf examples and gate on unseen fruit views."""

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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners import run_draft5_leaf_context_thin_blades as reviewer
from experiments.runners.run_draft5_leaf_context_adjacent_negatives import (BASE, REVIEW, SEED, SPLITS,
    examples, input_roster, largest, model_loss, predict, quantify, read_bound, texture_sources, digest, write_json)
from experiments.runners.run_draft5_leaf_context_preflight import SIDE, crop_for
from experiments.runners.run_draft5_leaf_context_real_supervision import real_examples
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT = BASE/'2026-11-08_run34_leaf_context_counterfactual_pairs'
PRIOR = BASE/'2026-11-08_run32_leaf_context_real_supervision'
NATURAL = ROOT/'docs/experiment_audits/draft5_contour_endpoint_v1/leaf_natural_reference_receipt.json'


def behind_leaf(rgb, front, reference, leaf):
    """Reorder the same layers; fruit appears in front of the leaf."""
    behind = front.copy()
    behind[reference] = rgb[reference]
    return behind, leaf & ~reference


def encoded(rgb, seen, leaf, reference, box):
    def scaled(array, mode):
        return np.asarray(Image.fromarray(array).crop(box).resize((SIDE, SIDE), mode))
    image = scaled(rgb, Image.Resampling.BILINEAR)
    visible = scaled(seen.astype(np.uint8)*255, Image.Resampling.NEAREST)
    x = np.concatenate((image, visible[:,:,None]),axis=2).transpose(2,0,1)
    y = np.stack([scaled(m.astype(np.uint8),Image.Resampling.NEAREST) for m in (leaf, reference & ~seen)])
    return x, y


def paired_data(rows, ids, textures, seed):
    image_cache={}
    xx=[]; yy=[]
    for name, loc, rate, front, seen, leaf, reference in examples(rows,ids,textures,seed,False):
        if not rate:
            continue
        if name not in image_cache:
            fid,side=name.split('_');image_cache[name]=read_bound(rows[fid],side,'image')
        rgb=image_cache[name]
        back,back_leaf=behind_leaf(rgb,front,reference,leaf)
        assert np.array_equal(front[~reference],back[~reference])
        assert np.array_equal(back[reference],rgb[reference]) and not (back_leaf & reference).any()
        box=crop_for(seen)
        xf,yf=encoded(front,seen,leaf,reference,box)
        xb,yb=encoded(back,reference,back_leaf,reference,box)
        xx.append(np.stack((xf,xb))); yy.append(np.stack((yf,yb)))
    return torch.from_numpy(np.stack(xx)), torch.from_numpy(np.stack(yy))


def exterior_leaf(image, truth):
    return truth[:,0].bool() & ~truth[:,1].bool() & (image[:,3]<0.5)


def probe(model, device, data, truth):
    model.eval(); outside_sum=outside_count=covered_sum=covered_count=0
    with torch.no_grad():
        for first in range(0,len(data),8):
            x=data[first:first+8].flatten(0,1).to(device=device,dtype=torch.float32)/255
            y=truth[first:first+8].flatten(0,1).to(device=device,dtype=torch.float32)
            p=model(x)[:,1].sigmoid(); out=exterior_leaf(x,y); inside=y[:,1].bool()
            outside_sum+=float((p*out).sum().cpu());outside_count+=int(out.sum().cpu())
            covered_sum+=float((p*inside).sum().cpu());covered_count+=int(inside.sum().cpu())
    return {'exterior_probability':outside_sum/outside_count,'covered_probability':covered_sum/covered_count}


def natural_review(model,device,rows):
    refs=json.loads(NATURAL.read_text());points=refs['views'];checks=[]
    for name,ref in points.items():
        fid,side=name.split('_');row=rows[fid];assert row[f'{side}_image_sha256']==ref['image_sha256']
        rgb=read_bound(row,side,'image');seen=read_bound(row,side,'mask')>0
        full=predict(model,device,rgb,seen);added=full & ~seen
        assert np.all(full[seen])
        coordinates=np.argwhere(added)
        closest=None if not len(coordinates) else float(np.sqrt(np.min(np.sum(
            (coordinates[:,None,:]-np.asarray(ref['points_xy'])[None,:,::-1])**2,axis=-1))))
        checks.append({'view':name,'added':int(added.sum()),'leaf_point_distance_px':closest,
                       'location_matched':closest is not None and closest<=4})
    reviewer.OUT=OUT
    visuals=reviewer.natural_check(rows,model,device,json.loads(REVIEW.read_text()))
    controls=[row for row in visuals if row['label']=='no_clear_leaf_cover']
    return {'position_checks':checks,'negative_controls':controls,
            'position_gate_pass':all(r['location_matched'] for r in checks) and all(not c['predicted'] for c in controls),
            'visual_review_required':True}


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    for file in ('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_counterfactual_pairs.md',
                 'experiments/runners/run_draft5_leaf_context_counterfactual_pairs.py','stereo_goji/draft5_leaf_context.py',
                 str(REVIEW.relative_to(ROOT)),str(NATURAL.relative_to(ROOT))):
        path=OUT/'source_snapshot'/file;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/file,path)
    rows,fit,old=input_roster();used=set(fit+old)|{'2','7','399','495','481','276'}
    for n in (18,22,26,27,28,29,30,31,32,33):
        path=next(BASE.glob(f'2026-11-08_run{n}_*'))
        selection=json.loads((path/'selection.json').read_text())
        for key in ('fruit_ids','o2_fruit_ids','controlled_o1_fruit_ids','fresh_fruits','check_fruits'):
            used.update(selection.get(key,[]))
    with SPLITS.open(newline='',encoding='utf-8-sig') as stream:
        eligible=[r['fruit_id'] for r in csv.DictReader(stream) if r['split']=='train' and r['occlusion_grade']=='O1' and r['fruit_id'] not in used]
    check=sorted(eligible,key=lambda fid:hashlib.sha256(f'leaf-context-v1:{fid}'.encode()).hexdigest())[:12]
    assert len(check)==12 and not set(check)&used
    training,probe_ids=fit[:-8],fit[-8:]
    train_tex,test_tex,donors=texture_sources(rows)
    (real_x,real_y,real_negative),partial=real_examples(rows,donors)
    inv=json.loads((PRIOR/'output_hashes.json').read_text());assert digest(PRIOR/'candidate.pt')==inv['candidate.pt']
    write_json(OUT/'selection.json',{'train_fruits':training,'development_probe_fruits':probe_ids,'check_fruits':check,
                                     'donors':donors,'real_partial_labels':partial,'initial_sha256':inv['candidate.pt']})
    torch.set_num_threads(2);torch.manual_seed(SEED+503)
    if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    device=torch.device('mps');model=LeafContextNet()
    model.load_state_dict(torch.load(PRIOR/'candidate.pt',map_location='cpu',weights_only=True));model.to(device)
    data,truth=paired_data(rows,training,train_tex,SEED+503)
    px,py=paired_data(rows,probe_ids,train_tex,SEED+517)
    baseline=probe(model,device,px,py)
    write_json(OUT/'probe_baseline.json',baseline)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006);rng=np.random.default_rng(SEED+504);logs=[]
    model.train();continued=None
    for step in range(384):
        i=rng.integers(len(data),size=6);j=rng.integers(len(real_x),size=4)
        x=data[i].flatten(0,1).to(device=device,dtype=torch.float32)/255
        natural=real_x[j].to(device=device,dtype=torch.float32)/255
        y=truth[i].flatten(0,1).to(device=device,dtype=torch.float32)
        p,n=(m[j].to(device=device,dtype=torch.float32) for m in (real_y,real_negative))
        opt.zero_grad(set_to_none=True);logits=model(torch.cat((x,natural)));real=logits[12:,0]
        exterior=exterior_leaf(x,y)
        partial_loss=((F.softplus(-real)*p).sum()/p.sum()+(F.softplus(real)*n).sum()/n.sum())/2
        outside_loss=(F.softplus(logits[:12,1])*exterior).sum()/exterior.sum().clamp(min=1)
        loss=model_loss(logits[:12],y)+.35*partial_loss+.35*outside_loss
        loss.backward();opt.step()
        if (step+1)%32==0:
            value=float(loss.detach().cpu());assert np.isfinite(value)
            logs.append({'updates':step+1,'loss':value,'elapsed_seconds':time.monotonic()-start});write_json(OUT/'progress.json',logs)
        if step==63:
            after=probe(model,device,px,py)
            continued=(after['exterior_probability']<=.90*baseline['exterior_probability'] and
                       after['covered_probability']>=baseline['covered_probability']-.05)
            write_json(OUT/'probe_at_64.json',{'baseline':baseline,'after':after,'continue':continued})
            if not continued:
                torch.save(model.cpu().state_dict(),OUT/'probe_candidate.pt')
                write_json(OUT/'summary.json',{'stage':'development_probe_stopped','updates':64,
                                              'controlled_gate_pass':False,'elapsed_seconds':time.monotonic()-start})
                print('probe did not pass the fixed continuation gate');return
            model.train()
        if time.monotonic()-start>150:raise TimeoutError('training budget exceeded')
    assert continued
    model.eval();torch.save(model.cpu().state_dict(),OUT/'candidate.pt');model.to(device)
    results=[]
    with torch.no_grad():
        for name,loc,rate,rgb,seen,leaf,ref in examples(rows,check,test_tex,SEED+541,False):
            pred=predict(model,device,rgb,seen)
            results.append({'view':name,'location':loc,'rate':rate,**quantify(pred,seen,ref)})
            if rate in (.05,.10,.15):
                fid,side=name.split('_');original=read_bound(rows[fid],side,'image')
                adjacent,_=behind_leaf(original,rgb,ref,leaf)
                results.append({'view':name,'location':f'matched_{loc}','rate':0,'paired_rate':rate,
                                **quantify(predict(model,device,adjacent,ref),ref,ref)})
        groups=defaultdict(list)
        for row in results:groups[f"{row['location']}_{row['rate']:.2f}"].append(row)
        stats={k:{'n':len(rr),'recovered':sum(r['recovered'] for r in rr),
                  'false_fill':sum(r['added']>0 for r in rr if not r['rate']),
                  'mean_iou':float(np.mean([r['iou'] for r in rr]))} for k,rr in groups.items()}
        precision=sum(r['correct'] for r in results)/max(1,sum(r['added'] for r in results))
        required=[v for k,v in stats.items() if k.startswith(('tip','side')) and k not in {'side_0.02','side_0.03'}]
        controls=[v for k,v in stats.items() if k.startswith(('clear','neighbor'))]
        gate=precision>=.8 and all(v['false_fill']<=1 for v in controls) and all(v['recovered']/v['n']>=.9 for v in required)
        write_json(OUT/'controlled_cases.json',results)
        natural=natural_review(model,device,rows) if gate else {}
    write_json(OUT/'summary.json',{'stage':'evaluated','updates':384,'groups':stats,'added_precision':precision,
                                  'controlled_gate_pass':gate,'natural':natural,'elapsed_seconds':time.monotonic()-start})
    print('counterfactual controlled cases',len(results),'controlled gate',gate)


if __name__=='__main__':
    main()
