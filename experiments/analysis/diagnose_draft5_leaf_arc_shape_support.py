"""Check whether a global arc provides distinct evidence on already-opened development cases."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.runners import run_draft5_leaf_context_component_verification as r
from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as p

OUT=p.BASE/'2026-11-08_diagnostic_leaf_arc_shape_support'


def fit_away_from_candidate(seen, proposal, *, return_support=False):
    edge=seen & ~ndimage.binary_erosion(seen)
    selected=np.argwhere(edge & (ndimage.distance_transform_edt(~proposal)>4))
    center,axis,_,span=r.axial_geometry(seen)
    orthogonal=np.array([-axis[1],axis[0]])
    basis=np.column_stack((axis,orthogonal))
    point=(selected-center)@basis/span
    pos=np.argwhere(proposal)
    query=(pos-center)@basis/span
    if len(selected)<12:
        return None
    def residual(par,coords):
        u,v,a,b,angle=par
        z=coords-[u,v]
        c,s=np.cos(angle),np.sin(angle)
        w1=z[:,0]*c+z[:,1]*s
        w2=-z[:,0]*s+z[:,1]*c
        return np.sqrt((w1/a)**2+(w2/b)**2)-1
    width=np.clip(np.ptp(point[:,1]),.18,1)
    fit=least_squares(residual,[0,0,.5,width/2,0],args=(point,),
                      bounds=([-.25,-.25,.2,.07,-.6],[.25,.25,1,.65,.6]),
                      loss='soft_l1',f_scale=.035,max_nfev=80)
    if not fit.success:
        return None
    score=residual(fit.x,query)
    result={'proportion_in_arc':float(np.mean(score<=0)),'median_relative_depth':float(np.median(-score))}
    if return_support:
        support=np.zeros_like(proposal)
        support[tuple(pos.T)]=score<=0
        result['support']=support
    return result


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    rows,_,_=p.input_roster()
    textures,_,_=p.texture_sources(rows)
    selection=json.loads((p.OUT/'selection.json').read_text())
    prior=p.PRIOR/'candidate.pt'
    model=r.LeafContextNet()
    model.load_state_dict(torch.load(prior,map_location='cpu',weights_only=True))
    model.eval().to('mps')
    data=list(r.make_cases(rows,selection['development_probe_fruits'],textures,p.SEED+517,False,True,
                           matched_rates={.05,.10,.15}))
    previous=next(p.BASE.glob('2026-11-08_run37_*/fixed_8_preflight_cases.json'))
    known=json.loads(previous.read_text())
    results=[]
    for case,_,_,components in r.infer_batch(model,'mps',data):
        previous_row=next(row for row in known if all(row[key]==case[key] for key in ('view','location','rate','case_kind')))
        if not components:
            continue
        for component in components:
            score=fit_away_from_candidate(case['seen'],component['mask'])
            results.append({'view':case['view'],'location':case['location'],'rate':case['rate'],'case_kind':case['case_kind'],
                            'baseline_recovered':previous_row['baseline']['recovered'],'run37_recovered':previous_row['recovered'],
                            'correct_fraction':component['fraction_inside_reference'],'arc':score})
    p.write_json(OUT/'case_evidence.json',results)
    for category,criterion in {
        'missed_side':lambda row:row['case_kind']=='base' and row['location']=='side' and row['rate']==.05 and not row['run37_recovered'],
        'neighbor_false':lambda row:row['case_kind']!='base' or not row['rate'],
        'other_known_side':lambda row:row['case_kind']=='base' and row['location']=='side' and row['run37_recovered'],
    }.items():
        values=[row['arc']['proportion_in_arc'] for row in results if criterion(row) and row['arc'] is not None]
        print(category,len(values),np.percentile(values,[0,25,50,75,100]).round(3).tolist() if values else [])

if __name__=='__main__':
    main()
