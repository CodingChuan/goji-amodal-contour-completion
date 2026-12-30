"""Run the updated target-locked light-occlusion contour candidate."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.runners import run_natural_goji_target_arc_update as previous

base = previous.base
DEV = previous.DEV
sys.path.insert(0,str(DEV))
from arc_candidate_v3 import propose_arc
from followup_candidate import propose
from stereo_goji.natural_goji_target_core import separate_target_core
from stereo_goji.natural_goji_target_fragment import associate_across_rgb_leaf

OUT = base.pairs.BASE/'2026-11-08_run56_target_contour_update'
REAL_ENTRY = {'372_left','85_left','288_left','135_left','382_right'}


class Predictor(base.Predictor):
    @torch.no_grad()
    def predict(self, rgb, raw, roi):
        association = base.recover_leaf_split_fruit(rgb,raw)
        p = base.predict_probability(self.association,self.device,rgb,association.visible)
        seen = base.associate_with_dual_evidence(rgb,raw,p,association)
        return self.complete(rgb,raw,seen,None,roi)

    @torch.no_grad()
    def complete(self,rgb,raw,seen,probability,roi):
        fragment = None
        if roi is not None:
            candidate, fragment = associate_across_rgb_leaf(rgb,raw,seen,roi)
            if fragment:
                seen, removed = separate_target_core(seen,candidate)
                fragment['attachment_trimmed_pixels'] = removed
                probability = None
        if probability is None:
            probability = base.predict_probability(self.leaf,self.device,rgb,seen)
        mask, outline, routes = propose(rgb,seen,raw,probability)
        result, _, arcs = propose_arc(rgb,seen,probability,mask,outline)
        return seen, result, [*routes,*arcs], fragment


def hashes(paths):
    return {str(path.relative_to(ROOT)):base.digest(path) for path in paths}


@torch.no_grad()
def run(stage):
    started = time.monotonic()
    out = OUT/stage
    out.mkdir(parents=True,exist_ok=False)
    source = [Path(__file__),Path(previous.__file__),DEV/'integrated_contract.md',
              DEV/'arc_candidate.py',DEV/'arc_candidate_v3.py',
              ROOT/'stereo_goji/natural_goji_flank_arc.py',
              ROOT/'stereo_goji/natural_goji_target_fragment.py',
              ROOT/'stereo_goji/natural_goji_target_attachment.py',
              ROOT/'stereo_goji/natural_goji_target_core.py',
              previous.PREVIOUS/'followup_candidate.py',previous.PREVIOUS.parent/'candidate.py',
              previous.GUIDE_SEAM,previous.GUIDES/'smooth_side_profiles.py',
              previous.GUIDES/'automatic_visual_regression/automatic_candidate.py',
              previous.GUIDES/'automatic_visual_regression/probe_geometry.py',
              base.RUN44/'candidate.pt',base.RUN47/'candidate.pt']
    binding = hashes(source)
    if stage=='diagnostic':
        training = base.read_json(OUT/'training/receipt.json')
        assert training['sources']==binding
        paths = sorted((DEV/'diagnosis').glob('*.npz'))
    else:
        paths = previous.training_inputs()
    predictor = Predictor()
    cases, images = [], []
    for path in paths:
        if time.monotonic()-started>120:
            raise TimeoutError('integration budget reached')
        view = path.stem.removesuffix('_shape_inputs')
        with np.load(path,allow_pickle=False) as data:
            rgb,raw,seen,q = (data[name] for name in ('rgb','raw','seen','probability'))
            roi = data['roi'] if 'roi' in data else None
            old = data['old'] if roi is not None else propose(rgb,seen,raw,q)[0]
        selected, mask, routes, fragment = predictor.complete(rgb,raw,seen,q,roi)
        verified = False
        if stage=='training' and view in REAL_ENTRY:
            # Legacy cache 382R predates ROI receipt export. Only its unchanged
            # contour branch is checked here, with the same ROI availability.
            recomputed, current, _, _ = predictor.predict(rgb,raw,roi)
            assert np.array_equal(selected,recomputed) and np.array_equal(mask,current), view
            verified = True
        assert ndimage.label(mask)[1]==1
        assert np.array_equal(ndimage.binary_fill_holes(mask),mask)
        diff = int((old!=mask).sum())
        output_hash = None
        if diff or stage=='diagnostic':
            target = out/f'{view}.png'
            Image.fromarray(mask.astype(np.uint8)*255).save(target)
            output_hash = base.digest(target)
            images.append((view,rgb,old,mask))
        cases.append(dict(view=view,changed_pixels=diff,fragment=fragment,routes=routes,
                          input_sha256=base.digest(path),mask_sha256=output_hash,real_entry=verified))
    for index in range(0,len(images),4):
        previous.panel(images[index:index+4],f'复查_{index//4+1:02d}.png',out)
    base.write_new(out/'receipt.json',dict(rows=cases,seconds=time.monotonic()-started,sources=binding))
    print(len(cases),'views;',[(row['view'],row['changed_pixels'],row['fragment'])
                              for row in cases if row['changed_pixels']])
    print('Full source inference verified',sum(row['real_entry'] for row in cases))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('training','diagnostic'))
    run(parser.parse_args().stage)
