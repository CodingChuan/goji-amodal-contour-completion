"""Develop the target association and flank update on bound training images."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT/'work/temp/natural_light_leaf/outline_guides'
PREVIOUS = GUIDES/'curved_completion_repair_v2/followup_v3'
DEV = GUIDES/'target_and_arc_update'
sys.path[:0] = [str(ROOT), str(PREVIOUS.parent), str(PREVIOUS)]
from experiments.runners import run_natural_goji_light_visual_acceptance as base
from followup_candidate import base_candidate, propose
from automatic_candidate import rasterize
from replay_training import panel
from stereo_goji.natural_goji_flank_guard import keep_nonleaf_seams
from stereo_goji.natural_goji_target_fragment import associate_across_rgb_leaf

OUT = base.pairs.BASE/'2026-11-08_run50_target_flank_development'


def updated_flanks(rgb, seen, raw, probability):
    mask, outline, actions = propose(rgb, seen, raw, probability)
    if not any(a['route']=='same_fruit_leaf_crossing_veto' for a in actions):
        return mask, outline, actions
    _, context = base_candidate(rgb, seen, raw, probability)
    combined = keep_nonleaf_seams(outline, np.asarray(context['outline_xy']), context['seed_tracks'])
    if combined is None:
        return mask, outline, actions
    updated = rasterize(mask.shape, combined)
    if ndimage.label(updated)[1] != 1 or not np.array_equal(ndimage.binary_fill_holes(updated), updated):
        return mask, outline, actions
    return updated, combined, [*actions, {'route':'independent_flank_seam'}]


def training_inputs():
    yield from sorted((DEV/'training_inputs').glob('*.npz'))
    receipts = base.read_json(PREVIOUS.parent/'training_v1/results.json')
    for record in receipts:
        view = record['view']
        path = PREVIOUS.parent/f'{view}.npz'
        if view=='382_right':
            path = GUIDES/'training_root_cause_probe/382_right_shape_inputs.npz'
        elif not path.is_file():
            path = GUIDES/'automatic_visual_regression/bound_inputs'/f'{view}.npz'
        yield path


@torch.no_grad()
def run(stage):
    start = time.monotonic()
    out = OUT/stage
    out.mkdir(parents=True, exist_ok=False)
    paths = training_inputs() if stage=='training' else sorted((DEV/'diagnosis').glob('*.npz'))
    predictor = None
    cases, images = [], []
    for path in paths:
        if time.monotonic()-start > 120:
            raise TimeoutError('development stage reached wall-time limit')
        with np.load(path, allow_pickle=False) as data:
            rgb, raw, seen, probability = (data[key] for key in ('rgb','raw','seen','probability'))
            old, _, _ = propose(rgb, seen, raw, probability) if 'roi' not in data else (data['old'],None,None)
            changed, route = associate_across_rgb_leaf(rgb, raw, seen, data['roi']) if 'roi' in data else (seen,None)
        if route:
            if predictor is None:
                predictor = base.Predictor()
            probability = base.predict_probability(predictor.leaf,predictor.device,rgb,changed)
        mask, _, actions = updated_flanks(rgb,changed,raw,probability)
        assert ndimage.label(mask)[1] == 1
        assert np.array_equal(ndimage.binary_fill_holes(mask),mask)
        view = path.stem.removesuffix('_shape_inputs')
        diff = int((mask!=old).sum())
        if diff or stage=='diagnostic':
            img = out/f'{view}.png'
            Image.fromarray(mask.astype(np.uint8)*255).save(img)
            images.append((view,rgb,old,mask))
            output_hash = base.digest(img)
        else:
            output_hash = None
        cases.append(dict(view=view,input_sha256=base.digest(path),fragment=route,actions=actions,
                          changed_pixels=diff,added=int((mask&~old).sum()),removed=int((old&~mask).sum()),
                          output_sha256=output_hash))
    for index in range(0,len(images),4):
        panel(images[index:index+4],f'复查_{index//4+1:02d}.png',out)
    sources = [Path(__file__), Path(keep_nonleaf_seams.__code__.co_filename),
               Path(associate_across_rgb_leaf.__code__.co_filename), PREVIOUS/'followup_candidate.py',
               PREVIOUS.parent/'candidate.py', GUIDE_SEAM, GUIDES/'smooth_side_profiles.py',
               GUIDES/'automatic_visual_regression/automatic_candidate.py',
               base.RUN47/'candidate.pt',base.RUN44/'candidate.pt']
    base.write_new(out/'receipt.json',dict(rows=cases,seconds=time.monotonic()-start,
                   sources={str(path.relative_to(ROOT)):base.digest(path) for path in sources}))
    print(len(cases), 'views;',[(x['view'],x['changed_pixels'],x['fragment'],[a['route'] for a in x['actions']])
                                for x in cases if x['changed_pixels']])


GUIDE_SEAM = GUIDES/'seam_development_v3/candidate.py'
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('training','diagnostic'))
    run(parser.parse_args().stage)
