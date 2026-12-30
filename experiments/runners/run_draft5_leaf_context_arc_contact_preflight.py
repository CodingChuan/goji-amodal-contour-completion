#!/usr/bin/env python3
"""Clip rejected leaf candidates to a visible-boundary arc."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

import numpy as np
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.analysis.diagnose_draft5_leaf_arc_shape_support import fit_away_from_candidate
from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as pairs
from experiments.runners import run_draft5_leaf_context_component_verification as component
from experiments.runners import run_draft5_leaf_context_training_only_operating_point as calibration
from stereo_goji.draft5_leaf_context import LeafContextNet
from experiments.runners.run_draft5_leaf_context_thin_blades import filter_location

OUT = pairs.BASE/'2026-11-08_run40_leaf_context_arc_contact_preflight'
MAX_FITS = 1200
LIMIT_SECONDS = 120


def clipped_support(seen, support):
    labels, count = ndimage.label(support)
    connected = np.zeros_like(seen)
    for index in range(1, count+1):
        region = labels == index
        if np.count_nonzero(ndimage.binary_dilation(region) & seen) >= 2:
            connected |= region
    return connected


def before_area_inference(inference):
    reviewer = component.natural_review_module
    def infer(model, device, cases, batch_size=24):
        old_filter = reviewer.filter_location
        reviewer.filter_location = lambda full, _seen: full
        try:
            for case, probabilities, raw, components in inference(model,device,cases,batch_size):
                seen = case['seen']
                baseline = old_filter(raw, seen)
                for item in components:
                    item['passes_original_area'] = np.all(baseline[item['mask']])
                yield case, probabilities, baseline, components
        finally:
            reviewer.filter_location = old_filter
    return infer


def make_selector(threshold, counts):
    def select(components, seen, classifier):
        full = seen.copy()
        details = []
        for index, item in enumerate(components, 1):
            mask = item['mask']
            score = component.probability(classifier, item['features'])
            accepted = item['passes_original_area'] and score >= threshold
            shape = None
            if not accepted:
                counts['fits'] += 1
                if counts['fits'] > MAX_FITS:
                    raise TimeoutError('candidate arc fit budget exceeded')
                shape = fit_away_from_candidate(seen, mask, return_support=True)
                if shape is not None:
                    mask = clipped_support(seen, shape.pop('support'))
                accepted = bool(shape is not None and mask.any())
                counts['rescued'] += int(accepted)
            if accepted:
                full |= mask
            details.append({'component':index, 'pixels':int(mask.sum()), 'acceptance_probability':score,
                            'accepted':accepted, 'arc':shape,
                            'fraction_inside_reference':item['fraction_inside_reference']})
        return full, details
    return select


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    plan = ROOT/'docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_arc_contact_preflight.md'
    arc_source = ROOT/'experiments/analysis/diagnose_draft5_leaf_arc_shape_support.py'
    for path in (Path(__file__), plan, arc_source, Path(component.__file__), Path(calibration.__file__), Path(pairs.__file__)):
        target = OUT/'source_snapshot'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    inventory = calibration.verify_inventory(calibration.OUT)
    assert inventory['all_match']
    raw = json.loads((calibration.OUT/'classifier.json').read_text())
    threshold = raw['threshold']
    classifier = {'mean':np.array(raw['standardization_mean']), 'scale':np.array(raw['standardization_scale']),
                  'coefficients':np.array(raw['coefficients']), 'intercept':raw['intercept']}
    rows, fit, _ = pairs.input_roster()
    role = json.loads((pairs.OUT/'selection.json').read_text())
    training = role['train_fruits']
    regression = role['development_probe_fruits']
    independent = role['check_fruits']
    assert training+regression == fit and len(independent) == 12 and not set(independent)&set(fit)
    stage_ids = sorted(training,key=lambda fid:hashlib.sha256(f'leaf-global-arc-check-v1:{fid}'.encode()).hexdigest())[24:36]
    train_chips,check_chips,donors = pairs.texture_sources(rows)
    assert donors == role['donors']
    checkpoint = pairs.PRIOR/'candidate.pt'
    assert pairs.digest(checkpoint) == role['initial_sha256']
    pairs.write_json(OUT/'selection.json',{'representative_fruits':stage_ids,'regression_fruits':regression,
                        'independent_fruits':independent,'classifier_sha256':pairs.digest(calibration.OUT/'classifier.json'),
                        'checkpoint_sha256':role['initial_sha256'],'donors':donors,'updates':0,'max_fits':MAX_FITS})
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    device = torch.device('mps')
    model = LeafContextNet()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval().to(device)
    counts = Counter()
    old_selector, old_out, old_limit = component.apply_classifier,component.OUT,component.MAX_WALL_SECONDS
    component.apply_classifier,component.OUT,component.MAX_WALL_SECONDS = make_selector(threshold,counts),OUT,LIMIT_SECONDS
    old_infer = component.infer_batch
    component.infer_batch = before_area_inference(old_infer)
    try:
        for stage,ids,chips,seed in (('representative',stage_ids,train_chips,pairs.SEED+797),
                                     ('regression',regression,train_chips,pairs.SEED+517),
                                     ('independent',independent,check_chips,pairs.SEED+541)):
            cases = component.make_cases(rows,ids,chips,seed,False,True,matched_rates={.05,.10,.15})
            outputs,_ = component.evaluate_cases(model,device,cases,classifier,started,stage,save_components=True)
            gate = component.independent_gate(outputs) if stage=='independent' else component.preflight_gate(outputs)
            passed = gate['controlled_gate_pass'] if stage=='independent' else gate['pass']
            pairs.write_json(OUT/f'{stage}_cases.json',outputs)
            pairs.write_json(OUT/f'{stage}_gate.json',gate)
            if not passed:
                pairs.write_json(OUT/'summary.json',{'stage':stage,'gate_pass':False,'updates':0,
                                                     'arc_counts':dict(counts),'elapsed_seconds':time.monotonic()-started})
                return
        natural = component.natural_review(model,device,rows,classifier,started)
        pairs.write_json(OUT/'summary.json',{'stage':'natural','gate_pass':natural['position_gate_pass'],
                        'natural':natural,'updates':0,'arc_counts':dict(counts),'elapsed_seconds':time.monotonic()-started})
    finally:
        component.infer_batch = old_infer
        component.apply_classifier,component.OUT,component.MAX_WALL_SECONDS = old_selector,old_out,old_limit


if __name__ == '__main__':
    main()
