#!/usr/bin/env python3
"""Calibrate a natural-only leaf head using fitting images, then score frozen routes."""

import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_draft5_natural_light_leaf_only_training as fit

OUT = fit.pairs.BASE / '2026-11-08_run44_natural_light_leaf_training_only_red_calibration'
PLAN = ROOT / 'docs/experiment_plans/draft5_contour_endpoint_v1/natural_light_leaf_training_only_red_calibration.md'


def load_model(state, device):
    model = fit.LeafContextNet()
    model.load_state_dict(state)
    return model.eval().to(device)


def red_probabilities(items, probabilities):
    return np.array([
        fit.full_probability(prob, sample['box'])[sample['negative']].mean()
        for sample, prob in zip(items, probabilities)
    ])


def bias_from_fit(items, old, logits):
    def feasible(bias):
        return np.all(red_probabilities(items, expit(logits + bias)) <= old)
    lower, upper = -64.0, 0.0
    if not feasible(lower):
        raise ValueError('fitting constraint is infeasible within the frozen interval')
    if feasible(upper):
        return upper
    for _ in range(32):
        midpoint = (lower + upper) / 2
        if feasible(midpoint):
            lower = midpoint
        else:
            upper = midpoint
    return lower


@torch.no_grad()
def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    source = fit.OUT
    assert not (source / 'natural_routes.json').exists()
    inventory = json.loads((source / 'output_hashes.json').read_text())
    assert all(fit.digest(source / path) == sha for path, sha in inventory.items())
    for path in (Path(__file__), PLAN, Path(fit.__file__), fit.TRAIN_RECEIPT):
        target = OUT / 'source_snapshot' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    device = torch.device('mps')
    baseline_state = torch.load(source / 'initial_run32.pt', map_location='cpu', weights_only=True)
    trained_state = torch.load(source / 'candidate.pt', map_location='cpu', weights_only=True)
    assert {k for k in baseline_state if not torch.equal(baseline_state[k], trained_state[k])} == {'leaf.weight', 'leaf.bias'}
    baseline = load_model(baseline_state, device)
    candidate = load_model(trained_state, device)
    rows, _, _ = fit.pairs.input_roster()
    spec = json.loads(fit.TRAIN_RECEIPT.read_text())['samples']
    train = [fit.make_sample(rows, view, item) for view, item in spec.items() if item['role'] == 'fit']
    assert len(train) == 11
    x, positive, negative = fit.as_tensors(train, device)
    initial = baseline(x)
    trained = candidate(x)
    assert torch.equal(initial[:, 1], trained[:, 1])
    red_before = red_probabilities(train, initial[:, 0].sigmoid().cpu().numpy())
    increment = bias_from_fit(train, red_before, trained[:, 0].cpu().numpy())
    fit.write_json(OUT / 'calibration.json', {
        'fit_views': [item['view'] for item in train], 'bias_increment': increment,
        'source_checkpoint_sha256': inventory['candidate.pt'], 'training_updates': 0})
    trained_state['leaf.bias'] = trained_state['leaf.bias'] + increment
    torch.save(trained_state, OUT / 'candidate.pt')
    candidate = load_model(torch.load(OUT / 'candidate.pt', map_location='cpu', weights_only=True), device)
    calibrated = candidate(x)
    assert torch.equal(calibrated[:, 1], initial[:, 1])
    fit_red = red_probabilities(train, calibrated[:, 0].sigmoid().cpu().numpy())
    original_loss = float(fit.masked_loss(baseline, x, positive, negative).cpu())
    calibrated_loss = float(fit.masked_loss(candidate, x, positive, negative).cpu())
    fit_ok = bool(np.all(fit_red <= red_before) and calibrated_loss < original_loss)
    probe = [fit.make_sample(rows, view, item) for view, item in spec.items() if item['role'] == 'probe']
    assert len(probe) == 3
    before, old_red = fit.response_table(baseline, probe, device)
    after, new_red = fit.response_table(candidate, probe, device)
    gate = fit_ok and new_red <= old_red and all(row['positive_max_probability'] >= .5 for row in after)
    summary = {'stage': 'probe', 'probe_pass': gate, 'bias_increment': increment, 'updates': 0,
               'fit_losses': [original_loss, calibrated_loss], 'fit_red_deltas': (fit_red-red_before).tolist(),
               'probe_red_means': [old_red, new_red], 'natural_scored': False}
    fit.write_json(OUT / 'development_probe.json', {'before': before, 'after': after, **summary})
    fit.write_json(OUT / 'summary.json', summary)
    if not gate:
        return

    receipt = json.loads(fit.pairs.NATURAL.read_text())
    review = json.loads(fit.pairs.REVIEW.read_text())
    reserve = set(receipt['views']) | set(receipt['clear_controls'])
    assert not {v.split('_')[0] for v in reserve} & {v.split('_')[0] for v in spec}
    for path in (fit.pairs.NATURAL, fit.pairs.REVIEW):
        target = OUT / 'source_snapshot' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    raw = json.loads((fit.RUN37 / 'classifier.json').read_text())
    classifier = {'mean': np.array(raw['standardization_mean']), 'scale': np.array(raw['standardization_scale']),
                  'coefficients': np.array(raw['coefficients']), 'intercept': raw['intercept']}
    old_out, old_threshold = fit.OUT, fit.component.PROBABILITY_THRESHOLD
    fit.OUT, fit.component.PROBABILITY_THRESHOLD = OUT, raw['threshold']
    try:
        natural = fit.natural_score(rows, baseline, candidate, classifier, device, receipt, review)
    finally:
        fit.OUT, fit.component.PROBABILITY_THRESHOLD = old_out, old_threshold
    route_names = natural['route_summary']
    view_hits = {route: sum(row['route_details'][route]['point_matches'] > 0 for row in natural['cases'])
                 for route in route_names}
    summary.update(stage='natural', natural_scored=True, view_hits=view_hits,
                   natural_route_summary=route_names, elapsed_seconds=time.monotonic()-started)
    fit.write_json(OUT / 'natural_routes.json', natural)
    fit.write_json(OUT / 'summary.json', summary)
    print('natural views within 4px', view_hits)


if __name__ == '__main__':
    main()
