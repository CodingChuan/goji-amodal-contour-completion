#!/usr/bin/env python3
"""Run the frozen bounded-Bezier leaf-rescue protocol using Run41 helpers."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners import run_draft5_bilateral_local_tangent_leaf_rescue as run41
from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as pairs
from experiments.runners import run_draft5_leaf_context_component_verification as component
from experiments.runners import run_draft5_leaf_context_training_only_operating_point as calibration
from experiments.runners import run_draft5_leaf_context_arc_contact_preflight as run40
from stereo_goji import draft5_bilateral_bounded_bezier_leaf_rescue as bezier
from stereo_goji import draft5_bilateral_local_tangent_leaf_rescue as tangent
from stereo_goji import draft5_local_smooth_arc as smooth_arc
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT = pairs.BASE / '2026-11-08_run42_bilateral_bounded_bezier_leaf_rescue'
PLAN = ROOT / 'docs/experiment_plans/draft5_contour_endpoint_v1/bilateral_bounded_bezier_leaf_rescue.md'
RUN41_OUT = pairs.BASE / '2026-11-08_run41_bilateral_local_tangent_leaf_rescue'
RUN37, RUN40, PRIOR = calibration.OUT, run40.OUT, pairs.PRIOR
SEED = pairs.SEED
SIDE_RATES = run41.SIDE_RATES
MAX_WALL_SECONDS = 120.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def snapshot_sources():
    sources = [PLAN, Path(__file__), Path(run41.__file__), Path(tangent.__file__),
               Path(bezier.__file__), Path(smooth_arc.__file__), Path(component.__file__),
               Path(calibration.__file__), Path(pairs.__file__), Path(run40.__file__)]
    record = {}
    for source in sources:
        rel = source.relative_to(ROOT)
        target = OUT / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_hash, snapshot_hash = digest(source), digest(target)
        if source_hash != snapshot_hash:
            raise RuntimeError(f'source snapshot mismatch: {rel}')
        record[str(rel)] = {'source_sha256': source_hash, 'snapshot_sha256': snapshot_hash}
    return record


def save_replay_masks(cases, outputs, model, device, classifier, counters):
    root = OUT / 'replay_masks'
    root.mkdir(parents=True, exist_ok=True)
    sheet_rows = []
    paths = ('run32_raw', 'run37_primary', 'automatic', 'synthetic_leaf_geometry')
    for case, row in zip(cases, outputs):
        masks = {name: run41.next_path_mask(model, device, case, classifier, name) for name in paths}
        stem = f"{case['view']}_{case['location']}"
        for name, mask in masks.items():
            Image.fromarray(mask.astype(np.uint8) * 255).save(root / f'{stem}_{name}.png')
        Image.fromarray(case['seen'].astype(np.uint8) * 255).save(root / f'{stem}_seen.png')
        Image.fromarray(case['synthetic_leaf'].astype(np.uint8) * 255).save(root / f'{stem}_given_leaf.png')
        sheet_rows.append({'view': case['view'], 'location': case['location'], '_image': case['image'],
            '_seen': case['seen'], '_raw': masks['run32_raw'], '_primary': masks['run37_primary'],
            '_automatic': masks['automatic'], '_synthetic': masks['synthetic_leaf_geometry']})
    run41.save_replay_sheet(sheet_rows, OUT / 'run40_replay_contact_sheet.png')


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=False)
    old_geometry = run41.complete_side_arcs
    old_threshold = component.PROBABILITY_THRESHOLD
    run41.complete_side_arcs = bezier.complete_side_arcs
    try:
        sources = snapshot_sources()
        upstream = {'run37': run41.verify_inventory(RUN37), 'run40': run41.verify_inventory(RUN40),
                    'run41': run41.verify_inventory(RUN41_OUT)}
        if not all(item['all_match'] for item in upstream.values()):
            raise RuntimeError('frozen upstream hash inventory mismatch')
        prior_independent = RUN41_OUT / 'independent_cases.json'
        if prior_independent.exists():
            raise RuntimeError('Run41 already scored the planned independent batch')

        classifier_record = json.loads((RUN37 / 'classifier.json').read_text(encoding='utf-8'))
        classifier = {'mean': np.asarray(classifier_record['standardization_mean']),
            'scale': np.asarray(classifier_record['standardization_scale']),
            'coefficients': np.asarray(classifier_record['coefficients']),
            'intercept': float(classifier_record['intercept'])}
        threshold = float(classifier_record['threshold'])
        rows, fit_ids, _ = pairs.input_roster()
        role = json.loads((pairs.OUT / 'selection.json').read_text(encoding='utf-8'))
        train_ids, regression_ids, independent_ids = role['train_fruits'], role['development_probe_fruits'], role['check_fruits']
        if train_ids + regression_ids != fit_ids or len(independent_ids) != 12 or set(independent_ids) & set(fit_ids):
            raise AssertionError('Run34 frozen fruit roles changed')
        hash_order = sorted(train_ids, key=lambda fid: hashlib.sha256(
            f'leaf-global-arc-check-v1:{fid}'.encode()).hexdigest())
        representative_ids = hash_order[48:60]
        if len(representative_ids) != 12 or set(representative_ids) & set(
                json.loads((RUN41_OUT / 'selection.json').read_text())['representative_fruits']):
            raise AssertionError('Run42 representative fruit slice changed or overlaps Run41')
        train_chips, check_chips, donors = pairs.texture_sources(rows)
        if donors != role['donors']:
            raise AssertionError('Run34 frozen texture donor list changed')
        checkpoint = PRIOR / 'candidate.pt'
        checkpoint_hash = digest(checkpoint)
        if checkpoint_hash != role['initial_sha256']:
            raise AssertionError('frozen Run32 checkpoint hash changed')
        run40_selection = json.loads((RUN40 / 'selection.json').read_text(encoding='utf-8'))
        selection = {'representative_fruits': representative_ids, 'independent_fruits': independent_ids,
            'hash_order_prefix': 'leaf-global-arc-check-v1:', 'hash_order_slice': [48, 60],
            'training_textures': donors[:6], 'independent_textures': donors[6:],
            'classifier_sha256': digest(RUN37 / 'classifier.json'), 'classifier_threshold': threshold,
            'checkpoint_sha256': checkpoint_hash, 'representative_seed': SEED + 907,
            'independent_seed': SEED + 541, 'run40_replay_fruits': run40_selection['representative_fruits'],
            'scope': {'controls': sorted(run41.SCOPED_CONTROLS), 'side_rates': SIDE_RATES, 'tips': False},
            'mps_updates': 0, 'run41_independent_scored': False}
        write_json(OUT / 'selection.json', selection)
        write_json(OUT / 'source_snapshot_hashes.json', sources)
        write_json(OUT / 'upstream_integrity.json', upstream)

        torch.set_num_threads(2)
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable for frozen Run32 inference')
        device = torch.device('mps')
        model = LeafContextNet()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model.eval().to(device)
        component.PROBABILITY_THRESHOLD = threshold
        counters = defaultdict(int)
        synthetic = run41.synthetic_geometry_check()
        write_json(OUT / 'synthetic_geometry_check.json', synthetic)
        if not synthetic['passed']:
            write_json(OUT / 'summary.json', {'stage': 'stopped_synthetic_geometry_check',
                'gate_pass': False, 'mps_updates': 0, 'elapsed_seconds': time.monotonic() - started})
            print('Run42 stopped at synthetic geometry check.')
            return

        replay_cases = []
        replay_ids = set(run40_selection['representative_fruits'])
        for case in run41.scoped_cases(rows, replay_ids, train_chips, SEED + 797, True):
            if (case['view'] == '211_left' and case['location'] == 'neighbor_side' and case['case_kind'] == 'base') or \
               (case['view'] == '409_right' and case['location'] == 'side' and case['rate'] == 0.05 and case['case_kind'] == 'base'):
                replay_cases.append(case)
        if len(replay_cases) != 2:
            raise AssertionError(f'fixed Run40 replay reconstruction returned {len(replay_cases)} cases')
        replay = run41.run_case_batch(model, device, replay_cases, classifier, counters, started, 'fixed replay')
        for row in replay:
            row['replay_only'] = True
        write_json(OUT / 'run40_replay_cases.json', replay)
        save_replay_masks(replay_cases, replay, model, device, classifier, counters)

        stages = [('representative', representative_ids, train_chips, SEED + 907, False)]
        for stage, ids, chips, seed, independent in stages:
            cases = list(run41.scoped_cases(rows, ids, chips, seed, True))
            if len(cases) > 300:
                raise AssertionError(f'{stage} exceeds frozen 300-case cap: {len(cases)}')
            results = run41.run_case_batch(model, device, cases, classifier, counters, started, stage)
            stage_gate = run41.gate(results, independent=independent)
            write_json(OUT / f'{stage}_cases.json', results)
            write_json(OUT / f'{stage}_gate.json', stage_gate)
            passed = bool(stage_gate['routes']['automatic']['pass'])
            if not passed:
                write_json(OUT / 'summary.json', {'stage': stage, 'gate_pass': False,
                    'route_gate': stage_gate['routes']['automatic'], 'groups': stage_gate['groups'],
                    'synthetic_geometry_check_pass': True, 'run40_replay': replay,
                    'geometry_counts': dict(counters), 'mps_updates': 0,
                    'elapsed_seconds': time.monotonic() - started})
                print(f'Run42 stopped at {stage} gate.')
                return

        # The independent batch is opened only after the representative gate passes.
        if bool(json.loads((OUT / 'representative_gate.json').read_text())['routes']['automatic']['pass']):
            cases = list(run41.scoped_cases(rows, independent_ids, check_chips, SEED + 541, True))
            if len(cases) > 300:
                raise AssertionError(f'independent exceeds frozen 300-case cap: {len(cases)}')
            results = run41.run_case_batch(model, device, cases, classifier, counters, started, 'independent')
            stage_gate = run41.gate(results, independent=True)
            write_json(OUT / 'independent_cases.json', results)
            write_json(OUT / 'independent_gate.json', stage_gate)
            passed = bool(stage_gate['routes']['automatic']['pass'])
            write_json(OUT / 'summary.json', {'stage': 'independent', 'gate_pass': passed,
                'route_gate': stage_gate['routes']['automatic'], 'groups': stage_gate['groups'],
                'synthetic_geometry_check_pass': True, 'run40_replay': replay,
                'geometry_counts': dict(counters), 'mps_updates': 0,
                'elapsed_seconds': time.monotonic() - started})
            print(f'Run42 completed independent gate, pass={passed}')
        else:
            raise AssertionError('representative gate did not stop before independent')
    finally:
        run41.complete_side_arcs = old_geometry
        component.PROBABILITY_THRESHOLD = old_threshold


if __name__ == '__main__':
    main()
