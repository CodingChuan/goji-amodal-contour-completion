#!/usr/bin/env python3
"""Calibrate the frozen leaf-component operating point on Run34's 88 fit fruits."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners import run_draft5_leaf_context_component_verification as run36
from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as run34
from experiments.runners import run_draft5_leaf_context_adjacent_negatives as adjacent
from experiments.runners import run_draft5_leaf_context_preflight as preflight
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT = run34.BASE / '2026-11-08_run37_leaf_context_training_only_operating_point'
RUN34 = run34.OUT
RUN35 = run34.BASE / '2026-11-08_run35_leaf_context_frozen_residual'
RUN36 = run36.OUT
PRIOR = run34.PRIOR
SPLIT_PREFIX = 'leaf-component-calibration-v1:'
MAX_ITERATIONS = 24
MAX_WALL_SECONDS = 120.0
L2 = 0.03
FIXED_RATES = {0.05, 0.10, 0.15}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def elapsed(started):
    return time.monotonic() - started


def ensure_budget(started, stage):
    used = elapsed(started)
    if used > MAX_WALL_SECONDS:
        raise TimeoutError(f'Run37 wall-clock limit reached before {stage}: {used:.3f}s > 120s')


def verify_inventory(folder):
    folder = Path(folder)
    inventory_path = folder / 'output_hashes.json'
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    mismatches = []
    checked = {}
    for rel, expected in sorted(inventory.items()):
        path = folder / rel
        actual = sha256(path) if path.is_file() else None
        checked[rel] = {'expected_sha256': expected, 'actual_sha256': actual, 'matches': expected == actual}
        if expected != actual:
            mismatches.append(rel)
    return {'inventory_sha256': sha256(inventory_path), 'files_checked': len(checked),
            'all_match': not mismatches, 'mismatches': mismatches, 'files': checked}


def snapshot_sources():
    helper_snapshot = RUN36 / 'source_snapshot'
    relative_files = [
        Path('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_training_only_operating_point.md'),
        Path(__file__).relative_to(ROOT),
        Path('experiments/runners/run_draft5_leaf_context_component_verification.py'),
        Path('experiments/runners/run_draft5_leaf_context_counterfactual_pairs.py'),
        Path('experiments/runners/run_draft5_leaf_context_adjacent_negatives.py'),
        Path('experiments/runners/run_draft5_leaf_context_thin_blades.py'),
        Path('experiments/runners/run_draft5_leaf_context_preflight.py'),
        Path('experiments/runners/run_draft5_leaf_context_real_supervision.py'),
        Path('experiments/runners/run_draft5_leaf_coverage_trial.py'),
        Path('stereo_goji/draft5_leaf_context.py'),
        Path('docs/experiment_audits/draft5_contour_endpoint_v1/leaf_natural_reference_receipt.json'),
        Path('docs/experiment_audits/draft5_contour_endpoint_v1/leaf_context_thin_blades_original_review.json'),
    ]
    copied = {}
    for rel in relative_files:
        live = ROOT / rel
        use_live = rel in {
            Path(__file__).relative_to(ROOT),
            Path('docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_training_only_operating_point.md'),
        }
        source = live if use_live else helper_snapshot / rel
        if not source.is_file():
            raise FileNotFoundError(f'missing source snapshot file: {source}')
        target = OUT / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied[str(rel)] = {'source_sha256': sha256(source), 'snapshot_sha256': sha256(target)}
        if copied[str(rel)]['source_sha256'] != copied[str(rel)]['snapshot_sha256']:
            raise RuntimeError(f'source copy hash mismatch: {rel}')
    return copied


def fold_assignment(fruit_ids):
    ordered = sorted(fruit_ids, key=lambda fid: hashlib.sha256((SPLIT_PREFIX + fid).encode()).hexdigest())
    folds = [[], [], []]
    for i, fruit_id in enumerate(ordered):
        folds[i % 3].append(fruit_id)
    lookup = {fruit_id: fold for fold, ids in enumerate(folds) for fruit_id in ids}
    if set(lookup) != set(fruit_ids) or len(lookup) != len(fruit_ids):
        raise AssertionError('fold assignment is not a partition of the 88 fit fruits')
    return folds, lookup, [{'fruit_id': fid,
                            'assignment_hash': hashlib.sha256((SPLIT_PREFIX + fid).encode()).hexdigest(),
                            'fold': lookup[fid]} for fid in ordered]


def collect_training_components(model, device, rows, train_ids, textures, started):
    components = []
    batch = []

    def consume(items):
        for case, _, _, found in run36.infer_batch(model, device, items):
            fruit_id = case['view'].split('_')[0]
            for comp in found:
                components.append({'fruit_id': fruit_id, 'view': case['view'],
                    'location': case['location'], 'rate': case['rate'], 'case_kind': case['case_kind'],
                    'features': comp['features'].tolist(), 'positive': bool(comp['positive'])})
        ensure_budget(started, 'training feature extraction')

    cases = run36.make_cases(rows, train_ids, textures, run34.SEED + 503, True, True)
    for case in cases:
        batch.append(case)
        if len(batch) == 24:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    labels = Counter('positive' if item['positive'] else 'negative' for item in components)
    if not labels['positive'] or not labels['negative']:
        raise ValueError('training component table lacks both frozen labels')
    return components, {'training_component_rows': len(components), 'labels': dict(labels)}


def fit_fold_components(components, train_ids):
    chosen = [item for item in components if item['fruit_id'] in train_ids]
    classifier = run36.fit_classifier([item['features'] for item in chosen],
                                      [int(item['positive']) for item in chosen])
    return classifier, {'training_fruits': len(train_ids), 'training_components': len(chosen),
        'positive_components': classifier['training_positive_components'],
        'negative_components': classifier['training_negative_components'],
        'solver': classifier['solver'], 'mean': classifier['mean'].tolist(),
        'scale': classifier['scale'].tolist(), 'coefficients': classifier['coefficients'].tolist(),
        'intercept': classifier['intercept']}


def collect_oof_cases(model, device, rows, train_ids, textures, fold_lookup, classifiers, started):
    records = []
    batch = []

    def consume(items):
        for case, _, old, found in run36.infer_batch(model, device, items):
            fruit_id = case['view'].split('_')[0]
            fold = fold_lookup[fruit_id]
            classifier = classifiers[fold]
            component_rows = []
            hidden = case['reference'] & ~case['seen']
            for comp in found:
                p = run36.probability(classifier, comp['features'])
                component_rows.append({'probability': p, 'pixels': int(comp['mask'].sum()),
                    'correct_pixels': int((comp['mask'] & hidden).sum()),
                    'fraction_inside_reference': float(comp['fraction_inside_reference'])})
            baseline = adjacent.quantify(old, case['seen'], case['reference'])
            records.append({'fruit_id': fruit_id, 'fold': fold, 'view': case['view'],
                'location': case['location'], 'rate': case['rate'], 'case_kind': case['case_kind'],
                'hidden_pixels': int(hidden.sum()), 'seen_pixels': int(case['seen'].sum()),
                'reference_pixels': int(case['reference'].sum()),
                'baseline': baseline, 'components': component_rows})
        ensure_budget(started, 'out-of-fold inference')

    cases = run36.make_cases(rows, train_ids, textures, run34.SEED + 517, False, True,
                             matched_rates=FIXED_RATES)
    for case in cases:
        batch.append(case)
        if len(batch) == 24:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    return records


def metrics_at_threshold(records, threshold):
    evaluated = []
    for row in records:
        added = sum(component['pixels'] for component in row['components']
                    if component['probability'] >= threshold)
        correct = sum(component['correct_pixels'] for component in row['components']
                      if component['probability'] >= threshold)
        hidden = row['hidden_pixels']
        recovered = bool(hidden and correct >= 0.10 * hidden)
        intersection = row['seen_pixels'] + correct
        union = row['seen_pixels'] + added + row['reference_pixels'] - intersection
        iou = intersection / union if union else 1.0
        evaluated.append({'view': row['view'], 'location': row['location'], 'rate': row['rate'],
            'case_kind': row['case_kind'], 'added': added, 'correct': correct, 'hidden': hidden,
            'recovered': recovered, 'iou': iou, 'baseline': row['baseline']})
    return evaluated


def select_threshold(oof_records, started):
    probabilities = sorted({component['probability'] for row in oof_records
                            for component in row['components']}, reverse=True)
    sweep = []
    chosen = None
    for threshold in probabilities:
        gate = run36.preflight_gate(metrics_at_threshold(oof_records, threshold))
        sweep.append({'threshold': threshold, 'gate_pass': gate['pass'], 'gate': gate})
        if gate['pass'] and chosen is None:
            chosen = threshold
            break
        if len(sweep) % 64 == 0:
            ensure_budget(started, 'OOF threshold sweep')
    return chosen, sweep, len(probabilities)


def snapshot_upstream():
    dirs = {'run34': RUN34, 'run35': RUN35, 'run36': RUN36}
    inventories = {name: verify_inventory(folder) for name, folder in dirs.items()}
    prior_inventory = json.loads((PRIOR / 'output_hashes.json').read_text(encoding='utf-8'))
    checkpoint_hash = sha256(PRIOR / 'candidate.pt')
    inventories['run32_checkpoint'] = {'expected_sha256': prior_inventory['candidate.pt'],
                                       'actual_sha256': checkpoint_hash,
                                       'matches': checkpoint_hash == prior_inventory['candidate.pt']}
    if not all(item['all_match'] for item in inventories.values() if isinstance(item, dict) and 'all_match' in item):
        raise RuntimeError('prior Run34/35/36 evidence hash mismatch')
    if not inventories['run32_checkpoint']['matches']:
        raise RuntimeError('Run32 checkpoint hash mismatch')
    write_json(OUT / 'upstream_integrity.json', inventories)
    return checkpoint_hash


def main():
    global MODEL, DEVICE
    started = time.monotonic()
    if OUT.exists():
        unexpected = [path.name for path in OUT.iterdir() if path.name != 'implementation_checks']
        if unexpected:
            raise FileExistsError(f'Result root already contains Run37 artifacts: {unexpected}')
    else:
        OUT.mkdir(parents=True)
    write_json(OUT / 'run_state.json', {'stage': 'started', 'started_unix_seconds': time.time(),
        'wall_seconds_limit': MAX_WALL_SECONDS, 'mps_updates': 0, 'threshold_frozen': False,
        'development_released': False, 'independent_released': False})
    checkpoint_hash = snapshot_upstream()
    source_hashes = snapshot_sources()
    from experiments.runners.run_draft5_leaf_coverage_trial import MANIFEST
    from experiments.runners.run_draft5_leaf_context_preflight import SPLITS
    rows, fit_ids, _ = run34.input_roster()
    run34_selection = json.loads((RUN34 / 'selection.json').read_text(encoding='utf-8'))
    train_ids = run34_selection['train_fruits']
    development_ids = run34_selection['development_probe_fruits']
    if train_ids + development_ids != fit_ids or len(train_ids) != 88 or len(development_ids) != 8:
        raise AssertionError('Run34 fit-fruit roster changed')
    folds, fold_lookup, fold_records = fold_assignment(train_ids)
    train_textures, check_textures, donors = run34.texture_sources(rows)
    if donors != run34_selection['donors'] or checkpoint_hash != run34_selection['initial_sha256']:
        raise AssertionError('Run34 frozen training textures or Run32 checkpoint changed')
    provenance = {'manifest_sha256': sha256(MANIFEST), 'split_sha256': sha256(SPLITS),
        'run34_selection_sha256': sha256(RUN34 / 'selection.json'),
        'run32_checkpoint_sha256': checkpoint_hash,
        'run34_inventory_sha256': sha256(RUN34 / 'output_hashes.json'),
        'run35_inventory_sha256': sha256(RUN35 / 'output_hashes.json'),
        'run36_inventory_sha256': sha256(RUN36 / 'output_hashes.json')}
    write_json(OUT / 'fold_assignment.json', {'hash_prefix': SPLIT_PREFIX,
        'method': 'sort by SHA-256 then assign sorted items interleaved across three folds',
        'fold_sizes': [len(ids) for ids in folds], 'assignment': fold_records})
    write_json(OUT / 'selection.json', {'training_fruits': train_ids,
        'training_textures': donors[:6], 'fixed_independent_texture_sources': donors[6:],
        'prior_checkpoint_sha256': checkpoint_hash, 'data_provenance': provenance,
        'budget': {'run36_elapsed_seconds': 31.2519, 'prior_cumulative_training_validation_seconds': 229.077,
                  'run37_added_wall_seconds_limit': MAX_WALL_SECONDS,
                  'cpu_iterations_per_fit_limit': MAX_ITERATIONS,
                  'cpu_iterations_added_total_limit': 96,
                  'cpu_iterations_prior_total': 13, 'cpu_iteration_cumulative_limit': 128,
                  'prior_mps_updates': 1536, 'run37_mps_updates': 0,
                  'prior_plus_planned_mps_update_limit': 1792},
        'frozen_classifier': {'l2': L2, 'class_balanced': True,
                              'max_iterations_per_fit': MAX_ITERATIONS}})
    write_json(OUT / 'source_snapshot_hashes.json', source_hashes)

    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable for frozen Run32 inference')
    DEVICE = torch.device('mps')
    MODEL = LeafContextNet()
    MODEL.load_state_dict(torch.load(PRIOR / 'candidate.pt', map_location='cpu', weights_only=True))
    MODEL.eval().to(DEVICE)
    write_json(OUT / 'runtime.json', {'python': sys.version, 'torch': torch.__version__,
        'numpy': np.__version__, 'scipy': __import__('scipy').__version__,
        'device': str(DEVICE), 'mps_updates': 0})

    prior_max_iterations = run36.MAX_ITERATIONS
    prior_wall_limit = run36.MAX_WALL_SECONDS
    run36.MAX_ITERATIONS = MAX_ITERATIONS
    run36.MAX_WALL_SECONDS = MAX_WALL_SECONDS
    try:
        training_components, training_summary = collect_training_components(
            MODEL, DEVICE, rows, train_ids, train_textures, started)
        write_json(OUT / 'training_component_table.json', training_components)
        write_json(OUT / 'training_component_summary.json', training_summary)
        fit_diagnostics = []
        fold_classifiers = {}
        for fold, heldout_ids in enumerate(folds):
            ensure_budget(started, f'fold {fold} classifier fit')
            fit_ids_fold = [fid for fid in train_ids if fold_lookup[fid] != fold]
            classifier, diagnostic = fit_fold_components(training_components, fit_ids_fold)
            fit_diagnostics.append({'fold': fold, 'heldout_fruits': heldout_ids, **diagnostic})
            fold_classifiers[fold] = classifier
        write_json(OUT / 'fold_classifiers.json', fit_diagnostics)
        oof_records = collect_oof_cases(MODEL, DEVICE, rows, train_ids, train_textures,
                                        fold_lookup, fold_classifiers, started)
        write_json(OUT / 'out_of_fold_case_components.json', oof_records)
        ensure_budget(started, 'OOF threshold sweep')
        selected_threshold, sweep, candidate_count = select_threshold(oof_records, started)
        write_json(OUT / 'oof_threshold_sweep.json', {'threshold_candidate_count': candidate_count,
            'threshold_candidates_from_oof_probabilities_only': True,
            'maximum_feasible_threshold': selected_threshold,
            'oof_training_gate_pass': selected_threshold is not None,
            'constraints': {'side_tip_recovery_each_group_at_least': 0.90,
                            'three_original_negative_controls_no_more_false_fill_than_baseline': True,
                            'six_same_leaf_behind_controls_at_least_half_fewer_false_fills': True},
            'sweep': sweep, 'elapsed_seconds': elapsed(started)})
        if selected_threshold is None:
            write_json(OUT / 'summary.json', {'stage': 'stopped_no_feasible_oof_training_threshold',
                'oof_training_gate_pass': False, 'development_preflight_run': False,
                'independent_matrix_run': False, 'natural_review_run': False,
                'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
            write_json(OUT / 'run_state.json', {'stage': 'oof_gate_failed_frozen',
                'finished_unix_seconds': time.time(), 'elapsed_seconds': elapsed(started),
                'threshold_frozen': False, 'development_released': False,
                'independent_released': False, 'mps_updates': 0})
            print('Run37 training-only OOF gate failed; 8-fruit preflight and independent set remain unopened.')
            return

        # Freeze the OOF-selected threshold before fitting all 88 or releasing the fixed 8.
        write_json(OUT / 'threshold_freeze.json', {'threshold': selected_threshold,
            'source': 'largest feasible actual out-of-fold training probability',
            'selected_before_full_88_refit': True, 'development_or_independent_scores_used': False,
            'oof_gate': next(item['gate'] for item in sweep if item['threshold'] == selected_threshold)})
        full_classifier, full_diagnostics = fit_fold_components(training_components, train_ids)
        total_iterations = sum(item['solver']['iterations'] for item in fit_diagnostics) + \
                            full_diagnostics['solver']['iterations']
        if total_iterations > 96 or any(item['solver']['iterations'] > MAX_ITERATIONS for item in fit_diagnostics + [full_diagnostics]):
            raise RuntimeError('CPU optimizer cumulative/per-fit iteration bound exceeded')
        run36.PROBABILITY_THRESHOLD = float(selected_threshold)
        write_json(OUT / 'classifier.json', {'threshold': selected_threshold,
            'feature_names': run36.FEATURE_NAMES, 'standardization_mean': full_classifier['mean'].tolist(),
            'standardization_scale': full_classifier['scale'].tolist(),
            'coefficients': full_classifier['coefficients'].tolist(),
            'intercept': full_classifier['intercept'], 'solver': full_classifier['solver'],
            'training_rows': full_classifier['training_rows'],
            'training_positive_components': full_classifier['training_positive_components'],
            'training_negative_components': full_classifier['training_negative_components'],
            'cumulative_cpu_optimizer_iterations': total_iterations,
            'fold_iterations': [item['solver']['iterations'] for item in fit_diagnostics],
            'full_88_iterations': full_diagnostics['solver']['iterations']})
        ensure_budget(started, 'fixed 8-fruit engineering regression')
        fixed_roles = json.loads((RUN34 / 'selection.json').read_text(encoding='utf-8'))
        dev_ids = fixed_roles['development_probe_fruits']
        check_ids = fixed_roles['check_fruits']
        if len(dev_ids) != 8 or len(check_ids) != 12 or set(dev_ids) & set(train_ids) or set(check_ids) & set(train_ids):
            raise AssertionError('Run34 fixed development/independent role assignment changed')
        write_json(OUT / 'released_roles.json', {'development_probe_fruits': dev_ids,
            'independent_check_fruits': check_ids, 'released_after_oof_threshold_freeze': True})
        dev_cases = run36.make_cases(rows, dev_ids, train_textures, run34.SEED + 517, False, True,
                                     matched_rates=FIXED_RATES)
        dev_rows, dev_components = run36.evaluate_cases(MODEL, DEVICE, dev_cases,
            full_classifier, started, 'fixed 8-fruit engineering regression', save_components=True)
        dev_gate = run36.preflight_gate(dev_rows)
        write_json(OUT / 'fixed_8_preflight_cases.json', dev_rows)
        write_json(OUT / 'fixed_8_preflight.json', {'gate': dev_gate, 'groups': run36.summarize_rows(dev_rows),
            'candidate_components_by_group': dev_components, 'evaluated_cases': len(dev_rows),
            'threshold_was_not_reselected': True, 'elapsed_seconds': elapsed(started)})
        if not dev_gate['pass']:
            write_json(OUT / 'summary.json', {'stage': 'stopped_fixed_8_preflight_failure',
                'oof_training_gate_pass': True, 'threshold': selected_threshold,
                'fixed_8_preflight_pass': False, 'independent_matrix_run': False,
                'natural_review_run': False, 'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
            write_json(OUT / 'run_state.json', {'stage': 'fixed_8_gate_failed_frozen',
                'finished_unix_seconds': time.time(), 'elapsed_seconds': elapsed(started),
                'threshold_frozen': True, 'development_released': True,
                'independent_released': False, 'mps_updates': 0})
            print('Run37 OOF threshold passed, fixed 8-fruit regression failed; independent set remains unopened.')
            return

        write_json(OUT / 'run_state.json', {'stage': 'fixed_8_passed-independent_released',
            'elapsed_seconds': elapsed(started), 'threshold_frozen': True,
            'development_released': True, 'independent_released': True, 'mps_updates': 0})
        ensure_budget(started, 'independent 12-fruit matrix')
        independent_cases = run36.make_cases(rows, check_ids, check_textures,
            run34.SEED + 541, False, True, matched_rates=FIXED_RATES)
        independent_rows, independent_components = run36.evaluate_cases(MODEL, DEVICE, independent_cases,
            full_classifier, started, 'independent 12-fruit matrix', save_components=True)
        independent = run36.independent_gate(independent_rows)
        write_json(OUT / 'independent_cases.json', independent_rows)
        write_json(OUT / 'independent_gate.json', {'gate': independent,
            'candidate_components_by_group': independent_components,
            'evaluated_cases': len(independent_rows), 'threshold_was_not_reselected': True,
            'elapsed_seconds': elapsed(started)})
        natural = {}
        if independent['controlled_gate_pass']:
            ensure_budget(started, 'natural receipt review')
            run36.OUT = OUT
            natural = run36.natural_review(MODEL, DEVICE, rows, full_classifier, started)
        write_json(OUT / 'summary.json', {'stage': 'independent_matrix_evaluated',
            'oof_training_gate_pass': True, 'threshold': selected_threshold,
            'fixed_8_preflight_pass': True,
            'independent_controlled_gate_pass': independent['controlled_gate_pass'],
            'independent_gate': independent, 'natural': natural,
            'independent_matrix_run': True, 'natural_review_run': bool(natural),
            'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
        write_json(OUT / 'run_state.json', {'stage': 'complete', 'finished_unix_seconds': time.time(),
            'elapsed_seconds': elapsed(started), 'threshold_frozen': True,
            'development_released': True, 'independent_released': True,
            'independent_controlled_gate_pass': independent['controlled_gate_pass'],
            'natural_review_run': bool(natural), 'mps_updates': 0})
        print(f'Run37 complete: OOF threshold={selected_threshold:.8g}, fixed 8 pass, '
              f"independent gate={independent['controlled_gate_pass']}, natural reviewed={bool(natural)}, "
              f'elapsed={elapsed(started):.3f}s')
    finally:
        run36.MAX_ITERATIONS = prior_max_iterations
        run36.MAX_WALL_SECONDS = prior_wall_limit


if __name__ == '__main__':
    MODEL = None
    DEVICE = None
    main()
