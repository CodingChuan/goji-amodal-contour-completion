#!/usr/bin/env python3
"""Run the frozen Run36 component-level leaf-context verification."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as run34
from experiments.runners import run_draft5_leaf_context_thin_blades as natural_review_module
from experiments.runners import run_draft5_leaf_context_preflight as preflight
from experiments.runners import run_draft5_leaf_context_adjacent_negatives as adjacent
from stereo_goji.draft5_leaf_context import LeafContextNet

OUT = run34.BASE / '2026-11-08_run36_leaf_context_component_verification'
PLAN = ROOT / 'docs/experiment_plans/draft5_contour_endpoint_v1/leaf_context_component_verification.md'
RUN34 = run34.OUT
RUN35 = run34.BASE / '2026-11-08_run35_leaf_context_frozen_residual'
PRIOR = run34.PRIOR
FEATURE_NAMES = (
    'mean_hidden_probability',
    'mean_leaf_probability',
    'component_area_over_visible_area',
    'mean_distance_to_visible_contour_px',
    'visible_contact_fraction',
    'fraction_inside_visible_convex_hull',
    'axial_centroid_position',
    'axial_span_fraction',
)
MAX_WALL_SECONDS = 180.0
L2 = 0.03
MAX_ITERATIONS = 128
PROBABILITY_THRESHOLD = 0.5


def elapsed(started):
    return time.monotonic() - started


def ensure_time(started, label):
    used = elapsed(started)
    if used > MAX_WALL_SECONDS:
        raise TimeoutError(f'Run36 cumulative wall-time exceeded 180 s before {label}: {used:.3f} s')


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_inventory(root):
    inventory_path = root / 'output_hashes.json'
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    checked = {}
    mismatches = []
    for rel, expected in sorted(inventory.items()):
        path = root / rel
        actual = sha256(path) if path.is_file() else None
        checked[rel] = {'expected_sha256': expected, 'actual_sha256': actual,
                        'matches': actual == expected}
        if actual != expected:
            mismatches.append(rel)
    return {'inventory_sha256': sha256(inventory_path), 'files_checked': len(checked),
            'all_match': not mismatches, 'mismatches': mismatches, 'files': checked}


def snapshot_sources():
    sources = [
        PLAN,
        Path(__file__),
        Path(run34.__file__),
        Path(adjacent.__file__),
        Path(natural_review_module.__file__),
        Path(preflight.__file__),
        ROOT / 'experiments/runners/run_draft5_leaf_context_real_supervision.py',
        ROOT / 'experiments/runners/run_draft5_leaf_coverage_trial.py',
        ROOT / 'stereo_goji/draft5_leaf_context.py',
        run34.NATURAL,
        run34.REVIEW,
    ]
    copied = {}
    for source in sources:
        rel = source.relative_to(ROOT)
        target = OUT / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied[str(rel)] = {'sha256': sha256(source), 'snapshot_sha256': sha256(target)}
        if copied[str(rel)]['sha256'] != copied[str(rel)]['snapshot_sha256']:
            raise RuntimeError(f'source snapshot mismatch: {rel}')
    return copied


def convex_hull_mask(seen):
    points = np.argwhere(seen)
    if len(points) < 3:
        return seen.copy()
    try:
        hull = __import__('scipy.spatial', fromlist=['ConvexHull']).ConvexHull(points)
        vertices = points[hull.vertices]
    except Exception:
        return seen.copy()
    image = Image.new('1', (seen.shape[1], seen.shape[0]), 0)
    ImageDraw.Draw(image).polygon([(int(x), int(y)) for y, x in vertices], fill=1)
    return np.asarray(image, dtype=bool)


def axial_geometry(seen):
    points = np.argwhere(seen).astype(np.float64)
    center = points.mean(axis=0)
    centered = points - center
    values, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, int(np.argmax(values))]
    if axis[0] < 0 or (abs(axis[0]) < 1e-12 and axis[1] < 0):
        axis = -axis
    projection = centered @ axis
    low, high = float(projection.min()), float(projection.max())
    span = max(high - low, 1.0)
    return center, axis, low, span


def candidate_features(probabilities, seen, component):
    coords = np.argwhere(component)
    if not len(coords):
        raise ValueError('empty candidate component')
    area = len(coords)
    visible_area = int(seen.sum())
    if visible_area <= 0:
        raise ValueError('visible fruit mask is empty')
    ys, xs = coords.T
    distance = ndimage.distance_transform_edt(~seen)
    contact = ndimage.binary_dilation(seen, structure=np.ones((3, 3), dtype=bool))
    hull = convex_hull_mask(seen)
    center, axis, low, span = axial_geometry(seen)
    projection = (coords.astype(np.float64) - center) @ axis
    return np.asarray([
        float(probabilities[1][component].mean()),
        float(probabilities[0][component].mean()),
        area / visible_area,
        float(distance[component].mean()),
        float(contact[component].mean()),
        float(hull[component].mean()),
        float((projection.mean() - low) / span),
        float(np.ptp(projection) / span),
    ], dtype=np.float64)


def infer_batch(model, device, cases, batch_size=24):
    """Generate old-postprocessor components and their frozen feature vectors."""
    for offset in range(0, len(cases), batch_size):
        batch = cases[offset:offset + batch_size]
        prepared = [preflight.prepared(case['image'], case['seen']) for case in batch]
        data = torch.from_numpy(np.stack([item[0] for item in prepared])).to(
            device=device, dtype=torch.float32) / 255.0
        with torch.no_grad():
            logits = model(data)
            probability = logits.sigmoid().detach().cpu().numpy()
        if not np.isfinite(probability).all():
            raise FloatingPointError('non-finite frozen Run32 prediction')
        for case, (_, box), probs in zip(batch, prepared, probability):
            full_probs = []
            x0, y0, x1, y1 = box
            for channel in range(2):
                upscaled = np.asarray(Image.fromarray(probs[channel].astype(np.float32)).resize(
                    (x1 - x0, y1 - y0), Image.Resampling.BILINEAR), dtype=np.float32)
                canvas = np.zeros((256, 256), dtype=np.float32)
                canvas[y0:y1, x0:x1] = upscaled
                full_probs.append(canvas)
            full_probs = np.stack(full_probs)
            old = preflight.postprocess(probs, case['seen'], box)
            old = natural_review_module.filter_location(old, case['seen'])
            added = old & ~case['seen']
            labels, count = ndimage.label(added)
            components = []
            for label in range(1, count + 1):
                component = labels == label
                if not component.any():
                    continue
                features = candidate_features(full_probs, case['seen'], component)
                if 'reference' in case:
                    hidden = case['reference'] & ~case['seen']
                    fraction_inside = float((component & hidden).sum() / component.sum())
                    positive = fraction_inside >= 0.5
                else:
                    # Natural masks are inference inputs only; never inspect hidden pixels here.
                    fraction_inside = None
                    positive = None
                components.append({'mask': component, 'features': features,
                                   'positive': positive,
                                   'fraction_inside_reference': fraction_inside})
            yield case, full_probs, old, components


def make_cases(rows, ids, textures, seed, training, include_matched, matched_rates=None):
    for name, location, rate, image, seen, leaf, reference in adjacent.examples(
            rows, ids, textures, seed, training):
        fid, side = name.split('_')
        yield {'view': name, 'location': location, 'rate': float(rate), 'image': image,
               'seen': seen, 'reference': reference, 'case_kind': 'base'}
        if include_matched and rate and (matched_rates is None or float(rate) in matched_rates):
            original = adjacent.read_bound(rows[fid], side, 'image')
            behind, back_leaf = run34.behind_leaf(original, image, reference, leaf)
            if (back_leaf & reference).any() or not np.array_equal(behind[reference], original[reference]):
                raise AssertionError(f'matched behind-leaf construction failed for {name}')
            yield {'view': name, 'location': location, 'rate': float(rate), 'image': behind,
                   'seen': reference.copy(), 'reference': reference,
                   'case_kind': 'matched_same_leaf_behind'}


def add_case_result(case, prediction):
    return {'view': case['view'], 'location': case['location'], 'rate': case['rate'],
            'case_kind': case['case_kind'], **adjacent.quantify(prediction, case['seen'], case['reference'])}


def fit_classifier(features, labels):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or len(y) != len(x):
        raise ValueError('invalid feature/label matrix')
    if not np.isfinite(x).all() or set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError('component training set must be finite and contain both classes')
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    positive = int(y.sum())
    negative = int(len(y) - positive)
    weights = np.where(y == 1.0, len(y) / (2.0 * positive), len(y) / (2.0 * negative))

    def objective(theta):
        coefficients = theta[:-1]
        intercept = theta[-1]
        score = z @ coefficients + intercept
        loss = np.sum(weights * (np.logaddexp(0.0, score) - y * score)) / len(y)
        loss += 0.5 * L2 * np.dot(coefficients, coefficients)
        residual = weights * (expit(score) - y) / len(y)
        gradient = np.empty_like(theta)
        gradient[:-1] = z.T @ residual + L2 * coefficients
        gradient[-1] = residual.sum()
        return float(loss), gradient

    result = minimize(objective, np.zeros(z.shape[1] + 1), method='L-BFGS-B', jac=True,
                      options={'maxiter': MAX_ITERATIONS})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError('non-finite L-BFGS component classifier')
    if not result.success:
        raise RuntimeError(f'component classifier did not converge within frozen limit: {result.message}')
    return {'mean': mean, 'scale': scale, 'coefficients': result.x[:-1], 'intercept': float(result.x[-1]),
            'solver': {'method': 'L-BFGS-B', 'iterations': int(result.nit), 'function_evaluations': int(result.nfev),
                       'success': bool(result.success), 'message': str(result.message),
                       'max_iterations': MAX_ITERATIONS, 'l2': L2,
                       'class_balanced': True, 'intercept_penalized': False},
            'training_rows': len(y), 'training_positive_components': positive,
            'training_negative_components': negative}


def probability(classifier, features):
    scaled = (features - classifier['mean']) / classifier['scale']
    score = scaled @ classifier['coefficients'] + classifier['intercept']
    value = float(expit(score))
    if not np.isfinite(value):
        raise FloatingPointError('non-finite candidate acceptance probability')
    return value


def apply_classifier(components, seen, classifier):
    accepted = np.zeros_like(seen, dtype=bool)
    details = []
    for index, component in enumerate(components, start=1):
        score = probability(classifier, component['features'])
        accepted_component = score >= PROBABILITY_THRESHOLD
        if accepted_component:
            accepted |= component['mask']
        details.append({'component': index, 'pixels': int(component['mask'].sum()),
                        'acceptance_probability': score, 'accepted': bool(accepted_component),
                        'fraction_inside_reference': component['fraction_inside_reference']})
    if not np.all((seen | accepted)[seen]):
        raise AssertionError('component filter removed visible pixels')
    return seen | accepted, details


def summarize_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['case_kind'] == 'matched_same_leaf_behind':
            key = f"matched_{row['location']}_{row['rate']:.2f}"
        else:
            key = f"{row['location']}_{row['rate']:.2f}"
        groups[key].append(row)
    return {key: {'n': len(items), 'recovered': sum(row['recovered'] for row in items),
                  'false_fill': sum(row['added'] > 0 for row in items if row['case_kind'] != 'base' or not row['rate']),
                  'total_added_pixels': sum(row['added'] for row in items),
                  'true_added_pixels': sum(row['correct'] for row in items),
                  'mean_iou': float(np.mean([row['iou'] for row in items]))}
            for key, items in sorted(groups.items())}


def evaluate_cases(model, device, cases, classifier, started, stage, save_components=False):
    rows = []
    features_by_group = Counter()
    batch = []

    def consume(items):
        for case, _, old, components in infer_batch(model, device, items):
            prediction, details = apply_classifier(components, case['seen'], classifier)
            record = add_case_result(case, prediction)
            record['baseline'] = adjacent.quantify(old, case['seen'], case['reference'])
            record['retained_components'] = sum(item['accepted'] for item in details)
            record['candidate_components'] = len(details)
            if save_components:
                record['component_scores'] = details
            rows.append(record)
            features_by_group[record['location'] if record['case_kind'] == 'base' else 'matched_same_leaf_behind'] += len(details)
        ensure_time(started, f'{stage} evaluation')

    for case in cases:
        batch.append(case)
        if len(batch) >= 24:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    return rows, dict(features_by_group)


def train_components(model, device, rows, train_ids, textures, started):
    feature_rows = []
    labels = []
    group_counts = Counter()
    case_count = Counter()
    batch = []

    def consume(items):
        for case, _, _, components in infer_batch(model, device, items):
            case_count[f"{case['location']}|{case['case_kind']}"] += 1
            for comp in components:
                feature_rows.append(comp['features'])
                labels.append(int(comp['positive']))
                group_counts[f"{case['location']}|{'positive' if comp['positive'] else 'negative'}"] += 1
        ensure_time(started, 'component feature extraction')

    for case in make_cases(rows, train_ids, textures, run34.SEED + 503, True, True):
        batch.append(case)
        if len(batch) >= 24:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    classifier = fit_classifier(feature_rows, labels)
    return classifier, {'training_cases_by_group': dict(case_count),
                        'component_labels_by_group': dict(group_counts)}


def preflight_gate(rows):
    base_rows = [row for row in rows if row['case_kind'] == 'base']
    matched = [row for row in rows if row['case_kind'] == 'matched_same_leaf_behind']
    controls = {}
    control_pass = True
    for location in ('clear', 'neighbor_side', 'neighbor_shoulder'):
        selected = [row for row in base_rows if row['location'] == location]
        before = sum(row['baseline']['added'] > 0 for row in selected)
        after = sum(row['added'] > 0 for row in selected)
        controls[location] = {'n': len(selected), 'baseline_false_fill': before,
                              'candidate_false_fill': after, 'pass': after <= before}
        control_pass &= after <= before
    matched_before = sum(row['baseline']['added'] > 0 for row in matched)
    matched_after = sum(row['added'] > 0 for row in matched)
    matched_pass = matched_after <= matched_before // 2
    required = {}
    recovery_pass = True
    for location in ('side', 'tip'):
        for rate in (0.05, 0.10, 0.15):
            key = (location, rate)
            selected = [row for row in base_rows if row['location'] == location and row['rate'] == rate]
            recovered = sum(row['recovered'] for row in selected)
            fraction = recovered / len(selected) if selected else 0.0
            passed = bool(selected) and fraction >= 0.90
            required[f'{location}_{rate:.2f}'] = {'n': len(selected), 'recovered': recovered,
                                                  'recovery_fraction': fraction, 'required_fraction': 0.90,
                                                  'pass': passed}
            recovery_pass &= passed
    return {'original_negative_controls': controls,
            'same_leaf_behind': {'n': len(matched), 'baseline_false_fill': matched_before,
                                 'candidate_false_fill': matched_after,
                                 'maximum_candidate_false_fill': matched_before // 2,
                                 'pass': matched_pass},
            'required_recovery_groups': required,
            'negative_controls_pass': bool(control_pass), 'same_leaf_behind_pass': bool(matched_pass),
            'recovery_pass': bool(recovery_pass),
            'pass': bool(control_pass and matched_pass and recovery_pass)}


def independent_gate(rows):
    groups = summarize_rows(rows)
    required = [groups.get(f'{location}_{rate:.2f}', {}) for location in ('side', 'tip')
                for rate in (0.05, 0.10, 0.15)]
    controls = [groups.get(f'{name}_0.00', {}) for name in ('clear', 'neighbor_side', 'neighbor_shoulder')]
    precision = sum(row['correct'] for row in rows) / max(1, sum(row['added'] for row in rows))
    pass_gate = (precision >= 0.80 and all(group.get('false_fill', 10**9) <= 1 for group in controls)
                 and all(group.get('n', 0) > 0 and group['recovered'] / group['n'] >= 0.90
                         for group in required))
    return {'groups': groups, 'added_precision': precision, 'required_precision': 0.80,
            'negative_control_false_fill_limit': 1, 'controlled_gate_pass': bool(pass_gate)}


def natural_review(model, device, rows, classifier, started):
    references = json.loads(run34.NATURAL.read_text(encoding='utf-8'))['views']
    position_checks = []
    for name, reference in references.items():
        fid, side = name.split('_')
        row = rows[fid]
        if row[f'{side}_image_sha256'] != reference['image_sha256']:
            raise AssertionError(f'natural reference image hash mismatch: {name}')
        rgb = adjacent.read_bound(row, side, 'image')
        seen = adjacent.read_bound(row, side, 'mask') > 0
        case = {'image': rgb, 'seen': seen}
        _, _, old, components = next(infer_batch(model, device, [case], batch_size=1))
        full, details = apply_classifier(components, seen, classifier)
        added = full & ~seen
        coords = np.argwhere(added)
        points = np.asarray(reference['points_xy'])
        closest = None if not len(coords) else float(np.sqrt(np.min(np.sum(
            (coords[:, None, :] - points[None, :, ::-1]) ** 2, axis=-1))))
        position_checks.append({'view': name, 'added': int(added.sum()),
                                'leaf_point_distance_px': closest,
                                'location_matched': closest is not None and closest <= 4.0,
                                'candidate_components': len(details),
                                'retained_components': sum(item['accepted'] for item in details)})
        ensure_time(started, 'natural position checks')

    # Reuse the exact frozen Run34 visual review inventory and rendering layout.
    old_predict = natural_review_module.predict
    old_out = natural_review_module.OUT
    natural_review_module.OUT = OUT
    natural_review_module.predict = lambda _model, _device, rgb, seen: component_predict(
        model, device, rgb, seen, classifier)
    try:
        visual = natural_review_module.natural_check(rows, model, device,
            json.loads(run34.REVIEW.read_text(encoding='utf-8')))
    finally:
        natural_review_module.predict = old_predict
        natural_review_module.OUT = old_out
    negatives = [row for row in visual if row['label'] == 'no_clear_leaf_cover']
    summary = {'position_checks': position_checks, 'negative_controls': negatives,
               'position_gate_pass': bool(all(row['location_matched'] for row in position_checks)
                                          and all(not row['predicted'] for row in negatives)),
               'visual_review_required': True,
               'natural_visual_review_png': 'natural_visual_review.png',
               'retained_prediction_masks': sorted(path.name for path in OUT.glob('*_prediction.png'))}
    write_json(OUT / 'natural_review.json', summary)
    return summary


def component_predict(model, device, image, seen, classifier):
    case = {'image': image, 'seen': seen}
    _, _, _, components = next(infer_batch(model, device, [case], batch_size=1))
    full, _ = apply_classifier(components, seen, classifier)
    return full


def main():
    started = time.monotonic()
    if OUT.exists():
        unexpected = [path.name for path in OUT.iterdir() if path.name != 'implementation_checks']
        if unexpected:
            raise FileExistsError(f'Result root already contains Run36 artifacts: {unexpected}')
    else:
        OUT.mkdir(parents=True)
    write_json(OUT / 'run_state.json', {'stage': 'started', 'started_unix_seconds': time.time(),
                                        'maximum_wall_seconds': MAX_WALL_SECONDS,
                                        'mps_updates': 0, 'independent_released': False})
    snapshots = snapshot_sources()
    integrity34 = verify_inventory(RUN34)
    integrity35 = verify_inventory(RUN35)
    prior_inventory = json.loads((PRIOR / 'output_hashes.json').read_text(encoding='utf-8'))
    prior_checkpoint_hash = sha256(PRIOR / 'candidate.pt')
    prior_matches = prior_checkpoint_hash == prior_inventory['candidate.pt']
    if not integrity34['all_match'] or not integrity35['all_match'] or not prior_matches:
        write_json(OUT / 'upstream_integrity.json', {'run34': integrity34, 'run35': integrity35,
                    'run32_checkpoint': {'expected_sha256': prior_inventory['candidate.pt'],
                                         'actual_sha256': prior_checkpoint_hash, 'matches': prior_matches}})
        raise RuntimeError('upstream evidence integrity check failed; frozen inputs were not evaluated')
    write_json(OUT / 'upstream_integrity.json', {'run34': integrity34, 'run35': integrity35,
                'run32_checkpoint': {'expected_sha256': prior_inventory['candidate.pt'],
                                     'actual_sha256': prior_checkpoint_hash, 'matches': prior_matches}})

    selection = json.loads((RUN34 / 'selection.json').read_text(encoding='utf-8'))
    rows, fit, _ = run34.input_roster()
    train_ids = selection['train_fruits']
    dev_ids = selection['development_probe_fruits']
    independent_ids = selection['check_fruits']
    if train_ids + dev_ids != fit or len(train_ids) != 88 or len(dev_ids) != 8 or len(independent_ids) != 12:
        raise AssertionError('Run34 frozen role assignment changed')
    if set(independent_ids) & set(fit):
        raise AssertionError('Run34 independent cases overlap the fitting pool')
    train_textures, check_textures, donors = run34.texture_sources(rows)
    if donors != selection['donors'] or prior_checkpoint_hash != selection['initial_sha256']:
        raise AssertionError('Run34 frozen donor or Run32 checkpoint provenance mismatch')
    source_hashes = {name: meta['sha256'] for name, meta in snapshots.items()}
    from experiments.runners.run_draft5_leaf_coverage_trial import MANIFEST
    from experiments.runners.run_draft5_leaf_context_preflight import SPLITS
    data_provenance = {'manifest_sha256': sha256(MANIFEST), 'split_sha256': sha256(SPLITS),
                       'run34_selection_sha256': sha256(RUN34 / 'selection.json'),
                       'run32_checkpoint_sha256': prior_checkpoint_hash,
                       'run34_output_inventory_sha256': sha256(RUN34 / 'output_hashes.json'),
                       'run35_output_inventory_sha256': sha256(RUN35 / 'output_hashes.json'),
                       'natural_receipt_sha256': sha256(run34.NATURAL),
                       'natural_review_labels_sha256': sha256(run34.REVIEW)}
    write_json(OUT / 'selection.json', {'train_fruits': train_ids, 'development_probe_fruits': dev_ids,
        'independent_check_fruits': independent_ids, 'training_textures': donors[:6],
        'independent_textures': donors[6:], 'initial_checkpoint_sha256': prior_checkpoint_hash,
        'feature_names': FEATURE_NAMES, 'feature_definitions': {
            'mean_hidden_probability': 'mean Run32 hidden-channel probability over the candidate pixels',
            'mean_leaf_probability': 'mean Run32 leaf-channel probability over the candidate pixels',
            'component_area_over_visible_area': 'candidate pixel count divided by visible fruit pixel count',
            'mean_distance_to_visible_contour_px': 'mean Euclidean distance from candidate pixels to nearest visible fruit pixel',
            'visible_contact_fraction': 'fraction of candidate pixels within an 8-neighbour dilation of the visible mask',
            'fraction_inside_visible_convex_hull': 'fraction of candidate pixels inside the visible-mask convex hull',
            'axial_centroid_position': 'candidate centroid along the visible-mask major axis, normalized to visible extent',
            'axial_span_fraction': 'candidate major-axis span divided by visible-mask major-axis span'},
        'training_parameters': {'standardization': 'training components only', 'class_balanced': True,
                                'l2': L2, 'optimizer': 'L-BFGS-B', 'max_iterations': MAX_ITERATIONS,
                                'acceptance_threshold': PROBABILITY_THRESHOLD},
        'budget': {'prior_mps_updates': 1536, 'prior_training_validation_seconds': 197.827,
                   'run36_mps_updates': 0, 'cpu_optimizer_max_iterations': MAX_ITERATIONS,
                   'run36_wall_seconds_limit': MAX_WALL_SECONDS,
                   'cumulative_training_validation_wall_seconds_limit': 1260,
                   'version_root': str(OUT.relative_to(ROOT))},
        'data_provenance': data_provenance})
    write_json(OUT / 'source_snapshot_hashes.json', source_hashes)

    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; Run36 requires frozen Run32 inference on MPS')
    device = torch.device('mps')
    model = LeafContextNet()
    model.load_state_dict(torch.load(PRIOR / 'candidate.pt', map_location='cpu', weights_only=True))
    model.eval().to(device)
    write_json(OUT / 'runtime.json', {'python': sys.version, 'torch': torch.__version__,
                'numpy': np.__version__, 'scipy': __import__('scipy').__version__,
                'device': str(device), 'mps_available': bool(torch.backends.mps.is_available()),
                'mps_updates': 0})

    classifier, training_evidence = train_components(model, device, rows, train_ids, train_textures, started)
    write_json(OUT / 'classifier.json', {'feature_names': FEATURE_NAMES,
                'standardization_mean': classifier['mean'].tolist(),
                'standardization_scale': classifier['scale'].tolist(),
                'coefficients': classifier['coefficients'].tolist(),
                'intercept': classifier['intercept'], 'solver': classifier['solver'],
                'training_rows': classifier['training_rows'],
                'training_positive_components': classifier['training_positive_components'],
                'training_negative_components': classifier['training_negative_components']})
    write_json(OUT / 'training_evidence.json', training_evidence)
    ensure_time(started, 'training-pool preflight')

    dev_cases = make_cases(rows, dev_ids, train_textures, run34.SEED + 517, False, True,
                           matched_rates={0.05, 0.10, 0.15})
    dev_rows, dev_component_counts = evaluate_cases(model, device, dev_cases, classifier, started,
                                                     'training-pool preflight', save_components=True)
    gate = preflight_gate(dev_rows)
    write_json(OUT / 'training_pool_preflight_cases.json', dev_rows)
    write_json(OUT / 'training_pool_preflight.json', {'gate': gate,
        'groups': summarize_rows(dev_rows), 'candidate_components_by_group': dev_component_counts,
        'evaluated_views': len(dev_rows), 'elapsed_seconds': elapsed(started)})
    if not gate['pass']:
        write_json(OUT / 'summary.json', {'stage': 'frozen_after_training_pool_preflight_failure',
                    'training_pool_gate_pass': False, 'independent_matrix_run': False,
                    'natural_review_run': False, 'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
        write_json(OUT / 'run_state.json', {'stage': 'preflight_failed_frozen',
                    'finished_unix_seconds': time.time(), 'elapsed_seconds': elapsed(started),
                    'mps_updates': 0, 'independent_released': False})
        print('Run36 training-pool gate failed; independent and natural sets remain unopened.')
        return

    write_json(OUT / 'run_state.json', {'stage': 'training-pool-gate-passed',
                'elapsed_seconds': elapsed(started), 'mps_updates': 0, 'independent_released': True})
    ensure_time(started, 'independent Run34 matrix')
    independent_cases = make_cases(rows, independent_ids, check_textures, run34.SEED + 541, False, True,
                                   matched_rates={0.05, 0.10, 0.15})
    independent_rows, independent_counts = evaluate_cases(model, device, independent_cases, classifier,
        started, 'independent Run34 matrix', save_components=True)
    independent = independent_gate(independent_rows)
    write_json(OUT / 'independent_cases.json', independent_rows)
    write_json(OUT / 'independent_gate.json', {'gate': independent,
        'candidate_components_by_group': independent_counts, 'evaluated_views': len(independent_rows),
        'elapsed_seconds': elapsed(started)})
    natural = {}
    if independent['controlled_gate_pass']:
        ensure_time(started, 'natural receipt review')
        natural = natural_review(model, device, rows, classifier, started)
    write_json(OUT / 'summary.json', {'stage': 'independent_matrix_evaluated',
                'training_pool_gate_pass': True, 'training_pool_gate': gate,
                'independent_controlled_gate_pass': independent['controlled_gate_pass'],
                'independent_gate': independent, 'natural': natural,
                'independent_matrix_run': True, 'natural_review_run': bool(natural),
                'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
    write_json(OUT / 'run_state.json', {'stage': 'complete', 'finished_unix_seconds': time.time(),
                'elapsed_seconds': elapsed(started), 'mps_updates': 0,
                'independent_released': True,
                'independent_controlled_gate_pass': independent['controlled_gate_pass'],
                'natural_review_run': bool(natural)})
    print(f"Run36 complete: preflight pass, independent gate={independent['controlled_gate_pass']}, "
          f"natural reviewed={bool(natural)}, elapsed={elapsed(started):.3f}s")


if __name__ == '__main__':
    main()
