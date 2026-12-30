#!/usr/bin/env python3
"""Compare frozen leaf completion with a bilateral local-tangent fallback."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as pairs
from experiments.runners import run_draft5_leaf_context_component_verification as component
from experiments.runners import run_draft5_leaf_context_training_only_operating_point as calibration
from experiments.runners import run_draft5_leaf_context_arc_contact_preflight as run40
from experiments.runners import run_draft5_leaf_context_thin_blades as reviewer
from experiments.runners import run_draft5_leaf_context_adjacent_negatives as adjacent
from stereo_goji.draft5_leaf_context import LeafContextNet
from stereo_goji.draft5_bilateral_local_tangent_leaf_rescue import complete_side_arcs

OUT = pairs.BASE / '2026-11-08_run41_bilateral_local_tangent_leaf_rescue'
PLAN = ROOT / 'docs/experiment_plans/draft5_contour_endpoint_v1/bilateral_local_tangent_leaf_rescue.md'
RUN37 = calibration.OUT
RUN40 = run40.OUT
PRIOR = pairs.PRIOR
SEED = pairs.SEED
SIDE_RATES = (0.05, 0.10, 0.15)
SCOPED_CONTROLS = {'clear', 'neighbor_side', 'neighbor_shoulder'}
MAX_WALL_SECONDS = 120.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def elapsed(started):
    return time.monotonic() - started


def ensure_time(started, stage):
    value = elapsed(started)
    if value > MAX_WALL_SECONDS:
        raise TimeoutError(f'Run41 reached its 120-second wall limit before {stage}: {value:.3f}s')


def verify_inventory(folder):
    folder = Path(folder)
    inventory = json.loads((folder / 'output_hashes.json').read_text(encoding='utf-8'))
    bad = []
    for rel, expected in inventory.items():
        path = folder / rel
        actual = digest(path) if path.is_file() else None
        if actual != expected:
            bad.append(rel)
    return {'files_checked': len(inventory), 'all_match': not bad, 'mismatches': bad,
            'inventory_sha256': digest(folder / 'output_hashes.json')}


def snapshot_sources():
    sources = [PLAN, Path(__file__), Path(component.__file__), Path(calibration.__file__),
               Path(pairs.__file__), Path(reviewer.__file__), Path(adjacent.__file__),
               Path(run40.__file__), Path(complete_side_arcs.__code__.co_filename),
               pairs.NATURAL, pairs.REVIEW]
    recorded = {}
    for source in sources:
        rel = source.relative_to(ROOT)
        target = OUT / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        recorded[str(rel)] = {'source_sha256': digest(source), 'snapshot_sha256': digest(target)}
        if recorded[str(rel)]['source_sha256'] != recorded[str(rel)]['snapshot_sha256']:
            raise RuntimeError(f'source snapshot differs: {rel}')
    return recorded


def geometric_side(reference, region):
    coords = np.argwhere(reference).astype(np.float64)
    if not len(coords) or not region.any():
        return 'none'
    center = coords.mean(axis=0)
    centered = coords - center
    _, axes = np.linalg.eigh(centered.T @ centered)
    axial = axes[:, 1]
    if axial[0] < 0:
        axial = -axial
    lateral = np.asarray([-axial[1], axial[0]])
    projection = (np.argwhere(region).astype(np.float64) - center) @ lateral
    mean = float(projection.mean())
    if abs(mean) < 1e-9:
        return 'center'
    return 'right' if mean > 0 else 'left'


def scoped_cases(rows, ids, textures, seed, include_matched):
    for name, location, rate, image, seen, leaf, reference in pairs.examples(
            rows, ids, textures, seed, False):
        allowed = location in SCOPED_CONTROLS or (location == 'side' and rate in SIDE_RATES)
        if not allowed:
            continue
        hidden = reference & ~seen
        side_region = hidden if hidden.any() else leaf & ~seen
        case = {'view': name, 'camera_view': name.split('_')[1], 'location': location,
                'rate': float(rate), 'case_kind': 'base', 'image': image, 'seen': seen,
                'reference': reference, 'synthetic_leaf': leaf & ~seen,
                'geometric_side': geometric_side(reference, side_region)}
        yield case
        if include_matched and location == 'side' and rate in SIDE_RATES:
            fid, camera = name.split('_')
            original = adjacent.read_bound(rows[fid], camera, 'image')
            behind, back_leaf = pairs.behind_leaf(original, image, reference, leaf)
            if (back_leaf & reference).any() or not np.array_equal(behind[reference], original[reference]):
                raise AssertionError(f'matched behind construction failed: {name} {rate}')
            yield {'view': name, 'camera_view': camera, 'location': location, 'rate': float(rate),
                   'case_kind': 'matched_same_leaf_behind', 'image': behind,
                   'seen': reference.copy(), 'reference': reference,
                   'synthetic_leaf': back_leaf, 'geometric_side': geometric_side(reference, back_leaf)}


def metrics(prediction, case):
    seen, reference = case['seen'], case['reference']
    if not np.all(prediction[seen]):
        raise AssertionError('completion removed an original visible pixel')
    value = pairs.quantify(prediction, seen, reference)
    added = prediction & ~seen
    hidden = reference & ~seen
    correct = added & hidden
    union = int(added.sum()) + int(hidden.sum()) - int(correct.sum())
    return {**value, 'correct_hidden_pixels': int(correct.sum()), 'hidden_pixels': int(hidden.sum()),
            'hidden_iou': None if not hidden.any() else float(correct.sum() / max(1, union))}


def model_paths(model, device, case, classifier, counters):
    _, probability, raw, components = next(component.infer_batch(model, device, [case], batch_size=1))
    primary, primary_detail = component.apply_classifier(components, case['seen'], classifier)
    primary_added = primary & ~case['seen']
    leaf_prediction = probability[0] >= 0.5
    if primary_added.any():
        automatic = primary.copy()
        used_leaf_fallback = False
    else:
        automatic = complete_side_arcs(case['seen'], leaf_prediction)
        used_leaf_fallback = True
        counters['predicted_leaf_geometry_calls'] += 1
    if not np.all(automatic[case['seen']]):
        raise AssertionError('automatic route removed visible pixels')
    if np.any((automatic & ~case['seen']) & ~leaf_prediction):
        raise AssertionError('automatic route expanded outside the frozen leaf head')
    geometric = complete_side_arcs(case['seen'], case['synthetic_leaf'])
    if not np.all(geometric[case['seen']]):
        raise AssertionError('synthetic-leaf route removed visible pixels')
    if np.any((geometric & ~case['seen']) & ~case['synthetic_leaf']):
        raise AssertionError('synthetic-leaf route expanded beyond the provided leaf region')
    counters['synthetic_leaf_geometry_calls'] += 1
    return {'run32_raw': raw, 'run37_primary': primary, 'automatic': automatic,
            'synthetic_leaf_geometry': geometric, 'probabilities': probability,
            'primary_components': primary_detail, 'predicted_leaf_pixels': int(leaf_prediction.sum()),
            'synthetic_leaf_pixels': int(case['synthetic_leaf'].sum()),
            'used_leaf_fallback': bool(used_leaf_fallback)}


def evaluate_cases(model, device, cases, classifier, started, stage, counters):
    outputs = []
    batch = []

    def consume(items):
        for case in items:
            paths = model_paths(model, device, case, classifier, counters)
            record = {'view': case['view'], 'camera_view': case['camera_view'],
                      'geometric_side': case['geometric_side'], 'location': case['location'],
                      'rate': case['rate'], 'case_kind': case['case_kind'],
                      'used_leaf_fallback': paths['used_leaf_fallback'],
                      'predicted_leaf_pixels': paths['predicted_leaf_pixels'],
                      'synthetic_leaf_pixels': paths['synthetic_leaf_pixels'],
                      'candidate_components': len(paths['primary_components']),
                      'primary_components': paths['primary_components'],
                      'paths': {name: metrics(paths[name], case) for name in
                                ('run32_raw', 'run37_primary', 'automatic', 'synthetic_leaf_geometry')}}
            outputs.append(record)
        ensure_time(started, stage)

    for case in cases:
        batch.append(case)
        if len(batch) >= 24:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    return outputs


def summarize(outputs):
    summary = {}
    for path_name in ('run32_raw', 'run37_primary', 'automatic', 'synthetic_leaf_geometry'):
        rows = [row for row in outputs]
        groups = defaultdict(list)
        for row in rows:
            if row['case_kind'] == 'matched_same_leaf_behind':
                key = f"matched_{row['location']}_{row['rate']:.2f}"
            else:
                key = f"{row['location']}_{row['rate']:.2f}"
            groups[key].append(row)
        path_summary = {}
        for key, items in sorted(groups.items()):
            values = [item['paths'][path_name] for item in items]
            total_added = sum(value['added'] for value in values)
            total_correct = sum(value['correct_hidden_pixels'] for value in values)
            total_hidden = sum(value['hidden_pixels'] for value in values)
            hidden_union = total_added + total_hidden - total_correct
            path_summary[key] = {'n': len(items), 'recovered': sum(value['recovered'] for value in values),
                'false_fill_cases': sum(value['added'] > 0 for value in values if not value['hidden_pixels']),
                'added_pixels': total_added, 'correct_hidden_pixels': total_correct,
                'hidden_pixels': total_hidden,
                'hidden_iou': None if not total_hidden else float(total_correct / max(1, hidden_union)),
                'mean_object_iou': float(np.mean([value['iou'] for value in values]))}
        sides = {}
        for side in ('left', 'right', 'center', 'none'):
            items = [row for row in rows if row['geometric_side'] == side]
            values = [item['paths'][path_name] for item in items]
            total_added = sum(value['added'] for value in values)
            total_correct = sum(value['correct_hidden_pixels'] for value in values)
            total_hidden = sum(value['hidden_pixels'] for value in values)
            hidden_union = total_added + total_hidden - total_correct
            sides[side] = {'cases': len(items), 'correct_hidden_pixels': total_correct,
                'hidden_pixels': total_hidden,
                'hidden_iou': None if not total_hidden else float(total_correct / max(1, hidden_union)),
                'recovered_cases': sum(value['recovered'] for value in values)}
        total_added = sum(row['paths'][path_name]['added'] for row in rows)
        total_correct = sum(row['paths'][path_name]['correct_hidden_pixels'] for row in rows)
        path_summary['added_precision'] = float(total_correct / max(1, total_added))
        path_summary['by_geometric_side'] = sides
        summary[path_name] = path_summary
    return summary


def gate(outputs, independent=False):
    stats = summarize(outputs)
    route_gates = {}
    for path_name in ('run37_primary', 'automatic', 'synthetic_leaf_geometry'):
        path = stats[path_name]
        group_pass = all(path.get(f'side_{rate:.2f}', {}).get('n', 0) > 0 and
                         path[f'side_{rate:.2f}']['recovered'] / path[f'side_{rate:.2f}']['n'] >= 0.90
                         for rate in SIDE_RATES)
        if independent:
            controls_pass = all(path.get(f'{name}_0.00', {}).get('false_fill_cases', 10**9) <= 1
                                for name in SCOPED_CONTROLS)
        else:
            baseline = stats['run32_raw']
            controls_pass = all(path.get(f'{name}_0.00', {}).get('false_fill_cases', 10**9) <=
                                baseline.get(f'{name}_0.00', {}).get('false_fill_cases', 0)
                                for name in SCOPED_CONTROLS)
        # The summary groups retain the paired rate; pool all three matched strata explicitly.
        matched_items = [row for row in outputs if row['case_kind'] == 'matched_same_leaf_behind']
        auto_matched_before = sum(row['paths']['run32_raw']['added'] > 0 for row in matched_items)
        candidate_matched = sum(row['paths'][path_name]['added'] > 0 for row in matched_items)
        matched_pass = candidate_matched <= auto_matched_before // 2
        precision_pass = path['added_precision'] >= 0.80
        route_gates[path_name] = {'recovery_pass': bool(group_pass), 'negative_controls_pass': bool(controls_pass),
            'same_leaf_behind': {'baseline_false_fill': int(auto_matched_before),
                                 'candidate_false_fill': int(candidate_matched),
                                 'maximum_candidate_false_fill': int(auto_matched_before // 2),
                                 'pass': bool(matched_pass)},
            'added_precision': path['added_precision'], 'precision_pass': bool(precision_pass),
            'pass': bool(group_pass and controls_pass and matched_pass and precision_pass)}
    chosen = route_gates['automatic']['pass']
    return {'routes': route_gates, 'groups': {key: stats[key] for key in
            ('run32_raw', 'run37_primary', 'automatic', 'synthetic_leaf_geometry')},
            'independent': bool(independent), 'pass': bool(chosen)}


def synthetic_geometry_check():
    yy, xx = np.ogrid[:256, :256]
    reference = ((xx - 128.0) / 50.0) ** 2 + ((yy - 128.0) / 74.0) ** 2 <= 1.0
    safe = np.clip(1.0 - ((yy - 128.0) / 74.0) ** 2, 0.0, 1.0)
    edge = 128.0 + 50.0 * np.sqrt(safe)
    rows = np.broadcast_to(yy, reference.shape)
    columns = np.broadcast_to(xx, reference.shape)
    sides = {}
    right_leaf = (rows >= 116) & (rows <= 140) & (columns >= edge - 8.0) & (columns <= edge + 12.0)
    for side, leaf in (('right', right_leaf), ('left', np.fliplr(right_leaf))):
        seen = reference & ~leaf
        prediction = complete_side_arcs(seen, leaf)
        added = prediction & ~seen
        checks = {'visible_preserved': bool(np.array_equal(prediction & seen, seen)),
                  'support_bounded': bool(not np.any(added & ~leaf)),
                  'connected': bool(ndimage.label(prediction)[1] == 1),
                  'recovers_hidden_reference': int((added & reference).sum()) > 0,
                  'added_pixels': int(added.sum()),
                  'correct_hidden_pixels': int((added & reference).sum())}
        sides[side] = checks
    mirror = bool(np.array_equal(np.fliplr(complete_side_arcs(reference & ~right_leaf, right_leaf)),
                                 complete_side_arcs(np.fliplr(reference & ~right_leaf), np.fliplr(right_leaf))))
    adjacent_leaf = (rows >= 116) & (rows <= 140) & (columns >= edge + 1.0) & (columns <= edge + 12.0)
    adjacent_prediction = complete_side_arcs(reference, adjacent_leaf)
    negative_clear = bool(np.array_equal(adjacent_prediction, reference))
    passed = bool(all(all(checks.get(k, False) for k in
                          ('visible_preserved', 'support_bounded', 'connected', 'recovers_hidden_reference'))
                          for checks in sides.values()) and mirror and negative_clear)
    return {'passed': passed, 'side_checks': sides, 'horizontal_mirror_equal': mirror,
            'adjacent_leaf_no_addition': negative_clear,
            'adjacent_added_pixels': int((adjacent_prediction & ~reference).sum())}


def save_replay_sheet(replay, output_path):
    tiles = []
    for row in replay:
        rgb = row['_image']
        seen = row['_seen']
        masks = [row['_raw'], row['_primary'], row['_automatic'], row['_synthetic']]
        colors = []
        colors.append(rgb)
        visible = np.repeat((seen.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
        colors.append(visible)
        for mask in masks:
            canvas = np.repeat((seen.astype(np.uint8) * 180)[:, :, None], 3, axis=2)
            canvas[mask & ~seen] = (250, 157, 45)
            colors.append(canvas)
        points = np.argwhere(seen)
        y0, x0 = np.maximum(points.min(axis=0) - 8, 0)
        y1, x1 = np.minimum(points.max(axis=0) + 9, 256)
        tiles.append((row['view'], row['location'], [Image.fromarray(a[y0:y1, x0:x1]).resize((128, 128), Image.Resampling.NEAREST)
                                                       for a in colors]))
    sheet = Image.new('RGB', (6 * 140, len(tiles) * 150), '#f7f8fa')
    draw = ImageDraw.Draw(sheet)
    labels = ('RGB', 'Visible', 'Run32 raw', 'Run37 primary', 'Automatic', 'Synthetic leaf')
    for index, (view, location, images) in enumerate(tiles):
        y = index * 150
        draw.text((2, y + 2), f'{view} {location}', fill='#20252b')
        for j, (label, image) in enumerate(zip(labels, images)):
            x = j * 140
            draw.text((x + 2, y + 18), label, fill='#20252b')
            sheet.paste(image, (x + 5, y + 38))
    sheet.save(output_path)


def run_case_batch(model, device, cases, classifier, counters, started, stage):
    outputs = evaluate_cases(model, device, cases, classifier, started, stage, counters)
    return outputs


def natural_review(model, device, rows, classifier, started):
    references = json.loads(pairs.NATURAL.read_text(encoding='utf-8'))['views']
    position_checks = []
    for view, ref in references.items():
        fid, camera = view.split('_')
        row = rows[fid]
        if row[f'{camera}_image_sha256'] != ref['image_sha256']:
            raise AssertionError(f'natural reference hash mismatch: {view}')
        rgb = adjacent.read_bound(row, camera, 'image')
        seen = adjacent.read_bound(row, camera, 'mask') > 0
        case = {'image': rgb, 'seen': seen, 'reference': seen}
        out = model_paths(model, device, case, classifier, NATURAL_COUNTS)
        added = out['automatic'] & ~seen
        coords = np.argwhere(added)
        points = np.asarray(ref['points_xy'])
        closest = None if not len(coords) else float(np.sqrt(np.min(np.sum(
            (coords[:, None, :] - points[None, :, ::-1]) ** 2, axis=-1))))
        position_checks.append({'view': view, 'added': int(added.sum()),
            'leaf_point_distance_px': closest,
            'location_matched': bool(closest is not None and closest <= 4.0)})
        ensure_time(started, 'natural receipt scoring')
    old_predict, old_out = reviewer.predict, reviewer.OUT
    reviewer.OUT = OUT
    reviewer.predict = lambda _model, _device, rgb, seen: auto_predict(model, device, rgb, seen, classifier)
    try:
        visual = reviewer.natural_check(rows, model, device, json.loads(pairs.REVIEW.read_text(encoding='utf-8')))
    finally:
        reviewer.predict, reviewer.OUT = old_predict, old_out
    negatives = [row for row in visual if row['label'] == 'no_clear_leaf_cover']
    result = {'position_checks': position_checks, 'negative_controls': negatives,
        'position_gate_pass': bool(all(row['location_matched'] for row in position_checks)
                                   and all(not row['predicted'] for row in negatives)),
        'visual_review_required': True, 'natural_visual_review_png': 'natural_visual_review.png',
        'prediction_masks': sorted(p.name for p in OUT.glob('*_prediction.png'))}
    write_json(OUT / 'natural_review.json', result)
    return result


def auto_predict(model, device, image, seen, classifier):
    case = {'image': image, 'seen': seen, 'reference': seen}
    return model_paths(model, device, case, classifier, NATURAL_COUNTS)['automatic']


def main():
    global NATURAL_COUNTS
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=False)
    source_hashes = snapshot_sources()
    upstream = {'run37': verify_inventory(RUN37), 'run40': verify_inventory(RUN40)}
    if not upstream['run37']['all_match'] or not upstream['run40']['all_match']:
        raise RuntimeError('frozen Run37/Run40 output hashes do not match')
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
    hash_order = sorted(train_ids, key=lambda fid: hashlib.sha256(f'leaf-global-arc-check-v1:{fid}'.encode()).hexdigest())
    representative_ids = hash_order[36:48]
    train_chips, check_chips, donors = pairs.texture_sources(rows)
    if donors != role['donors']:
        raise AssertionError('frozen Run34 texture donor list changed')
    checkpoint = PRIOR / 'candidate.pt'
    checkpoint_hash = digest(checkpoint)
    if checkpoint_hash != role['initial_sha256']:
        raise AssertionError('frozen Run32 checkpoint hash changed')
    run40_selection = json.loads((RUN40 / 'selection.json').read_text(encoding='utf-8'))
    selection = {'representative_fruits': representative_ids, 'regression_fruits': regression_ids,
        'independent_fruits': independent_ids, 'hash_order_prefix': 'leaf-global-arc-check-v1:',
        'training_textures': donors[:6], 'independent_textures': donors[6:],
        'classifier_sha256': digest(RUN37 / 'classifier.json'), 'classifier_threshold': threshold,
        'checkpoint_sha256': checkpoint_hash, 'representative_seed': SEED + 853,
        'regression_seed': SEED + 517, 'independent_seed': SEED + 541,
        'scope': {'controls': sorted(SCOPED_CONTROLS), 'side_rates': SIDE_RATES, 'tips': False},
        'run40_replay_fruits': run40_selection['representative_fruits'],
        'mps_updates': 0}
    write_json(OUT / 'selection.json', selection)
    write_json(OUT / 'source_snapshot_hashes.json', source_hashes)
    write_json(OUT / 'upstream_integrity.json', upstream)
    geometry_check = synthetic_geometry_check()
    write_json(OUT / 'synthetic_geometry_check.json', geometry_check)
    if not geometry_check['passed']:
        write_json(OUT / 'summary.json', {'stage': 'stopped_synthetic_geometry_check',
            'gate_pass': False, 'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
        print('Run41 stopped at synthetic geometry implementation check.')
        return

    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable for frozen Run32 inference')
    device = torch.device('mps')
    model = LeafContextNet()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval().to(device)
    old_threshold = component.PROBABILITY_THRESHOLD
    component.PROBABILITY_THRESHOLD = threshold
    counters = defaultdict(int)
    NATURAL_COUNTS = defaultdict(int)
    try:
        replay_cases = []
        target_set = run40_selection['representative_fruits']
        for case in scoped_cases(rows, target_set, train_chips, SEED + 797, True):
            if (case['view'] == '211_left' and case['location'] == 'neighbor_side' and case['case_kind'] == 'base') or \
               (case['view'] == '409_right' and case['location'] == 'side' and case['rate'] == 0.05 and case['case_kind'] == 'base'):
                replay_cases.append(case)
        if len(replay_cases) != 2:
            raise AssertionError(f'fixed Run40 replay cases were not reconstructed: {len(replay_cases)}')
        replay_rows = run_case_batch(model, device, replay_cases, classifier, counters, started, 'fixed replay')
        replay_for_sheet = []
        for case, row in zip(replay_cases, replay_rows):
            row['replay_only'] = True
            replay_for_sheet.append({'view': case['view'], 'location': case['location'],
                '_image': case['image'], '_seen': case['seen'],
                '_raw': next_path_mask(model, device, case, classifier, 'run32_raw'),
                '_primary': next_path_mask(model, device, case, classifier, 'run37_primary'),
                '_automatic': next_path_mask(model, device, case, classifier, 'automatic'),
                '_synthetic': next_path_mask(model, device, case, classifier, 'synthetic_leaf_geometry')})
        write_json(OUT / 'run40_replay_cases.json', replay_rows)
        save_replay_sheet(replay_for_sheet, OUT / 'run40_replay_contact_sheet.png')

        for stage, ids, chips, seed in (
            ('representative', representative_ids, train_chips, SEED + 853),
            ('independent', independent_ids, check_chips, SEED + 541),
        ):
            cases = list(scoped_cases(rows, ids, chips, seed, True))
            if len(cases) > 300:
                raise AssertionError(f'{stage} exceeds frozen 300-case cap: {len(cases)}')
            results = run_case_batch(model, device, cases, classifier, counters, started, stage)
            stage_gate = gate(results, independent=(stage == 'independent'))
            write_json(OUT / f'{stage}_cases.json', results)
            write_json(OUT / f'{stage}_gate.json', stage_gate)
            passed = bool(stage_gate['routes']['automatic']['pass'])
            if not passed:
                write_json(OUT / 'summary.json', {'stage': stage, 'gate_pass': False,
                    'route_gate': stage_gate['routes']['automatic'], 'groups': stage_gate['groups'],
                    'synthetic_geometry_check_pass': True, 'run40_replay': replay_rows,
                    'geometry_counts': dict(counters), 'mps_updates': 0,
                    'elapsed_seconds': elapsed(started)})
                print(f'Run41 stopped at {stage} gate.')
                return
        write_json(OUT / 'summary.json', {'stage': 'independent', 'gate_pass': True,
            'synthetic_geometry_check_pass': True,
            'run40_replay': replay_rows, 'geometry_counts': dict(counters),
            'mps_updates': 0, 'elapsed_seconds': elapsed(started)})
        print('Run41 completed independent gate.')
    finally:
        component.PROBABILITY_THRESHOLD = old_threshold


def next_path_mask(model, device, case, classifier, path):
    outputs = model_paths(model, device, case, classifier, defaultdict(int))
    return outputs[path]


if __name__ == '__main__':
    NATURAL_COUNTS = defaultdict(int)
    main()
