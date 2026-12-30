#!/usr/bin/env python3
"""Fit the frozen leaf head on observed natural-light leaf labels only."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.runners import run_draft5_leaf_context_counterfactual_pairs as pairs
from experiments.runners import run_draft5_leaf_context_preflight as preflight
from experiments.runners import run_draft5_leaf_context_component_verification as component
from experiments.runners import run_draft5_leaf_context_training_only_operating_point as calibration
from experiments.runners import run_draft5_bilateral_local_tangent_leaf_rescue as run41
from experiments.runners import run_draft5_bilateral_bounded_bezier_leaf_rescue as run42
from stereo_goji.draft5_leaf_context import LeafContextNet
from stereo_goji.draft5_leaf_split_recovery import recover_leaf_split_fruit

OUT = pairs.BASE / '2026-11-08_run43_natural_light_leaf_only_training'
PLAN = ROOT / 'docs/experiment_plans/draft5_contour_endpoint_v1/natural_light_leaf_only_training.md'
TRAIN_RECEIPT = ROOT / 'docs/experiment_audits/draft5_contour_endpoint_v1/natural_light_leaf_training_receipt.json'
WORKBOOK = ROOT / 'data/raw/legacy_signpic2/gojilength.xlsx'
SPLITS = pairs.SPLITS
RUN32, RUN37, RUN41, RUN42 = pairs.PRIOR, calibration.OUT, run41.OUT, run42.OUT
SEED = pairs.SEED
MAX_WALL_SECONDS = 120.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def snapshot_sources(paths):
    records = {}
    for source in paths:
        source = Path(source)
        rel = source.relative_to(ROOT)
        target = OUT / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        records[str(rel)] = {'source_sha256': digest(source), 'snapshot_sha256': digest(target)}
        if records[str(rel)]['source_sha256'] != records[str(rel)]['snapshot_sha256']:
            raise RuntimeError(f'source snapshot mismatch: {rel}')
    return records


def annotated_mask(sample, shape=(256, 256)):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    positive = np.zeros(shape, dtype=bool)
    if 'points_xy' in sample:
        for x, y in sample['points_xy']:
            positive |= (xx - x) ** 2 + (yy - y) ** 2 <= 9
    else:
        marked = Image.new('L', (shape[1], shape[0]), 0)
        ImageDraw.Draw(marked).polygon([tuple(p) for p in sample['polygon_xy']], fill=1)
        positive = ndimage.binary_erosion(np.asarray(marked) > 0, iterations=2)
    return positive


def make_sample(rows, view, sample):
    fid, side = view.split('_')
    row = rows[fid]
    rgb = pairs.read_bound(row, side, 'image')
    if row[f'{side}_image_sha256'] != sample['image_sha256']:
        raise AssertionError(f'annotated RGB hash mismatch: {view}')
    raw_mask = pairs.read_bound(row, side, 'mask') > 0
    association = recover_leaf_split_fruit(rgb, raw_mask)
    visible = np.asarray(association.visible, dtype=bool)
    if not visible.any():
        raise ValueError(f'visible target association is empty: {view} ({association.status})')
    positive = annotated_mask(sample)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    red = (r - g >= 18) & (r - b >= 10)
    positive &= ~red
    negative = visible & red & ~positive
    data, box = preflight.prepared(rgb, visible)
    x0, y0, x1, y1 = box

    def scaled(mask):
        return np.asarray(Image.fromarray(mask.astype(np.uint8)).crop(box).resize(
            (preflight.SIDE, preflight.SIDE), Image.Resampling.NEAREST), dtype=bool)

    pos_crop, neg_crop = scaled(positive), scaled(negative)
    if not pos_crop.any() or not neg_crop.any():
        raise ValueError(f'positive or red-visible negative pixels missing after crop: {view}')
    return {'view': view, 'fruit_id': fid, 'side': side, 'image': rgb, 'raw_mask': raw_mask,
        'visible': visible, 'positive': positive, 'negative': negative, 'input': data,
        'positive_crop': pos_crop, 'negative_crop': neg_crop, 'box': box,
        'association_status': association.status, 'associated_visible_pixels': int(visible.sum()),
        'unassociated_mask_pixels': int((raw_mask & ~visible).sum()),
        'positive_pixels': int(positive.sum()), 'negative_pixels': int(negative.sum()),
        'positive_visible_overlap_pixels': int((positive & visible).sum()),
        'crop_positive_pixels': int(pos_crop.sum()), 'crop_negative_pixels': int(neg_crop.sum())}


def save_training_inputs(items, role):
    root = OUT / 'training_evidence' / role
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in items:
        stem = item['view']
        for suffix, mask in (('visible', item['visible']), ('positive', item['positive']), ('red_negative', item['negative'])):
            Image.fromarray(mask.astype(np.uint8) * 255).save(root / f'{stem}_{suffix}.png')
        Image.fromarray(item['image']).save(root / f'{stem}_rgb.png')
        rows.append({k: v for k, v in item.items() if k not in {'image', 'raw_mask', 'visible', 'positive',
            'negative', 'input', 'positive_crop', 'negative_crop'}})
    write_json(OUT / f'{role}_sample_diagnostics.json', rows)


def as_tensors(items, device):
    x = torch.from_numpy(np.stack([item['input'] for item in items])).to(device=device, dtype=torch.float32) / 255.0
    pos = torch.from_numpy(np.stack([item['positive_crop'] for item in items])).to(device=device)
    neg = torch.from_numpy(np.stack([item['negative_crop'] for item in items])).to(device=device)
    return x, pos, neg


def masked_loss(model, x, pos, neg):
    logits = model(x)[:, 0]
    p = pos.to(dtype=logits.dtype)
    n = neg.to(dtype=logits.dtype)
    positive_loss = (F.softplus(-logits) * p).sum() / p.sum()
    negative_loss = (F.softplus(logits) * n).sum() / n.sum()
    return (positive_loss + negative_loss) / 2


def full_probability(probability, box):
    x0, y0, x1, y1 = box
    resized = np.asarray(Image.fromarray(probability.astype(np.float32)).resize(
        (x1 - x0, y1 - y0), Image.Resampling.BILINEAR), dtype=np.float32)
    full = np.zeros((256, 256), dtype=np.float32)
    full[y0:y1, x0:x1] = resized
    return full


def response_table(model, items, device):
    x, _, _ = as_tensors(items, device)
    model.eval()
    with torch.no_grad():
        probabilities = model(x)[:, 0].sigmoid().detach().cpu().numpy()
    per_view, negative_probabilities = [], []
    for item, crop_prob in zip(items, probabilities):
        full = full_probability(crop_prob, item['box'])
        pos_values = full[item['positive']]
        neg_values = full[item['negative']]
        if not len(pos_values) or not len(neg_values):
            raise ValueError(f'probe response mask is empty: {item["view"]}')
        per_view.append({'view': item['view'], 'positive_max_probability': float(pos_values.max()),
            'positive_mean_probability': float(pos_values.mean()), 'red_visible_mean_probability': float(neg_values.mean()),
            'red_visible_pixels': int(len(neg_values))})
        negative_probabilities.append(neg_values)
    return per_view, float(np.concatenate(negative_probabilities).mean())


def save_natural_sheet(records, path):
    cell_w, cell_h = 140, 148
    sheet = Image.new('RGB', (cell_w * 5, cell_h * len(records)), '#f6f8fa')
    draw = ImageDraw.Draw(sheet)
    labels = ('RGB + points', 'visible', 'A old primary', 'B trained primary', 'C B + arc')
    for i, record in enumerate(records):
        y = i * cell_h
        draw.text((2, y + 2), f"{record['view']}  {record['label']}", fill='#222a34')
        for j, label in enumerate(labels):
            x = j * cell_w
            draw.text((x + 3, y + 18), label, fill='#222a34')
            tile = record['_rgb'].copy() if j == 0 else np.repeat((record['_seen'].astype(np.uint8) * 180)[:, :, None], 3, axis=2)
            if j == 0:
                canvas = Image.fromarray(tile)
                marker = ImageDraw.Draw(canvas)
                for px, py in record['_points']:
                    marker.ellipse((px - 4, py - 4, px + 4, py + 4), outline='#00ff8a', width=2)
                tile = np.asarray(canvas)
            elif j >= 2:
                mask = (record['_a'], record['_b'], record['_c'])[j - 2]
                tile[mask & ~record['_seen']] = (249, 157, 45)
            image = Image.fromarray(tile).resize((112, 112), Image.Resampling.NEAREST)
            sheet.paste(image, (x + 14, y + 34))
    sheet.save(path)


def point_metrics(prediction, seen, points_xy, raw_mask, rgb):
    added = prediction & ~seen
    coords = np.argwhere(added)
    point_rows = []
    for x, y in points_xy:
        distance = None if not len(coords) else float(np.sqrt(np.min((coords[:, 1] - x) ** 2 + (coords[:, 0] - y) ** 2)))
        point_rows.append({'x': int(x), 'y': int(y), 'nearest_added_px': distance,
            'matched_within_4px': bool(distance is not None and distance <= 4.0)})
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    red = (r - g >= 18) & (r - b >= 10)
    return {'added_pixels': int(added.sum()), 'visible_retained': bool(np.all(prediction[seen])),
        'point_matches': sum(x['matched_within_4px'] for x in point_rows), 'point_count': len(point_rows),
        'point_details': point_rows, 'overlap_with_unassociated_original_mask': int((added & (raw_mask & ~seen)).sum()),
        'overlap_with_red_outside_visible': int((added & red & ~seen).sum()),
        'control_false_addition': bool(not points_xy and added.any())}


def natural_score(rows, base_model, trained_model, classifier, device, reference_receipt, review):
    point_views = reference_receipt['views']
    controls = list(reference_receipt['clear_controls'])
    if len(point_views) != 14 or len(controls) != 2:
        raise AssertionError('frozen natural receipt scope changed')
    if any(review.get(view) != 'local_leaf_connected' for view in point_views):
        raise AssertionError('natural point references no longer match frozen reviewed positions')
    if any(review.get(view) != 'no_clear_leaf_cover' for view in controls):
        raise AssertionError('clear controls no longer match frozen review labels')
    cases = []
    for view in list(point_views) + controls:
        fid, side = view.split('_')
        row = rows[fid]
        ref = point_views.get(view)
        if ref and row[f'{side}_image_sha256'] != ref['image_sha256']:
            raise AssertionError(f'natural point-view RGB hash mismatch: {view}')
        rgb = pairs.read_bound(row, side, 'image')
        raw = pairs.read_bound(row, side, 'mask') > 0
        association = recover_leaf_split_fruit(rgb, raw)
        seen = np.asarray(association.visible, dtype=bool)
        if not seen.any():
            raise ValueError(f'natural visible target association is empty: {view}')
        points = [] if ref is None else ref['points_xy']
        case = {'view': view, 'camera_view': side, 'location': 'natural_leaf' if points else 'clear_control',
            'rate': 0.0, 'case_kind': 'natural_review', 'image': rgb, 'seen': seen,
            'synthetic_leaf': np.zeros_like(seen)}
        cases.append((case, raw, association.status, points))

    old_geometry = run41.complete_side_arcs
    run41.complete_side_arcs = run42.bezier.complete_side_arcs
    counters = defaultdict(int)
    results, visual = [], []
    try:
        for case, raw, association_status, points in cases:
            old_paths = run41.model_paths(base_model, device, case, classifier, counters)
            new_paths = run41.model_paths(trained_model, device, case, classifier, counters)
            routes = {'A_old_primary': old_paths['run37_primary'],
                'B_trained_primary': new_paths['run37_primary'], 'C_trained_plus_arc': new_paths['automatic']}
            row = {'view': case['view'], 'label': 'leaf_points' if points else 'clear_control',
                'association_status': association_status, 'associated_visible_pixels': int(case['seen'].sum()),
                'unassociated_original_mask_pixels': int((raw & ~case['seen']).sum()),
                'route_details': {name: point_metrics(mask, case['seen'], points, raw, case['image'])
                                  for name, mask in routes.items()},
                'C_used_arc_fallback': bool(new_paths['used_leaf_fallback']),
                'C_predicted_leaf_pixels': new_paths['predicted_leaf_pixels']}
            results.append(row)
            stem = case['view']
            mask_root = OUT / 'natural_masks'
            mask_root.mkdir(exist_ok=True)
            for suffix, mask in (('visible', case['seen']), ('unassociated_original', raw & ~case['seen']),
                                 ('A_old_primary', routes['A_old_primary']), ('B_trained_primary', routes['B_trained_primary']),
                                 ('C_trained_plus_arc', routes['C_trained_plus_arc'])):
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_root / f'{stem}_{suffix}.png')
            visual.append({'view': case['view'], 'label': row['label'], '_rgb': case['image'],
                '_seen': case['seen'], '_a': routes['A_old_primary'], '_b': routes['B_trained_primary'],
                '_c': routes['C_trained_plus_arc'], '_points': points})
    finally:
        run41.complete_side_arcs = old_geometry
    save_natural_sheet(visual, OUT / 'natural_visual_review.png')
    routes = ('A_old_primary', 'B_trained_primary', 'C_trained_plus_arc')
    summary = {}
    for name in routes:
        summary[name] = {'matched_points': sum(row['route_details'][name]['point_matches'] for row in results),
            'total_points': sum(row['route_details'][name]['point_count'] for row in results),
            'clear_control_false_fills': sum(row['route_details'][name]['control_false_addition']
                for row in results if row['label'] == 'clear_control'),
            'added_pixels': sum(row['route_details'][name]['added_pixels'] for row in results),
            'visible_retained_all': all(row['route_details'][name]['visible_retained'] for row in results)}
    return {'cases': results, 'route_summary': summary, 'geometry_counts': dict(counters),
        'visual_review_sheet': 'natural_visual_review.png', 'masks_directory': 'natural_masks',
        'curve_has_new_point_hit_without_more_clear_false_fills': bool(
            summary['C_trained_plus_arc']['matched_points'] > summary['B_trained_primary']['matched_points'] and
            summary['C_trained_plus_arc']['clear_control_false_fills'] <= summary['B_trained_primary']['clear_control_false_fills'])}


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=False)
    static_sources = [PLAN, TRAIN_RECEIPT, WORKBOOK, SPLITS, Path(__file__), Path(pairs.__file__),
        Path(preflight.__file__), Path(component.__file__), Path(calibration.__file__), Path(run41.__file__),
        Path(run42.__file__), Path(LeafContextNet.__module__ and sys.modules[LeafContextNet.__module__].__file__),
        Path(recover_leaf_split_fruit.__code__.co_filename), Path(run42.bezier.__file__), Path(run42.tangent.__file__)]
    source_hashes = snapshot_sources(static_sources)
    upstream = {'run32': run41.verify_inventory(RUN32), 'run37': run41.verify_inventory(RUN37),
                'run41': run41.verify_inventory(RUN41), 'run42': run41.verify_inventory(RUN42)}
    if not all(x['all_match'] for x in upstream.values()):
        raise RuntimeError('frozen upstream output inventory mismatch')
    write_json(OUT / 'source_snapshot_hashes.json', source_hashes)
    write_json(OUT / 'upstream_integrity.json', upstream)
    receipt = json.loads(TRAIN_RECEIPT.read_text(encoding='utf-8'))
    if receipt.get('all_split_grades_match') is not True or digest(WORKBOOK) != receipt['workbook_sha256']:
        raise AssertionError('frozen workbook receipt no longer matches')
    split_rows = {}
    with SPLITS.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            split_rows[row['fruit_id']] = row
    samples = receipt['samples']
    fit_views = [name for name, item in samples.items() if item['role'] == 'fit']
    probe_views = [name for name, item in samples.items() if item['role'] == 'probe']
    if len(fit_views) != 11 or len(probe_views) != 3:
        raise AssertionError('frozen natural fit/probe roster changed')
    fit_fruits = {v.split('_')[0] for v in fit_views}
    probe_fruits = {v.split('_')[0] for v in probe_views}
    if fit_fruits & probe_fruits or any(split_rows[fid]['split'] != 'train' or split_rows[fid]['occlusion_grade'] != 'O2'
            for fid in fit_fruits | probe_fruits):
        raise AssertionError('fruit roles or workbook/split roles overlap')
    rows, _, _ = pairs.input_roster()
    train_items = [make_sample(rows, view, samples[view]) for view in fit_views]
    probe_items = [make_sample(rows, view, samples[view]) for view in probe_views]
    save_training_inputs(train_items, 'fit')
    save_training_inputs(probe_items, 'probe')
    state_hash = digest(RUN32 / 'candidate.pt')
    run32_inventory = json.loads((RUN32 / 'output_hashes.json').read_text(encoding='utf-8'))
    if state_hash != run32_inventory['candidate.pt']:
        raise AssertionError('Run32 checkpoint differs from frozen inventory')

    torch.set_num_threads(2)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable for frozen leaf-head training')
    device = torch.device('mps')
    base_model, trained_model = LeafContextNet(), LeafContextNet()
    checkpoint = torch.load(RUN32 / 'candidate.pt', map_location='cpu', weights_only=True)
    base_model.load_state_dict(checkpoint)
    trained_model.load_state_dict(checkpoint)
    base_model.eval().to(device)
    initial_state = {name: tensor.detach().cpu().clone() for name, tensor in trained_model.state_dict().items()}
    for name, parameter in trained_model.named_parameters():
        parameter.requires_grad_(name in {'leaf.weight', 'leaf.bias'})
    trained_model.to(device)
    trainable = [p for p in trained_model.parameters() if p.requires_grad]
    if sum(p.numel() for p in trainable) != 13:
        raise AssertionError('leaf head trainable parameter count is not 13')
    x_train, pos_train, neg_train = as_tensors(train_items, device)
    x_probe, _, _ = as_tensors(probe_items, device)
    optimizer = torch.optim.AdamW(trainable, lr=0.002)
    initial_loss = float(masked_loss(trained_model, x_train, pos_train, neg_train).detach().cpu())
    if not np.isfinite(initial_loss):
        raise FloatingPointError('initial fit loss is nonfinite')
    history = []
    trained_model.train()
    for step in range(1, 129):
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(trained_model, x_train, pos_train, neg_train)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu())
        if not np.isfinite(value):
            raise FloatingPointError(f'nonfinite fit loss at update {step}')
        history.append({'update': step, 'loss': value, 'elapsed_seconds': time.monotonic() - started})
        if step % 16 == 0 and time.monotonic() - started > MAX_WALL_SECONDS - 2:
            raise TimeoutError('Run43 reached its frozen wall budget during fitting')
    trained_model.eval()
    with torch.no_grad():
        final_loss = float(masked_loss(trained_model, x_train, pos_train, neg_train).cpu())
    if not np.isfinite(final_loss):
        raise FloatingPointError('final fit loss is nonfinite')
    torch.save(trained_model.cpu().state_dict(), OUT / 'candidate.pt')
    trained_model.to(device)
    frozen_checks = {}
    final_state = trained_model.state_dict()
    for name, before in initial_state.items():
        if name in {'leaf.weight', 'leaf.bias'}:
            continue
        frozen_checks[name] = bool(torch.equal(before, final_state[name].detach().cpu()))
    hidden_equal = True
    with torch.no_grad():
        for inputs in (x_train, x_probe):
            old_hidden = base_model(inputs)[:, 1].detach().cpu()
            new_hidden = trained_model(inputs)[:, 1].detach().cpu()
            hidden_equal &= bool(torch.equal(old_hidden, new_hidden))
    if not all(frozen_checks.values()) or not hidden_equal:
        raise AssertionError('a frozen parameter or hidden-channel prediction changed')

    old_probe, old_negative_mean = response_table(base_model, probe_items, device)
    new_probe, new_negative_mean = response_table(trained_model, probe_items, device)
    probe_by_view = {row['view']: row for row in old_probe}
    for row in new_probe:
        before = probe_by_view[row['view']]
        row['baseline_positive_max_probability'] = before['positive_max_probability']
        row['baseline_red_visible_mean_probability'] = before['red_visible_mean_probability']
    leaf_responses_pass = all(row['positive_max_probability'] >= 0.50 for row in new_probe)
    fit_loss_pass = final_loss < initial_loss
    red_error_pass = new_negative_mean <= old_negative_mean
    probe_pass = bool(fit_loss_pass and leaf_responses_pass and red_error_pass)
    torch.save(checkpoint, OUT / 'initial_run32.pt')
    write_json(OUT / 'fit_loss.json', {'initial_loss': initial_loss, 'final_loss': final_loss,
        'decreased': fit_loss_pass, 'updates': len(history), 'optimizer': 'AdamW', 'learning_rate': 0.002,
        'full_batch_views_per_update': len(train_items), 'trainable_parameter_count': sum(p.numel() for p in trainable)})
    write_json(OUT / 'training_progress.json', history)
    write_json(OUT / 'frozen_parameter_check.json', {'all_13_leaf_parameters_trainable': True,
        'frozen_parameters_unchanged': frozen_checks, 'hidden_channel_exactly_equal': hidden_equal})
    write_json(OUT / 'development_probe.json', {'per_view': new_probe,
        'baseline_red_visible_mean_probability': old_negative_mean,
        'trained_red_visible_mean_probability': new_negative_mean,
        'positive_response_pass': leaf_responses_pass, 'red_error_pass': red_error_pass,
        'fit_loss_pass': fit_loss_pass, 'probe_pass': probe_pass})
    selection = {'fit_views': fit_views, 'probe_views': probe_views, 'fit_fruits': sorted(fit_fruits),
        'probe_fruits': sorted(probe_fruits), 'training_receipt_sha256': digest(TRAIN_RECEIPT),
        'workbook_sha256': digest(WORKBOOK), 'split_sha256': digest(SPLITS),
        'run32_checkpoint_sha256': state_hash, 'run37_classifier_sha256': digest(RUN37 / 'classifier.json'),
        'run37_threshold': float(json.loads((RUN37 / 'classifier.json').read_text())['threshold']),
        'run41_inventory_sha256': upstream['run41']['inventory_sha256'],
        'run42_inventory_sha256': upstream['run42']['inventory_sha256'],
        'steps': 128, 'mps_updates': 128, 'synthetic_training_images': 0, 'augmentation': False,
        'hidden_labels_used': False, 'target_association': 'recover_leaf_split_fruit(...).visible'}
    write_json(OUT / 'selection.json', selection)
    print(f'Run43 probe gate={probe_pass}; loss {initial_loss:.6f}->{final_loss:.6f}', flush=True)
    if not probe_pass:
        write_json(OUT / 'summary.json', {'stage': 'probe_failed', 'probe_pass': False,
            'fit_loss_pass': fit_loss_pass, 'leaf_responses_pass': leaf_responses_pass,
            'red_error_pass': red_error_pass, 'natural_independent_access': False,
            'mps_updates': 128, 'elapsed_seconds': time.monotonic() - started})
        return

    natural_receipt = json.loads(pairs.NATURAL.read_text(encoding='utf-8'))
    review = json.loads(pairs.REVIEW.read_text(encoding='utf-8'))
    natural_fruits = {view.split('_')[0] for view in
        list(natural_receipt['views']) + list(natural_receipt['clear_controls'])}
    if natural_fruits & (fit_fruits | probe_fruits):
        raise AssertionError('reserved natural review fruits overlap fit or probe fruit roles')
    source_hashes.update(snapshot_sources([pairs.NATURAL, pairs.REVIEW]))
    write_json(OUT / 'source_snapshot_hashes.json', source_hashes)
    classifier_record = json.loads((RUN37 / 'classifier.json').read_text(encoding='utf-8'))
    classifier = {'mean': np.asarray(classifier_record['standardization_mean']),
        'scale': np.asarray(classifier_record['standardization_scale']),
        'coefficients': np.asarray(classifier_record['coefficients']),
        'intercept': float(classifier_record['intercept'])}
    component.PROBABILITY_THRESHOLD = float(classifier_record['threshold'])
    trained_model.eval()
    natural = natural_score(rows, base_model, trained_model, classifier, device, natural_receipt, review)
    write_json(OUT / 'natural_routes.json', natural)
    write_json(OUT / 'summary.json', {'stage': 'natural_review_complete', 'probe_pass': True,
        'natural_route_summary': natural['route_summary'],
        'curve_has_new_point_hit_without_more_clear_false_fills': natural['curve_has_new_point_hit_without_more_clear_false_fills'],
        'mps_updates': 128, 'elapsed_seconds': time.monotonic() - started})
    print('Run43 natural route review complete.', flush=True)


if __name__ == '__main__':
    main()
