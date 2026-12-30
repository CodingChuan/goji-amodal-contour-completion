"""Evaluate source endpoint annotations and paired textured-leaf occlusion."""
from argparse import ArgumentParser
from collections import Counter
import csv
import importlib.util
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_new_severe_holdout as previous
from experiments.runners import run_goji_o3_connected_visible as severe
from experiments.runners import run_goji_single_view_runtime as runtime
from stereo_goji.draft5_internal_chord import longest_internal_chord_optimized, supercover_pixels

BASE, WORKBOOK = previous.BASE, previous.WORKBOOK
PARENT = previous.evaluation.PARENT
PREP = PARENT / '2026-11-11_run205_endpoint_leaf_accuracy'
OUT = PARENT / '2026-11-11_run206_endpoint_leaf_accuracy'
RAW = ROOT / 'data/raw/goji_annotated_views_20261111'
OCCLUDER = previous.evaluation.run_file(173, 'leaf_overlay.py')
ROUTER = previous.evaluation.run_file(175, 'route.py')
CLEAR = previous.evaluation.run_file(169, 'production_entry.py')
RELEASE = previous.evaluation.run_file(203, 'release_path.json')


def read(path):
    return BASE.read_json(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    previous_receipt = PREP / 'frozen_inputs.json'
    frozen = read(previous_receipt)
    for ref in frozen['bindings']:
        WORKBOOK.check(ref)
    frozen['bindings'].extend(WORKBOOK.prior.ref(path) for path in
                              (previous_receipt, Path(__file__), OUT / 'contract.md'))
    BASE.write_new(OUT / 'frozen_inputs.json', frozen)


def read_line(mask, transform):
    result = longest_internal_chord_optimized(mask, time_limit_seconds=2)
    line = result.chord
    if not (result.optimality_proven and line.valid):
        return dict(points=None, length_px=None, status=line.reason or result.status)
    registered = np.array((line.start_xy, line.end_xy))
    assert all(mask[y, x] for x, y in supercover_pixels(*registered))
    points = registered @ transform[:2, :2].T + transform[:2, 2]
    assert np.isfinite(points).all()
    return dict(points=points.tolist(), length_px=math.dist(*points), status='solved')


@torch.no_grad()
def predict():
    frozen = read(OUT / 'frozen_inputs.json')
    for ref in frozen['bindings']:
        WORKBOOK.check(ref)
    for ref in read(RELEASE)['bindings']:
        WORKBOOK.check(ref)
    router = load_module('goji_annotated_route', ROUTER)
    clear_module = load_module('goji_annotated_clear', CLEAR)
    _, attach, clear_type = clear_module.load_repaired_entry()
    clear = clear_type()
    mild = runtime.mild.clear.inference.Predictor()
    entry = WORKBOOK.prior.load_entry()
    heavy = WORKBOOK.prior.severe.clear.inference.Predictor()
    aspect = read(entry.RUN113 / 'predictions/receipt.json')['aspect']
    dest = OUT / 'predictions'
    dest.mkdir(exist_ok=True)
    timer = monotonic()
    forwards = 0

    def count(*_):
        nonlocal forwards
        forwards += 1
        if forwards > 1300 or monotonic() - timer > 900:
            raise TimeoutError('fixed forward or wall time budget exceeded')

    for model in (clear, mild, heavy):
        model.association.register_forward_hook(count)
        model.leaf.register_forward_hook(count)

    pilot = (571, 572, 621)
    rows = sorted(frozen['rows'], key=lambda row: (row['id'] not in pilot, row['id']))
    for row in rows:
        key = row['id']
        output = dest / f'{key}.json'
        if output.exists():
            continue
        WORKBOOK.check(row['ready'])
        masks, outputs = {}, []
        with np.load(ROOT / row['ready']['path'], allow_pickle=False) as case:
            roi, transform = case['roi'], case['input_to_source']
            if row['grade'] == 'o1':
                clear.bound_artifact, clear.bound_prior = case['artifact'], None
                with attach():
                    final = clear.predict(case['rgb'], case['raw'], roi)[1]
                route, reference = 'clear', case['reference']
            else:
                final = mild.predict(case['rgb'], case['raw'], roi)[1]
                route, reference = 'light', None
            conditions = [('natural', route, None, case['raw'], final)]
            for item in row['leaf_cases']:
                level = item['level']
                rgb, raw = case[f'{level}_rgb'], case[f'{level}_raw']
                route, detail = router.route(rgb, raw, roi)
                if route == 'heavy':
                    final, _ = severe.complete(entry, heavy, rgb, raw, roi, aspect)
                else:
                    final = mild.predict(rgb, raw, roi)[1]
                conditions.append((level, route, detail, raw, final))
            for condition, route, detail, raw, final in conditions:
                for arm, mask in (('visible', raw), ('completed', final)):
                    assert mask.shape == (256, 256) and mask.dtype == bool, (key, condition, arm)
                    masks[f'{condition}_{arm}'] = mask
                    iou = (float((mask & reference).sum() / (mask | reference).sum())
                           if reference is not None else None)
                    outputs.append(dict(condition=condition, arm=arm, route=route,
                                        route_evidence=detail, iou=iou, mask_px=int(mask.sum()),
                                        components=int(ndimage.label(mask)[1]),
                                        **read_line(mask, transform)))
        mask_path = dest / f'{key}_masks.npz'
        with mask_path.open('xb') as file:
            np.savez_compressed(file, **masks)
        BASE.write_new(output, dict(id=key, ready=row['ready'], source=row['source'],
                                    masks=WORKBOOK.prior.ref(mask_path), rows=outputs))
        print('predicted', key, [(r['condition'], r['route'], r['status']) for r in outputs[1::2]],
              f'forwards={forwards}', flush=True)
        if key == pilot[-1]:
            assert all((dest / f'{k}.json').is_file() for k in pilot)
            BASE.write_new(OUT / 'pilot.json', dict(ids=pilot, inference_isolated=True,
                                                   forwards=forwards, elapsed=monotonic()-timer))
    BASE.write_new(OUT / 'prediction_receipt.json', dict(
        input_binding=WORKBOOK.prior.ref(OUT / 'frozen_inputs.json'),
        outputs=[WORKBOOK.prior.ref(dest / f"{row['id']}.json") for row in frozen['rows']],
        forwards=forwards, elapsed_s=monotonic() - timer,
    ))


def score():
    frozen = read(OUT / 'frozen_inputs.json')
    receipt = read(OUT / 'prediction_receipt.json')
    WORKBOOK.check(receipt['input_binding'])
    points_source = read(RAW / 'endpoints.json')['images']
    assert set(map(int, points_source)) == set(range(571, 671))
    rows = []
    for enrollment, ref in zip(frozen['rows'], receipt['outputs']):
        WORKBOOK.check(ref)
        record = read(ROOT / ref['path'])
        WORKBOOK.check(record['masks'])
        key = record['id']
        assert enrollment['id'] == key
        annotated = points_source[str(key)]
        truth = np.array((annotated['top'], annotated['tail']), dtype=float)
        length = math.dist(*truth)
        assert np.isfinite(truth).all() and np.all((0 <= truth) & (truth < 1024))
        assert abs(length - annotated['length_px']) < .2, key
        specs = {item['level']: item for item in enrollment['leaf_cases']}
        with np.load(ROOT / enrollment['ready']['path'], allow_pickle=False) as ready:
            inverse = np.linalg.inv(ready['input_to_source'])
            projected = truth @ inverse[:2, :2].T + inverse[:2, 2]
            nearest = np.rint(projected).astype(int)
            l, t, r, b = enrollment['source_bbox']
            assert np.all((truth[:, 0] >= l - 2) & (truth[:, 0] <= r + 2)
                          & (truth[:, 1] >= t - 2) & (truth[:, 1] <= b + 2)), key
            for result in record['rows']:
                condition = result['condition']
                reference_hidden = None
                if condition in specs:
                    leaf = ready[f'{condition}_leaf']
                    reference_hidden = leaf[nearest[:, 1], nearest[:, 0]].tolist()
                errors = (None, None)
                signed = None
                matched = None
                if result['points'] is not None:
                    observed = np.array(result['points'])
                    direct = np.linalg.norm(observed - truth, axis=1)
                    swapped = np.linalg.norm(observed[::-1] - truth, axis=1)
                    matched = (observed if direct.sum() <= swapped.sum() else observed[::-1]).tolist()
                    errors = direct.tolist() if direct.sum() <= swapped.sum() else swapped.tolist()
                    signed = result['length_px'] - length
                rows.append(dict(id=key, grade=enrollment['grade'], condition=condition,
                                 arm=result['arm'], route=result['route'], status=result['status'],
                                 iou=result['iou'], mask_px=result['mask_px'],
                                 mask_components=result['components'],
                                 leaf_fraction=specs.get(condition, {}).get('coverage'),
                                 leaf_angle=specs.get(condition, {}).get('angle'),
                                 leaf_location=specs.get(condition, {}).get('location'),
                                 top_occluded=reference_hidden[0] if reference_hidden else None,
                                 tail_occluded=reference_hidden[1] if reference_hidden else None,
                                 ref_top=truth[0].tolist(), ref_tail=truth[1].tolist(),
                                 matched_top=matched[0] if matched else None,
                                 matched_tail=matched[1] if matched else None,
                                 reference_length_px=length, predicted_length_px=result['length_px'],
                                 top_error_px=errors[0], tail_error_px=errors[1],
                                 length_bias_px=signed, length_abs_error_px=abs(signed) if signed is not None else None))
    with (OUT / 'per_image.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = ('iou', 'top_error_px', 'tail_error_px', 'length_bias_px', 'length_abs_error_px')
    groups = {}
    rng = np.random.default_rng(204)
    for grade, condition in (('o1', 'natural'), ('o2', 'natural'), ('o1', 'light'), ('o1', 'heavy')):
        group = [r for r in rows if r['grade'] == grade and r['condition'] == condition]
        if not group:
            continue
        arms = {arm: {r['id']: r for r in group if r['arm'] == arm} for arm in ('visible', 'completed')}
        stats = {}
        for arm, entries in arms.items():
            stats[arm] = dict(total=len(entries), solved=sum(r['status'] == 'solved' for r in entries.values()),
                              routes=dict(Counter(r['route'] for r in entries.values())))
            for metric in metrics:
                v = [r[metric] for r in entries.values() if r[metric] is not None]
                stats[arm][metric] = (dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v))
                                      if v else None)
        stats['paired_change_completed_minus_visible'] = {}
        for metric in metrics:
            diffs = [arms['completed'][k][metric] - raw[metric]
                     for k, raw in arms['visible'].items()
                     if raw[metric] is not None and arms['completed'][k][metric] is not None]
            if diffs:
                arr = np.asarray(diffs)
                boot = rng.choice(arr, size=(10000, len(arr)), replace=True).mean(axis=1)
                stats['paired_change_completed_minus_visible'][metric] = dict(
                    n=len(arr), mean=float(arr.mean()), ci95=np.percentile(boot, (2.5, 97.5)).tolist())
        stats['reference_hidden'] = {
            k: sum(r[k] is True for r in arms['completed'].values())
            for k in ('top_occluded', 'tail_occluded')
        }
        groups[f'{grade}_{condition}'] = stats
    BASE.write_new(OUT / 'summary.json', dict(
        groups=groups, rows=len(rows),
        endpoint_unit='1024-by-1024 source-image pixels',
        iou_reference='RGB-only visible foreground estimate from the unoccluded source',
        screening=dict(Counter(r['role'] for r in frozen['source_screening'])),
        total_source_px_to_registered_px_ratio=2,
    ))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'predict', 'score'))
    {'prepare': prepare, 'predict': predict, 'score': score}[parser.parse_args().stage]()
