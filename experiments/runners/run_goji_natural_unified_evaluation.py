"""Re-evaluate the three frozen contour routes with one verification protocol."""
from ast import literal_eval
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners.run_goji_shared_ellipse import BASE, WORKBOOK, WORKFLOW
from stereo_goji.draft5_internal_chord import supercover_pixels

PARENT = WORKFLOW.OUT.parent
OUT = PARENT / '2026-11-11_run199_natural_unified_evaluation'
SPLIT = ROOT / 'data/splits/draft5_contour_endpoint_v1/split_assignments.csv'
COUNTS = {
    ('O1', 'train'): 482, ('O1', 'validation'): 78,
    ('O2', 'train'): 108, ('O2', 'test'): 42, ('O2', 'validation'): 20,
    ('O3', 'train'): 78, ('O3', 'test'): 10, ('O3', 'validation'): 12,
}


def run_file(number, relative):
    directory, = PARENT.glob(f'*_run{number}_*')
    return directory / relative


def read(path):
    return BASE.read_json(path)


def matches(path, sha):
    assert BASE.digest(path) == sha, path


def image_ref(path, sha):
    return dict(path=path, sha256=sha)


def receipt_rows(path):
    rows = read(path)['rows']
    index = {row['view']: row for row in rows}
    assert len(rows) == len(index), path
    return index


def clear_cases():
    release_path = run_file(169, 'engineering_acceptance.json')
    release = read(release_path)
    line_path = run_file(169, 'confirmed_lines/receipt.json')
    live_path = run_file(169, 'live/receipt.json')
    scope_path = run_file(169, 'exact_reuse_scope.json')
    matches(line_path, release['line_receipt_sha256'])
    matches(live_path, release['live_receipt_sha256'])
    matches(scope_path, release['exact_reuse_scope_sha256'])
    matches(run_file(169, 'live_review.json'), release['live_review_sha256'])
    scope = read(scope_path)
    assert release['status'] == scope['status'] == 'passed'
    matches(run_file(169, 'candidate_joined_edge.py'), scope['candidate_sha256'])
    for path, sha in read(run_file(157, 'development_release.json'))['bound_sha256'].items():
        matches(ROOT / path, sha)
    train = run_file(157, 'training/combined_receipt.json')
    validation = run_file(157, 'validation/receipt.json')
    matches(train, scope['previous_receipt_sha256'])
    matches(validation, scope['previous_validation_sha256'])
    base = receipt_rows(train) | receipt_rows(validation)
    live = receipt_rows(live_path)
    lines = receipt_rows(line_path)
    assert set(base) == set(lines) and len(lines) == 560
    for key, line in lines.items():
        row = base[key]
        prediction = live.get(key, row)
        if key not in live and row['split'] == 'train':
            assert key in scope['unaffected_views'], key
        assert row['category'] == 'clear' and line['proven_optimum'] and line['supercover_inside']
        assert line['mask_sha256'] == prediction['mask_sha256'], key
        yield dict(view=key, grade='O1', group=row['split'], review='recognized', line=line,
                   source=image_ref(row['source_image_path'], row['source_image_sha256']),
                   rgb=image_ref(row['ready_rgb_path'], row['ready_rgb_sha256']),
                   mask=image_ref(prediction['mask_path'], prediction['mask_sha256']))


def mild_cases():
    receipt_path = run_file(110, 'predictions/receipt.json')
    manifest_path = run_file(136, 'manifest.json')
    lines_path = run_file(136, 'full/status.json')
    manifest = read(manifest_path)
    evidence = read(run_file(141, 'receipt.json'))
    matches(receipt_path, manifest['frozen'][str(receipt_path.relative_to(ROOT))])
    verdicts = run_file(110, 'review/author_visual_readjudication.json')
    matches(verdicts, manifest['frozen'][str(verdicts.relative_to(ROOT))])
    matches(manifest_path, evidence['manifest_sha256'])
    matches(lines_path, evidence['line_records_sha256'])
    for path, sha in read(receipt_path)['frozen'].items():
        matches(ROOT / path, sha)
    final = {row['view']: row for row in receipt_rows(receipt_path).values() if row['cohort'] == 'light'}
    lines = receipt_rows(lines_path)
    selected = {row['view']: row for row in manifest['rows'] if row['cohort'] == 'O2'}
    assert set(selected) == set(final) and len(final) == 170
    for key, row in selected.items():
        prediction = final[key]
        line = lines[key]
        assert row['validity'] == 'valid'
        assert row['role'] == line['role'] == prediction['role'], key
        assert row['image_sha256'] == line['image_sha256'] == prediction['rgb_sha256'], key
        assert row['mask_sha256'] == line['mask_sha256'] == prediction['mask_sha256'], key
        assert row['recognition_status'] == line['recognition_status'], key
        yield dict(view=key, grade='O2', group=row['role'], review=row['recognition_status'], line=line,
                   source=dict(sha256=prediction['source_sha256']),
                   rgb=image_ref(prediction['rgb_path'], prediction['rgb_sha256']),
                   mask=image_ref(prediction['mask_path'], prediction['mask_sha256']))


def severe_cases():
    comparison_path = run_file(198, 'receipt.json')
    for binding in read(run_file(198, 'binding.json'))['paths']:
        WORKBOOK.check(binding)
    for binding in read(run_file(198, 'summary.json'))['bindings']:
        WORKBOOK.check(binding)
    replay = receipt_rows(comparison_path)
    release_path = run_file(195, 'predictions/receipt.json')
    for binding in read(release_path)['bindings']:
        WORKBOOK.check(binding)
    final = receipt_rows(release_path)
    assignments = {row['key']: row for row in WORKBOOK.csv_rows(run_file(191, 'assignments.csv'))}
    review = WORKBOOK.csv_rows(run_file(195, 'view_results.csv'))
    assert set(final) == set(replay) == set(assignments) == {row['view'] for row in review}
    assert len(review) == len(final) == 100
    for row in review:
        key = row['view']
        prediction = final[key]
        source = assignments[key]
        assert prediction['mask'] == replay[key]['full'] and prediction['rgb'] == replay[key]['rgb'], key
        assert prediction['role'] == source['evaluation_group'] == row['evaluation_group'], key
        assert row['mask_path'] == prediction['mask']['path'] and row['rgb_path'] == prediction['rgb']['path']
        line = dict(status=row['geometry_status'], length_px=None, endpoints_xy=None)
        if line['status'] == 'drawn':
            line.update(length_px=float(row['length_px']), endpoints_xy=literal_eval(row['endpoints_xy']))
        yield dict(view=key, grade='O3', group=row['evaluation_group'],
                   review=row['review_status'], line=line,
                   source=image_ref(source['source_path'], source['source_sha256']),
                   rgb=prediction['rgb'], mask=prediction['mask'])


def audit(cases, source_rows):
    groups = Counter()
    checked_groups = set()
    output = []
    for case in cases:
        key = case['view']
        fruit, side = key.split('_')
        source = source_rows[fruit]
        grade, group = case['grade'], case['group']
        original = source['original_split']
        assert grade == source['workbook_occlusion_grade'], key
        assert group == ('validation' if original == 'unassigned' else original), key
        path, sha = source[f'{side}_image_path'], source[f'{side}_image_sha256']
        assert case['source']['sha256'] == sha and case['source'].get('path', path) == path, key
        WORKBOOK.check(image_ref(path, sha))
        rgb, mask = (
            BASE.open_bound(ROOT / case[field]['path'], case[field]['sha256'], mode)
            for field, mode in (('rgb', 'RGB'), ('mask', 'L'))
        )
        assert rgb.shape == (256, 256, 3) and mask.shape == (256, 256), key
        mask = mask > 0
        status, line = case['review'], case['line']
        assert status in WORKBOOK.readout.RECOGNITION, key
        usable = line['status'] == 'drawn'
        if usable:
            assert status == 'recognized', key
            assert ndimage.label(mask)[1] == 1 and np.array_equal(mask, ndimage.binary_fill_holes(mask)), key
            endpoints = line['endpoints_xy']
            assert math.isclose(line['length_px'], math.dist(*endpoints)), key
            assert all(mask[y, x] for x, y in supercover_pixels(*endpoints)), key
            if (grade, group) not in checked_groups:
                record = dict(view=key, validity='valid', recognition_status='recognized',
                              mask_path=case['mask']['path'], mask_sha256=case['mask']['sha256'])
                rerun = WORKBOOK.readout.read_line(record)
                assert rerun['status'] == 'drawn' and math.isclose(line['length_px'], rerun['length_px']), key
                checked_groups.add((grade, group))
                print(f'Exact length replay {grade} {group} {key}', flush=True)
        else:
            assert line['endpoints_xy'] is None and line['length_px'] is None, key
        groups[grade, group] += 1
        output.append(dict(
            view=key, fruit_id=fruit, grade=grade, group=group, original_split=original,
            source_image_path=path, source_sha256=sha, rgb_path=case['rgb']['path'],
            rgb_sha256=case['rgb']['sha256'], mask_path=case['mask']['path'],
            mask_sha256=case['mask']['sha256'], review_status=status, line_status=line['status'],
            usable=usable, length_px=line['length_px'], endpoints_xy=line['endpoints_xy'],
        ))
    assert groups == COUNTS and set(groups) == checked_groups
    assert len({r['view'] for r in output}) == len(output)
    return output


def main():
    source = {row['fruit_id']: row for row in WORKBOOK.csv_rows(SPLIT)}
    assert len(source) == 500
    inputs = [
        Path(__file__).resolve(), SPLIT, OUT / 'contract.md',
        run_file(169, 'production_entry.py'), run_file(169, 'engineering_acceptance.json'),
        run_file(169, 'confirmed_lines/receipt.json'), run_file(169, 'exact_reuse_scope.json'),
        run_file(110, 'predictions/receipt.json'), run_file(136, 'manifest.json'),
        run_file(136, 'full/status.json'), run_file(195, 'predictions/receipt.json'),
        run_file(195, 'view_results.csv'), run_file(198, 'receipt.json'),
    ]
    BASE.write_new(OUT / 'binding.json', dict(inputs=[WORKBOOK.prior.ref(path) for path in inputs]))
    cases = [*clear_cases(), *mild_cases(), *severe_cases()]
    rows = audit(cases, source)
    clusters = defaultdict(list)
    for row in rows:
        clusters[row['grade'], row['group']].append(row)
    groups = {}
    for (grade, group), subset in sorted(clusters.items()):
        groups.setdefault(grade, {})[group] = dict(
            fruits=len({r['fruit_id'] for r in subset}), views=len(subset),
            usable=sum(r['usable'] for r in subset),
        )
    o3_test = [r for r in rows if (r['grade'], r['group']) == ('O3', 'test')]
    assert len({r['fruit_id'] for r in o3_test}) == 5
    WORKBOOK.save_csv(OUT / 'view_results.csv', rows)
    BASE.write_new(OUT / 'summary.json', dict(
        evaluation='retrospective', groups=groups, total_views=len(rows), new_model_forwards=0,
        exact_line_replays=len(COUNTS), severe_test=o3_test,
        results=WORKBOOK.prior.ref(OUT / 'view_results.csv'),
    ))
    print(groups, flush=True)


if __name__ == '__main__':
    main()
