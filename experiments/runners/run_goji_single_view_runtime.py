"""Time the frozen contour and exact length routes against saved outputs."""
from argparse import ArgumentParser
from contextlib import nullcontext
import importlib.util
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_goji_natural_unified_evaluation as evaluation
from experiments.runners import run_goji_o3_pipeline_ablation as severe
from experiments.runners import run_natural_goji_visible_outline_validation as mild
from stereo_goji.draft5_internal_chord import longest_internal_chord_optimized

BASE = evaluation.BASE
WORKBOOK = evaluation.WORKBOOK
OUT = evaluation.PARENT / '2026-11-11_run200_single_view_runtime'
SAMPLE_COUNT = 12


def load_clear():
    path = evaluation.run_file(169, 'production_entry.py')
    spec = importlib.util.spec_from_file_location('goji_final_clear', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner, attach, predictor_type = module.load_repaired_entry()
    records = {r['view']: r for r in runner.load_locked_source_records()[0]}
    generator, *_ = runner.load_generator(runner.expected_generator_sha())
    model = predictor_type()

    def predict(key):
        row = records[key]
        source = BASE.open_bound(ROOT / row['source_image_path'], row['source_image_sha256'], 'RGB')
        rgb = BASE.open_bound(ROOT / row['ready_rgb_path'], row['ready_rgb_sha256'], 'RGB')
        weak = BASE.open_bound(ROOT / row['source_mask_path'], row['source_mask_sha256'], 'L')
        meta = row['metadata']['preprocessing']
        weak, _ = runner.replay.refresh_source_mask(source, weak, meta['candidate_bbox_xyxy_exclusive'], generator)
        raw = BASE.crop_mask(weak, meta)
        roi = runner._crop_box(row)
        model.bind_source(row)
        return rgb, lambda: model.predict(rgb, raw, roi)[1]

    return model, predict, attach()


def load_mild():
    records = {view: (rec, source) for grade, view, rec, source, _ in mild.acceptance_records()
               if grade == 'light'}
    model = mild.clear.inference.Predictor()
    generator, generator_sha, *_ = mild.replay.load_frozen_weak_generator(ROOT / 'stereo_goji/visible_mask.py')
    assert generator_sha == mild.receipt(mild.clear.ACTIVE)['generator_sha256']

    def predict(key):
        rec, source = records[key]
        side = rec['view']
        rgb_sha = rec.get('ready_rgb_sha256') or rec['ready_rgb_file_sha256']
        rgb = BASE.open_bound(ROOT / rec['ready_rgb_path'], rgb_sha, 'RGB')
        original = BASE.open_bound(ROOT / rec['source_image_path'], rec['source_image_sha256'], 'RGB')
        weak = BASE.open_bound(ROOT / source[f'{side}_mask_path'], source[f'{side}_mask_sha256'], 'L')
        meta = rec['preprocessing']
        weak, _ = mild.replay.refresh_source_mask(original, weak, meta['candidate_bbox_xyxy_exclusive'], generator)
        raw = BASE.crop_mask(weak, meta)
        roi = np.asarray(BASE.bounds(rec)) + (10, 10, -10, -10)
        return rgb, lambda: model.predict(rgb, raw, roi)[1]

    return model, predict, nullcontext()


def load_severe():
    entry = WORKBOOK.prior.load_entry()
    records = {row['key']: (row, rec) for row, rec in WORKBOOK.collect(entry)}
    model = WORKBOOK.prior.severe.clear.inference.Predictor()
    generator, generator_sha, *_ = WORKBOOK.prior.severe.replay.load_frozen_weak_generator(
        ROOT / 'stereo_goji/visible_mask.py')
    assert generator_sha == BASE.read_json(WORKBOOK.prior.severe.OUT / 'predictions/receipt.json')['generator_sha256']
    aspect = BASE.read_json(entry.RUN113 / 'predictions/receipt.json')['aspect']

    def predict(key):
        row, rec = records[key]
        rgb, raw, box, _ = WORKBOOK.prior.prepare(row, rec, generator)
        roi = np.asarray(box) + (10, 10, -10, -10)
        return rgb, lambda: severe.complete(entry, model, rgb, raw, roi, aspect)[1]

    return model, predict, nullcontext()


@torch.no_grad()
def main(grade):
    summary = evaluation.read(evaluation.OUT / 'summary.json')
    ref = summary['results']
    WORKBOOK.check(ref)
    roster = sorted((r for r in WORKBOOK.csv_rows(ROOT / ref['path'])
                     if (r['grade'], r['group']) == (grade, 'train')),
                    key=lambda r: (int(r['fruit_id']), r['view']))
    selected = [roster[i * (len(roster)-1) // (SAMPLE_COUNT-1)] for i in range(SAMPLE_COUNT)]
    assert len({row['view'] for row in selected}) == SAMPLE_COUNT
    loader = {'O1': load_clear, 'O2': load_mild, 'O3': load_severe}[grade]
    model, prepare, attachment = loader()
    root_start = perf_counter()
    forwards = 0

    def count(*_):
        nonlocal forwards
        forwards += 1
        if forwards > 82 or perf_counter() - root_start > 75:
            raise TimeoutError(f'{grade} timing budget exceeded')

    model.association.register_forward_hook(count)
    model.leaf.register_forward_hook(count)
    records = []
    with attachment:
        for index, row in enumerate([selected[0], *selected]):
            key = row['view']
            rgb, predict = prepare(key)
            expected_rgb = BASE.open_bound(ROOT / row['rgb_path'], row['rgb_sha256'], 'RGB')
            expected_mask = BASE.open_bound(ROOT / row['mask_path'], row['mask_sha256'], 'L') > 0
            assert np.array_equal(rgb, expected_rgb), key
            torch.mps.synchronize()
            start = perf_counter()
            mask = predict()
            torch.mps.synchronize()
            contour_ms = 1000 * (perf_counter() - start)
            assert np.array_equal(mask, expected_mask), key
            print(key, 'warmup' if index == 0 else 'timed', round(contour_ms, 3), flush=True)
            if index == 0:
                continue
            chord_ms = None
            if row['usable'] == 'True':
                start = perf_counter()
                solved = longest_internal_chord_optimized(mask, time_limit_seconds=2)
                chord_ms = 1000 * (perf_counter() - start)
                assert solved.optimality_proven and solved.chord.valid, key
                assert math.isclose(solved.chord.length_px, float(row['length_px'])), key
            records.append(dict(view=key, contour_ms=contour_ms, chord_ms=chord_ms,
                                total_ms=contour_ms + chord_ms if chord_ms is not None else None))
    assert len(records) == SAMPLE_COUNT
    BASE.write_new(OUT / f'{grade}.json', dict(
        rows=records, forwards=forwards, source=ref, torch_version=str(torch.__version__),
        torch_threads=torch.get_num_threads(), device=str(model.device),
    ))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('grade', choices=('O1', 'O2', 'O3'))
    main(parser.parse_args().grade)
