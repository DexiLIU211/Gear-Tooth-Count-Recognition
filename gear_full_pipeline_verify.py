# -*- coding: utf-8 -*-
"""End-to-end verification of frozen quality-gated gear recognition strategies.

DEVELOPMENT evidence only; not independent/blind external validation.
No labels enter algorithm decisions. No images are modified on disk; no ABB calls.

Place this file alongside existing project modules:
  gear_third_stage_recovery.py, gear_recovery_local_refine.py,
  gear_geometry_consistency_pilot.py and their dependencies.

Run on 162 real photos (PyCharm script parameters):
  --input dataset_external --output full_verify162 --repeats 3 --expect 162

Run on 48 B/C/D/E photos and their six synthetic conditions:
  --input dataset --output full_verify48_stress --stress --repeats 1 --expect 336

Policies are NOT tuned here. Joint2 and Joint3Full13 call the unchanged
gear_third_stage_recovery.process(). Joint3Local uses identical first two
stages and the unchanged LocalRefine.calculate() on rejection only.

For fair end-to-end comparison every method starts from the same unmodified
in-memory grayscale source, independently performs its own 9x9 Gaussian blur,
segmentation, FFT, quality gate, and optional recovery. Image disk I/O and
synthetic-condition construction are excluded from timing.
"""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_gate_unified_timing import read_gt
from gear_geometry_incremental_test import variants
from gear_geometry_consistency_pilot import analyze
from gear_third_stage_recovery import process, accepted, subset_from_stem, RATIO_GATE
from gear_recovery_local_refine import calculate

METHODS = ('Joint2', 'Joint3Full13', 'Joint3Local')
DETAIL_COLS = (
    'file', 'condition', 'model', 'reference_teeth', 'lighting', 'disturbance',
    'subset', 'method', 'decision', 'predicted_teeth', 'correct_accept',
    'wrong_accept', 'rejected', 'used_background', 'used_third_stage',
    'third_stage_threshold_trials', 'third_stage_refined',
    'third_stage_selected_threshold', 'third_stage_peak_ratio',
    'third_stage_seeds', 'median_elapsed_ms', 'mean_elapsed_ms',
    'median_stage3_ms', 'repeats', 'error',
)
TRIAL_COLS = ('file', 'condition', 'method', 'repeat', 'decision',
              'predicted_teeth', 'elapsed_ms', 'stage3_ms')
SUMMARY_COLS = (
    'subset', 'method', 'n_conditions', 'accepted_correct',
    'accepted_wrong', 'rejected', 'coverage_pct', 'correct_accept_pct',
    'wrong_accept_pct', 'accepted_accuracy_pct', 'used_background',
    'used_third_stage', 'mean_elapsed_ms', 'median_elapsed_ms',
    'p90_elapsed_ms', 'mean_stage3_ms_if_triggered',
    'mean_threshold_trials_if_triggered', 'errors',
)
CHANGE_COLS = ('file', 'condition', 'reference_teeth',
               'joint2_pred', 'joint2_decision',
               'full13_pred', 'full13_decision',
               'local_pred', 'local_decision',
               'local_correct', 'full13_correct',
               'local_stage3_threshold_trials')


def save_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def run_local3(gray):
    """Same stage1/2 and gate as previous Joint3; only stage3 is LocalRefine."""
    started = time.perf_counter()
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    decision = 'REJECT'
    pred = None
    background_calls = 0
    third_calls = 0
    n_trials = 0
    refined = 0
    threshold = ''
    quality = ''
    seeds = ''
    stage3_ms = ''
    error_parts = []
    try:
        tri = analyze(blurred, 'TriangleGlobal')
        if accepted(tri, True):
            decision = 'ACCEPT_TRIANGLE'
            pred = int(tri['predicted_teeth'])
        else:
            background_calls = 1
            mad = analyze(blurred, 'BackgroundMAD')
            if accepted(mad, True):
                decision = 'ACCEPT_MAD'
                pred = int(mad['predicted_teeth'])
            else:
                third_calls = 1
                rec = calculate(blurred, 'LocalRefine', max_seeds=2)
                stage3_ms = float(rec['elapsed_ms'])
                n_trials = int(rec['threshold_trials'])
                refined = int(rec['refined'])
                threshold = rec['selected_threshold']
                quality = rec['peak_ratio']
                seeds = rec['coarse_seed_thresholds']
                if rec.get('error'):
                    error_parts.append(str(rec['error']))
                if rec['decision'] == 'ACCEPT':
                    decision = 'ACCEPT_LOCAL'
                    pred = int(rec['prediction'])
    except (cv2.error, ValueError, IndexError, FloatingPointError, TypeError) as exc:
        error_parts.append(type(exc).__name__ + ': ' + str(exc))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        'decision': decision,
        'predicted_teeth': '' if pred is None else pred,
        'used_background': background_calls,
        'used_third_stage': third_calls,
        'third_stage_threshold_trials': n_trials,
        'third_stage_refined': refined,
        'third_stage_selected_threshold': threshold,
        'third_stage_peak_ratio': quality,
        'third_stage_seeds': seeds,
        'stage3_ms': stage3_ms,
        'elapsed_ms': elapsed_ms,
        'error': '; '.join(error_parts),
    }


def one_run(gray, method):
    if method == 'Joint3Local':
        return run_local3(gray)
    name = 'Joint2' if method == 'Joint2' else 'Joint3'
    r = process(gray, name)
    stage3 = int(r['used_full13'])
    return {
        'decision': r['decision'],
        'predicted_teeth': r['predicted_teeth'],
        'used_background': int(r['used_background']),
        'used_third_stage': stage3,
        'third_stage_threshold_trials': 13 if stage3 else 0,
        'third_stage_refined': stage3,
        'third_stage_selected_threshold': r.get('full13_threshold', ''),
        'third_stage_peak_ratio': r.get('full13_peak_ratio', ''),
        'third_stage_seeds': '',
        'stage3_ms': '',  # full end-to-end time measured; no separate stage timer
        'elapsed_ms': float(r['elapsed_ms']),
        'error': r['error'],
    }


def pct(n, d):
    return round(n * 100.0 / d, 2) if d else ''


def summarize(rows, subset, method):
    subset_rows = [r for r in rows if r['method'] == method and (
        subset == 'all' or r['condition'] == subset or
        (subset == 'synthetic' and r['condition'] != 'original') or
        (subset in ('routine', 'challenging') and
         r['subset'] == subset and r['condition'] == 'original'))]
    n = len(subset_rows)
    if not n:
        return None
    correct = sum(r['correct_accept'] for r in subset_rows)
    wrong = sum(r['wrong_accept'] for r in subset_rows)
    rejected = sum(r['rejected'] for r in subset_rows)
    times = [r['median_elapsed_ms'] for r in subset_rows]
    called = [r for r in subset_rows if r['used_third_stage']]
    stage3 = [r['median_stage3_ms'] for r in called if r['median_stage3_ms'] != '']
    return {
        'subset': subset, 'method': method, 'n_conditions': n,
        'accepted_correct': correct, 'accepted_wrong': wrong,
        'rejected': rejected, 'coverage_pct': pct(correct+wrong, n),
        'correct_accept_pct': pct(correct, n),
        'wrong_accept_pct': pct(wrong, n),
        'accepted_accuracy_pct': pct(correct, correct+wrong),
        'used_background': sum(r['used_background'] for r in subset_rows),
        'used_third_stage': len(called),
        'mean_elapsed_ms': round(float(np.mean(times)), 3),
        'median_elapsed_ms': round(float(np.median(times)), 3),
        'p90_elapsed_ms': round(float(np.percentile(times, 90)), 3),
        'mean_stage3_ms_if_triggered': round(float(np.mean(stage3)), 3) if stage3 else '',
        'mean_threshold_trials_if_triggered':
            round(float(np.mean([r['third_stage_threshold_trials'] for r in called])), 2) if called else '',
        'errors': sum(bool(r['error']) for r in subset_rows),
    }


def main():
    p = argparse.ArgumentParser(description='Frozen three-method end-to-end gear recognition comparison')
    p.add_argument('--input', type=Path, required=True, help='Dataset root directory')
    p.add_argument('--output', type=Path, default=Path('full_verify162'))
    p.add_argument('--stress', action='store_true', help='Original + six correlated synthetic variants')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--limit', type=int, default=0, help='For smoke tests only')
    p.add_argument('--expect', type=int, default=0, help='Assert exact number of conditions')
    a = p.parse_args()
    if not a.input.is_dir():
        p.error('Input folder does not exist: ' + str(a.input))
    if a.repeats < 1 or a.warmup < 0 or a.limit < 0 or a.expect < 0:
        p.error('repeats>=1, warmup>=0, limit>=0, expect>=0 required')
    files = sorted(f for f in a.input.rglob('*')
                   if f.is_file() and f.suffix.lower() in EXTENSIONS)
    if a.limit:
        files = files[:a.limit]
    if not files:
        p.error('No recognized image files found')
    estimated_conditions = len(files) * (7 if a.stress else 1)
    if a.expect and estimated_conditions != a.expect:
        p.error('Expected %d conditions but found %d files x %d conditions = %d. Check the input folder.' % (a.expect, len(files), 7 if a.stress else 1, estimated_conditions))
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True, exist_ok=True)
    details = []
    trials = []
    for i, path in enumerate(files, 1):
        label, teeth = read_gt(path, a.input)
        if teeth is None:
            p.error('Unrecognized GT label from file/folder (do not silently skip): '+str(path))
        gray = load_gray(path)
        rel = path.relative_to(a.input).as_posix()
        sub, lighting, disturbance = subset_from_stem(path)
        variants_this = list(variants(gray, a.stress))
        for condition, img in variants_this:
            # Warmup results do not enter measurement or scoring.
            for warm in range(a.warmup):
                for method in METHODS[warm % 3:] + METHODS[:warm % 3]:
                    one_run(img, method)
            captured = defaultdict(list)
            for repeat in range(a.repeats):
                order = METHODS[(i + repeat) % 3:] + METHODS[:(i + repeat) % 3]
                for method in order:
                    out = one_run(img, method)
                    captured[method].append(out)
                    trials.append({
                        'file': rel, 'condition': condition, 'method': method,
                        'repeat': repeat + 1, 'decision': out['decision'],
                        'predicted_teeth': out['predicted_teeth'],
                        'elapsed_ms': round(out['elapsed_ms'], 3),
                        'stage3_ms': out['stage3_ms'],
                    })
            for method in METHODS:
                per_run = captured[method]
                if len({(x['decision'], str(x['predicted_teeth']),
                         x['used_background'], x['used_third_stage']) for x in per_run}) != 1:
                    raise RuntimeError('Non-repeatable decisions: '+rel+'/'+condition+'/'+method)
                r = per_run[0]
                pred = r['predicted_teeth']
                accepted_flag = pred != '' and pred is not None
                times = [float(x['elapsed_ms']) for x in per_run]
                stage3times = [float(x['stage3_ms']) for x in per_run if x['stage3_ms'] != '']
                details.append({
                    'file': rel, 'condition': condition, 'model': label,
                    'reference_teeth': teeth, 'lighting': lighting,
                    'disturbance': disturbance, 'subset': sub,
                    'method': method, 'decision': r['decision'],
                    'predicted_teeth': pred,
                    'correct_accept': int(accepted_flag and int(pred)==teeth),
                    'wrong_accept': int(accepted_flag and int(pred)!=teeth),
                    'rejected': int(not accepted_flag),
                    'used_background': r['used_background'],
                    'used_third_stage': r['used_third_stage'],
                    'third_stage_threshold_trials': r['third_stage_threshold_trials'],
                    'third_stage_refined': r['third_stage_refined'],
                    'third_stage_selected_threshold': r['third_stage_selected_threshold'],
                    'third_stage_peak_ratio': r['third_stage_peak_ratio'],
                    'third_stage_seeds': r['third_stage_seeds'],
                    'median_elapsed_ms': round(float(np.median(times)), 3),
                    'mean_elapsed_ms': round(float(np.mean(times)), 3),
                    'median_stage3_ms': round(float(np.median(stage3times)), 3) if stage3times else '',
                    'repeats': a.repeats,
                    'error': '; '.join(sorted(set(x['error'] for x in per_run if x['error']))),
                })
        print(f'[{i}/{len(files)}] {rel} | conditions {len(variants_this)}', flush=True)
    n_conditions = len(details) // len(METHODS)
    if n_conditions * len(METHODS) != len(details):
        raise RuntimeError('Incomplete method rows')
    if a.expect and n_conditions != a.expect:
        raise RuntimeError('Expected %d conditions but measured %d. Check your image folders.' %
                           (a.expect, n_conditions))
    summary = [s for sub in (['all', 'original'] + (['synthetic'] if a.stress else []) +
                               (['routine', 'challenging'] if not a.stress else []) +
                               ([x for x in sorted({r['condition'] for r in details}) if x != 'original'] if a.stress else []))
               for meth in METHODS if (s := summarize(details, sub, meth)) is not None]
    by_key = {(r['file'], r['condition'], r['method']): r for r in details}
    change_rows = []
    for file, cond in sorted({(r['file'],r['condition']) for r in details}):
        a2 = by_key[file,cond,'Joint2']
        f13 = by_key[file,cond,'Joint3Full13']
        loc = by_key[file,cond,'Joint3Local']
        if (str(a2['predicted_teeth']) != str(f13['predicted_teeth']) or
            str(f13['predicted_teeth']) != str(loc['predicted_teeth'])):
            change_rows.append({
                'file': file, 'condition': cond,
                'reference_teeth': a2['reference_teeth'],
                'joint2_pred': a2['predicted_teeth'],
                'joint2_decision': a2['decision'],
                'full13_pred': f13['predicted_teeth'],
                'full13_decision': f13['decision'],
                'local_pred': loc['predicted_teeth'],
                'local_decision': loc['decision'],
                'local_correct': loc['correct_accept'],
                'full13_correct': f13['correct_accept'],
                'local_stage3_threshold_trials': loc['third_stage_threshold_trials'],
            })
    save_csv(a.output/'full_details.csv', DETAIL_COLS, details)
    save_csv(a.output/'full_timing_trials.csv', TRIAL_COLS, trials)
    save_csv(a.output/'full_summary.csv', SUMMARY_COLS, summary)
    save_csv(a.output/'full_changes.csv', CHANGE_COLS, change_rows)
    with (a.output/'run_info.json').open('w', encoding='utf-8') as f:
        json.dump({'input': str(a.input), 'images': len(files),
                   'conditions': n_conditions, 'synthetic_stress': a.stress,
                   'repeats': a.repeats, 'warmup': a.warmup,
                   'opencv_threads': cv2.getNumThreads(),
                   'peak_ratio_gate': RATIO_GATE, 'local_max_seeds': 2,
                   'independent_holdout': False,
                   'timing_scope': 'new blur + segmentation + FFT + geometry + optional third stage; excludes image load',
                   'methods': METHODS}, f, ensure_ascii=False, indent=2)
    print('\nEND-TO-END SUMMARY (same input conditions, development/exploratory):')
    for row in [r for r in summary if r['subset']=='all']:
        print('{method:14} {accepted_correct:3}/{n_conditions:<3} correct, '
              'wrong={accepted_wrong:<2}, reject={rejected:<3}, '
              'mean_ms={mean_elapsed_ms}, P90={p90_elapsed_ms}, stage3_calls={used_third_stage}'.format(**row))
    err_count = sum(bool(r['error']) for r in details)
    if err_count:
        print('WARNING: %d condition-method rows have errors. Inspect full_details.csv.' % err_count)
    print('Changed predictions vs other methods:',len(change_rows))
    print('No labels used for predictions. Results on previously inspected images are NOT independent validation.')
    print('Saved in', a.output.resolve())

if __name__ == '__main__':
    main()
