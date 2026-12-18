# -*- coding: utf-8 -*-
"""Bounded local refinement of FastBand7 on images already rejected by Joint2.

Research/development experiment, NOT an independent holdout. The image label is
used solely for scoring after prediction, never for thresholds or decisions.

Procedure per rejected image:
  (1) Coarse thresholds: 30,40,...,90.
  (2) If quality gate accepts, finish at 7 trials.
  (3) Otherwise rank coarse thresholds by spectral peak ratio, then sample
      only their immediate +/-5 neighbours, at most two seed locations.
  (4) Re-run the same stable_select, spectral gate and geometry gate.
  (5) Reject if none is reliable. Full13 is a comparator, NOT a fallback.

Uses the original attempt(), stable_select(), geometry_caution() and fixed
RATIO_GATE=2.0 from the preceding development scripts. No robot commands.

Put next to gear_recovery_fast7_check.py and other existing modules.

PyCharm script parameters:
  --input dataset_external --baseline recovery162/recovery_details.csv --output recovery_local --repeats 3
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import load_gray
from gear_batch_validate import attempt
from gear_adaptive_speed_compare import THRESHOLDS_7, THRESHOLDS_13, selected
from gear_geometry_consistency_pilot import geometry_caution
from gear_third_stage_recovery import RATIO_GATE, full13_geometry

COLUMNS = (
    'file', 'model', 'reference_teeth', 'method', 'decision', 'prediction',
    'correct_accept', 'wrong_accept', 'rejected', 'selected_threshold',
    'stable_run', 'peak_ratio', 'geometry_caution', 'coarse_seed_thresholds',
    'tested_thresholds', 'threshold_trials', 'refined', 'elapsed_ms', 'error'
)


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, columns):
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def get_assessment(blurred, cache):
    """Apply the ORIGINAL selection/quality logic; no ground truth access."""
    keys = sorted(cache)
    r = selected([cache[k] for k in keys], keys)
    ans = dict(decision='REJECT', prediction='',
               selected_threshold='' if r['threshold'] is None else int(r['threshold']),
               stable_run=int(r['stable_run']),
               peak_ratio='' if r['peak_ratio'] is None else float(r['peak_ratio']),
               geometry_caution='', error='')
    if (r['predicted'] is None or r['threshold'] is None or
            r['peak_ratio'] is None or float(r['peak_ratio']) < RATIO_GATE):
        return ans
    try:
        g = full13_geometry(blurred, int(r['threshold']))
        if g['predicted_teeth'] != int(r['predicted']):
            ans['error'] = 'FFT mismatch between scanning and geometric evaluator'
            return ans
        caution = int(geometry_caution(g))
        ans['geometry_caution'] = caution
        if not caution:
            ans['decision'] = 'ACCEPT'
            ans['prediction'] = int(r['predicted'])
    except (cv2.error, ValueError, TypeError, IndexError, FloatingPointError) as exc:
        ans['error'] = type(exc).__name__ + ': ' + str(exc)
    return ans


def coarse_seed_order(coarse):
    """Label-free ranking based on spectral quality; deterministic tie order."""
    entries = [(t, v) for t, v in coarse.items()
               if v.get('count') is not None and v.get('ratio') is not None
               and np.isfinite(float(v['ratio']))]
    entries.sort(key=lambda p: (-float(p[1]['ratio']), p[0]))
    return [t for t, _ in entries]


def calculate(blurred, method, max_seeds=2):
    start = time.perf_counter()
    cache = {}
    seeds_used = []
    refined = 0
    error = ''
    try:
        coarse = {th: attempt(blurred, th) for th in THRESHOLDS_7}
        cache.update(coarse)
        result = get_assessment(blurred, cache)
        if method == 'Full13':
            for th in THRESHOLDS_13:
                if th not in cache:
                    cache[th] = attempt(blurred, th)
            result = get_assessment(blurred, cache)
            refined = 1
        elif method == 'LocalRefine':
            if result['decision'] != 'ACCEPT':
                for seed in coarse_seed_order(coarse):
                    additions = [th for th in (seed - 5, seed + 5)
                                 if 30 <= th <= 90 and th not in cache]
                    if not additions:
                        continue
                    seeds_used.append(seed)
                    for th in additions:
                        cache[th] = attempt(blurred, th)
                    refined = 1
                    result = get_assessment(blurred, cache)
                    if result['decision'] == 'ACCEPT' or len(seeds_used) >= max_seeds:
                        break
        elif method != 'FastBand7':
            raise ValueError('Unknown method ' + method)
        error = result.get('error', '')
    except (cv2.error, ValueError, TypeError, IndexError, FloatingPointError) as exc:
        result = dict(decision='REJECT', prediction='', selected_threshold='',
                      stable_run='', peak_ratio='', geometry_caution='')
        error = type(exc).__name__ + ': ' + str(exc)
    result.update(coarse_seed_thresholds=';'.join(str(x) for x in seeds_used),
                  tested_thresholds=';'.join(str(x) for x in sorted(cache)),
                  threshold_trials=len(cache), refined=refined,
                  elapsed_ms=round((time.perf_counter() - start)*1000, 3),
                  error=error)
    return result


def validate_baseline(rows):
    if not rows:
        raise ValueError('Empty baseline file')
    required = {'file', 'method', 'reference_teeth', 'model', 'rejected',
                'accepted_correct', 'accepted_wrong'}
    if not required.issubset(rows[0]):
        raise ValueError('Baseline is missing columns: ' + ', '.join(sorted(required - set(rows[0]))))
    original = [x for x in rows if x['method'] == 'Joint2']
    if not original:
        raise ValueError('Baseline has no Joint2 rows')
    if len(set(x['file'] for x in original)) != len(original):
        raise ValueError('Duplicate Joint2 image filenames')
    valid = []
    for x in original:
        if x['rejected'] not in ('0', '1') or x['accepted_correct'] not in ('0', '1') or x['accepted_wrong'] not in ('0', '1'):
            raise ValueError('Unexpected Joint2 decision flags for ' + x['file'])
        if int(x['rejected']) + int(x['accepted_correct']) + int(x['accepted_wrong']) != 1:
            raise ValueError('Inconsistent decision flags for ' + x['file'])
        try:
            int(x['reference_teeth'])
        except ValueError:
            raise ValueError('Missing reference label for ' + x['file'])
        valid.append(x)
    return valid


def percentile(values, q):
    return round(float(np.percentile(values, q)), 3) if values else ''


def main():
    parser = argparse.ArgumentParser(description='Local threshold refinement vs Fast7 and Full13 on previous rejections')
    parser.add_argument('--input', required=True, type=Path, help='Original image root')
    parser.add_argument('--baseline', required=True, type=Path, help='Joint2 baseline recovery_details.csv')
    parser.add_argument('--output', default=Path('recovery_local'), type=Path)
    parser.add_argument('--repeats', type=int, default=3, help='Alternated repeated timing trials')
    parser.add_argument('--max-seeds', type=int, default=2, choices=(1, 2),
                        help='How many coarse candidate neighborhoods to inspect (fixed before evaluation)')
    parser.add_argument('--limit', type=int, default=0, help='Smoke test only: max rejected images')
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error('Image directory not found: ' + str(args.input))
    if not args.baseline.is_file():
        parser.error('Baseline CSV not found: ' + str(args.baseline))
    if args.repeats < 1 or args.limit < 0:
        parser.error('repeats must be >=1 and limit must be >=0')
    try:
        joint2 = validate_baseline(read_csv(args.baseline))
    except ValueError as e:
        parser.error(str(e))
    rejected = [x for x in joint2 if x['rejected'] == '1']
    if args.limit:
        rejected = rejected[:args.limit]
    if not rejected:
        parser.error('No Joint2 rejected images in baseline CSV')
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    methods = ('FastBand7', 'LocalRefine', 'Full13')
    for i, orig in enumerate(rejected, 1):
        image_path = args.input / orig['file']
        if not image_path.is_file():
            parser.error('Missing image: ' + str(image_path))
        gray = load_gray(image_path)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        trials = {m: [] for m in methods}
        for repeat in range(args.repeats):
            order = methods[(i + repeat) % 3:] + methods[:(i + repeat) % 3]
            for method in order:
                result = calculate(blurred, method, max_seeds=args.max_seeds)
                trials[method].append(result)
        label = int(orig['reference_teeth'])
        for method in methods:
            arr = trials[method]
            # The predictions and threshold samples must not change with timing order.
            signature = lambda z: (z['decision'], str(z['prediction']),
                                   str(z['selected_threshold']), z['tested_thresholds'])
            if len({signature(z) for z in arr}) != 1:
                parser.error('Non-repeatable output for ' + orig['file'] + ' / ' + method)
            out = arr[0].copy()
            out['elapsed_ms'] = round(float(np.median([x['elapsed_ms'] for x in arr])), 3)
            pred = out['prediction']
            out.update(file=orig['file'], model=orig['model'], reference_teeth=label,
                       method=method, correct_accept=int(pred != '' and int(pred) == label),
                       wrong_accept=int(pred != '' and int(pred) != label),
                       rejected=int(pred == ''))
            rows.append(out)
        labels = {r['method']: str(r['prediction'] or 'REJECT') for r in rows[-3:]}
        print('[{}/{}] {}  {}'.format(i, len(rejected), orig['file'], labels), flush=True)
    write_csv(args.output / 'local_refine_details.csv', rows, COLUMNS)
    base_good = sum(int(x['accepted_correct']) for x in joint2)
    base_bad = sum(int(x['accepted_wrong']) for x in joint2)
    base_rejected = sum(int(x['rejected']) for x in joint2)
    summary = []
    for method in methods:
        subset = [x for x in rows if x['method'] == method]
        recovered = sum(x['correct_accept'] for x in subset)
        wrong = sum(x['wrong_accept'] for x in subset)
        left = sum(x['rejected'] for x in subset)
        timings = [float(x['elapsed_ms']) for x in subset]
        trials = [int(x['threshold_trials']) for x in subset]
        summary.append(dict(method=method, baseline_images=len(joint2),
                            evaluated_rejections=len(subset),
                            baseline_correct_accept=base_good, baseline_wrong_accept=base_bad,
                            correct_recovered=recovered, wrong_accepted_on_recovery=wrong,
                            still_rejected=left,
                            total_correct_accepted=base_good + recovered,
                            total_wrong_accepted=base_bad + wrong,
                            total_rejected=base_rejected - len(subset) + left,
                            recovery_stage_mean_ms=round(float(np.mean(timings)), 3),
                            recovery_stage_median_ms=round(float(np.median(timings)), 3),
                            recovery_stage_p90_ms=percentile(timings, 90),
                            mean_threshold_trials=round(float(np.mean(trials)), 2),
                            maximum_threshold_trials=max(trials),
                            refined_images=sum(int(x['refined']) for x in subset),
                            processing_errors=sum(bool(x['error']) for x in subset)))
    write_csv(args.output / 'local_refine_summary.csv', summary, list(summary[0]))
    by_name = {(r['file'], r['method']): r for r in rows}
    differences = []
    for source in rejected:
        a = by_name[(source['file'], 'LocalRefine')]
        b = by_name[(source['file'], 'Full13')]
        if a['prediction'] != b['prediction']:
            differences.append(dict(file=source['file'], model=source['model'],
                                    reference_teeth=source['reference_teeth'],
                                    local_prediction=a['prediction'],
                                    full13_prediction=b['prediction'],
                                    local_trials=a['threshold_trials'],
                                    local_seeds=a['coarse_seed_thresholds']))
    write_csv(args.output / 'local_refine_differences.csv', differences,
              ['file', 'model', 'reference_teeth', 'local_prediction',
               'full13_prediction', 'local_trials', 'local_seeds'])
    print('\nCOMPARISON (development data, previously rejected images):')
    for x in summary:
        print('{method:11} recovered={correct_recovered} wrong={wrong_accepted_on_recovery} '
              'still_rejected={still_rejected} stage_ms={recovery_stage_mean_ms} '
              'mean_thresholds={mean_threshold_trials}'.format(**x))
    if any(x['processing_errors'] for x in summary):
        print('WARNING: processing errors found; inspect local_refine_details.csv.')
    print('Differences vs Full13:', len(differences))
    if args.limit:
        print('WARNING: --limit used; total counts reflect partial recovery only.')
    print('NOTE: labels are never used in selection, only in scoring; these images were used in development.')
    print('Times cover recovery stage only; input loading and stages 1-2 excluded.')
    print('Output:', args.output.resolve())


if __name__ == '__main__':
    main()
