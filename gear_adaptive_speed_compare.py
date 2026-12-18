# -*- coding: utf-8 -*-
"""Two-stage polar tooth-count scan: FastBand7 + conditional refinement.

This is a DEVELOPMENT candidate, not an independently validated method.
Default peak_ratio cutoff 3.0 was chosen after inspecting prior development
results. Do not report same-image results as an independent test.

Examples:
  python gear_adaptive_speed_compare.py --input dataset --output adaptive48
  python gear_adaptive_speed_compare.py --input dataset --output adaptive48_stress --stress

Never modifies input images, existing measurement programs or robot controllers.
Requires gear_polar_pilot.py, gear_batch_validate.py, and
gear_stress48_validate.py in the same directory.
"""
import argparse
import csv
import time
import zlib
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_batch_validate import attempt, stable_select, infer_label, load_labels
from gear_stress48_validate import variants

THRESHOLDS_13 = list(range(30, 91, 5))
THRESHOLDS_7 = list(range(30, 91, 10))
THRESHOLDS_EXTRA = [x for x in THRESHOLDS_13 if x not in THRESHOLDS_7]


def write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def selected(scan, thresholds):
    count, th, run, ratio, error = stable_select(scan, thresholds)
    return {'predicted': count, 'threshold': th, 'stable_run': run,
            'peak_ratio': ratio, 'error': error}


def run_full(blurred):
    tic = time.perf_counter()
    scan = [attempt(blurred, t) for t in THRESHOLDS_13]
    res = selected(scan, THRESHOLDS_13)
    res.update(elapsed_ms=(time.perf_counter() - tic) * 1000,
               refined=0, threshold_trials=13)
    return res


def run_adaptive(blurred, cutoff):
    tic = time.perf_counter()
    coarse_scan = {t: attempt(blurred, t) for t in THRESHOLDS_7}
    res = selected([coarse_scan[t] for t in THRESHOLDS_7], THRESHOLDS_7)
    # Selected peak ratio is a diagnostic, not a calibrated probability.
    refine = (res['predicted'] is None or res['peak_ratio'] is None or
              float(res['peak_ratio']) < cutoff)
    if refine:
        for t in THRESHOLDS_EXTRA:
            coarse_scan[t] = attempt(blurred, t)
        res = selected([coarse_scan[t] for t in THRESHOLDS_13], THRESHOLDS_13)
    res.update(elapsed_ms=(time.perf_counter() - tic) * 1000,
               refined=int(refine), threshold_trials=13 if refine else 7)
    return res


def main():
    ap = argparse.ArgumentParser(description='Conditional refinement of stable-band tooth counting')
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=Path('adaptive_results'))
    ap.add_argument('--labels', type=Path, default=None)
    ap.add_argument('--stress', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ratio-cutoff', type=float, default=3.0)
    args = ap.parse_args()
    if args.limit < 0 or args.ratio_cutoff <= 0:
        ap.error('--limit must be >=0 and --ratio-cutoff must be >0')
    files = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit:
        files = files[:args.limit]
    if not files:
        ap.error('No matching image files')
    args.output.mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.labels)
    rows = []
    differences = []
    for i, path in enumerate(files, 1):
        rel = path.name if args.input.is_file() else path.relative_to(args.input).as_posix()
        model, truth, _ = infer_label(path, args.input, labels)
        gray = load_gray(path)
        seed = (20261116 + zlib.crc32(rel.encode('utf-8'))) % (2 ** 32)
        conditions = variants(gray, seed) if args.stress else [('original', gray)]
        for condition, image in conditions:
            tic = time.perf_counter()
            blurred = cv2.GaussianBlur(image, (9, 9), 0)
            blur_ms = (time.perf_counter() - tic) * 1000
            # Alternate order to reduce systematic first-run measurement bias.
            order = ('Full13', 'Adaptive7to13') if i % 2 else ('Adaptive7to13', 'Full13')
            results = {}
            for method in order:
                r = run_full(blurred) if method == 'Full13' else run_adaptive(blurred, args.ratio_cutoff)
                results[method] = r
                rows.append({
                    'file': rel, 'class': model, 'condition': condition,
                    'method': method, 'reference_teeth': truth if truth is not None else '',
                    'predicted_teeth': r['predicted'] if r['predicted'] is not None else '',
                    'correct': int(r['predicted'] == truth) if truth is not None else '',
                    'threshold': r['threshold'] if r['threshold'] is not None else '',
                    'stable_run': r['stable_run'],
                    'peak_ratio': round(r['peak_ratio'], 3) if r['peak_ratio'] is not None else '',
                    'refined': r['refined'], 'threshold_trials': r['threshold_trials'],
                    'elapsed_ms': round(r['elapsed_ms'] + blur_ms, 3),
                    'error': r['error'],
                })
            if results['Full13']['predicted'] != results['Adaptive7to13']['predicted']:
                differences.append({
                    'file': rel, 'class': model, 'condition': condition,
                    'reference_teeth': truth if truth is not None else '',
                    'Full13': results['Full13']['predicted'],
                    'Adaptive7to13': results['Adaptive7to13']['predicted'],
                })
        print(f'[{i}/{len(files)}] {rel}', flush=True)
    write_csv(args.output / 'adaptive_details.csv',
              ['file', 'class', 'condition', 'method', 'reference_teeth', 'predicted_teeth',
               'correct', 'threshold', 'stable_run', 'peak_ratio', 'refined',
               'threshold_trials', 'elapsed_ms', 'error'], rows)
    write_csv(args.output / 'adaptive_differences.csv',
              ['file', 'class', 'condition', 'reference_teeth', 'Full13', 'Adaptive7to13'], differences)
    summary = []
    for method in ('Full13', 'Adaptive7to13'):
        for group in ('original', 'synthetic', 'all'):
            subset = [r for r in rows if r['method'] == method and (
                group == 'all' or (r['condition'] == 'original' if group == 'original'
                                   else r['condition'] != 'original'))]
            scored = [r for r in subset if r['correct'] != '']
            n = len(scored)
            correct = sum(int(r['correct']) for r in scored)
            summary.append({
                'method': method, 'group': group, 'n_conditions': len(subset),
                'n_scored': n, 'correct': correct,
                'accuracy_pct': round(100 * correct / n, 2) if n else '',
                'avg_elapsed_ms': round(float(np.mean([r['elapsed_ms'] for r in subset])), 3) if subset else '',
                'refined_cases': sum(int(r['refined']) for r in subset),
                'mean_threshold_trials': round(float(np.mean([r['threshold_trials'] for r in subset])), 3) if subset else '',
            })
    write_csv(args.output / 'adaptive_summary.csv',
              ['method', 'group', 'n_conditions', 'n_scored', 'correct',
               'accuracy_pct', 'avg_elapsed_ms', 'refined_cases', 'mean_threshold_trials'], summary)
    print('\nSUMMARY:')
    for r in summary:
        if r['group'] in ('original', 'synthetic'):
            print(f"{r['method']:13s} {r['group']:9s}: "
                  f"{r['correct']}/{r['n_scored']} correct; "
                  f"{r['avg_elapsed_ms']} ms; refined {r['refined_cases']}/{r['n_conditions']}")
    print('Different predictions:', len(differences))
    print('WARNING: ratio-cutoff is a pilot setting chosen after viewing development data.')
    print('Files saved to:', args.output.resolve())


if __name__ == '__main__':
    main()
