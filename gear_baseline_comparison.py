# -*- coding: utf-8 -*-
"""Compare fixed and adaptive stable-band methods with auto-threshold baselines.

Inputs:
  1. Original external photos in A1/A2/B1/B2/C1/C2 directories.
  2. external_details.csv from gear_external_batch_validate.py (162 photos x 4 methods).

The old results are reused unchanged. The new baselines are calculated with
identical polar contour + FFT postprocessing and no use of ground truth in any
threshold selection. All images are retained, including failures.

Examples:
 python gear_baseline_comparison.py --input dataset_external --existing external_results/external_details.csv --output comparison162
 python gear_baseline_comparison.py --input dataset_external --existing external_results/external_details.csv --output comparison162 --limit 6

Dependencies in same directory:
  gear_polar_pilot.py, gear_batch_validate.py, gear_external_batch_validate.py,
  gear_adaptive_speed_compare.py, gear_stress48_validate.py

The historical timing values came from a separate run and should be treated as
indicative, not rigorously controlled head-to-head timing benchmarks.
"""
import argparse
import csv
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_batch_validate import attempt

OLD_METHODS = ['Fixed50', 'Fixed55', 'Full13', 'Adaptive7to13']
NEW_METHODS = ['OtsuGlobal', 'TriangleGlobal', 'BackgroundMAD']
ALL_METHODS = OLD_METHODS + NEW_METHODS
NORMAL_LABEL = '\u6b63\u5e38'
NONE_LABEL = '\u65e0'
FIELDS = ['file', 'specimen', 'model', 'reference_teeth', 'lighting',
          'disturbance', 'subset', 'method', 'predicted_teeth', 'correct',
          'threshold', 'peak_ratio', 'elapsed_ms', 'error']


def read_csv(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(path, cols, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def subset(row):
    return 'routine' if row['lighting'] == NORMAL_LABEL and row['disturbance'] == NONE_LABEL else 'challenging'


def auto_threshold(blurred, method):
    if method == 'OtsuGlobal':
        t, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return int(round(t))
    if method == 'TriangleGlobal':
        t, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)
        return int(round(t))
    if method == 'BackgroundMAD':
        # Background measured from a fixed-width image border (no GT or label).
        # Median + 4 robust sigmas is a prespecified heuristic, not learned on the test set.
        h, w = blurred.shape
        dy, dx = max(1, h // 20), max(1, w // 20)
        border = np.concatenate((blurred[:dy].ravel(), blurred[-dy:].ravel(),
                                 blurred[:, :dx].ravel(), blurred[:, -dx:].ravel()))
        median = float(np.median(border))
        mad = float(np.median(np.abs(border.astype(np.float32) - median)))
        return int(np.clip(round(median + 4.0 * 1.4826 * mad), 0, 254))
    raise ValueError('Unknown method: ' + method)


def summarise(rows, groups):
    output = []
    for group_field in groups:
        names = sorted({r[group_field] for r in rows})
        for group in names:
            for method in ALL_METHODS:
                selected = [r for r in rows if r[group_field] == group and r['method'] == method]
                if not selected:
                    continue
                count = len(selected)
                correct = sum(int(r['correct']) for r in selected)
                times = [float(r['elapsed_ms']) for r in selected if r['elapsed_ms'] != '']
                output.append({'group_by': group_field, 'group': group,
                               'method': method, 'n_images': count,
                               'n_correct': correct,
                               'accuracy_pct': round(100.0 * correct / count, 2),
                               'mean_elapsed_ms': round(statistics.mean(times), 3) if times else '',
                               'n_failed': count - correct})
    return output


def make_plot(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = ALL_METHODS
    categories = ['routine', 'challenging', 'all']
    src = {(r['group'], r['method']): r for r in rows if r['group_by'] == 'subset'}
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(len(categories), dtype=float)
    width = 0.11
    for j, method in enumerate(methods):
        values = [float(src[(k, method)]['accuracy_pct']) if (k, method) in src else float('nan') for k in categories]
        ax.bar(x + (j-3)*width, values, width=width, label=method)
    ax.set_xticks(x, ['Routine: normal + no glare', 'Challenging conditions', 'All photos'])
    ax.set_ylim(0, 105)
    ax.set_ylabel('Correct tooth-count predictions (%)')
    ax.set_title('Cross-session original photographs (no synthetic perturbations)')
    ax.grid(axis='y', alpha=0.2)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.27), ncol=4, frameon=False)
    fig.subplots_adjust(bottom=0.27, left=0.08, right=0.98, top=0.91)
    fig.savefig(output / 'baseline_comparison.png', dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Additional automatic-threshold baselines for external real images')
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--existing', required=True, type=Path,
                    help='Prior original-photo external_details.csv containing 4 methods')
    ap.add_argument('--output', default=Path('baseline_comparison'), type=Path)
    ap.add_argument('--limit', default=0, type=int, help='Optional dry-run subset; omit for full evaluation')
    args = ap.parse_args()
    if not args.input.is_dir():
        ap.error('Image directory not found: ' + str(args.input))
    if not args.existing.is_file():
        ap.error('Existing results CSV not found: ' + str(args.existing))
    if args.limit < 0:
        ap.error('--limit must be non-negative')
    files = sorted(p for p in args.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        ap.error('No photos found')
    if args.limit:
        files = files[:args.limit]
    old = read_csv(args.existing)
    required = {'file', 'method', 'specimen', 'model', 'reference_teeth',
                'lighting', 'disturbance', 'predicted_teeth', 'correct', 'elapsed_ms'}
    if not old or not required.issubset(old[0]):
        ap.error('Existing CSV is missing columns required from gear_external_batch_validate.py')
    by_key = {}
    for r in old:
        key = (r['file'], r['method'])
        if key in by_key:
            ap.error('Duplicate existing result: ' + str(key))
        by_key[key] = r
    output_rows = []
    baseline_rows = []
    for i, path in enumerate(files, start=1):
        rel = path.relative_to(args.input).as_posix()
        historical = []
        for method in OLD_METHODS:
            key = (rel, method)
            if key not in by_key:
                ap.error(f'Existing data does not include {rel} with {method}')
            r = by_key[key]
            if r['correct'] not in ('0', '1'):
                ap.error('Unscored reference: ' + rel)
            historical.append(r)
            item = {k: r.get(k, '') for k in FIELDS}
            item['subset'] = subset(r)
            output_rows.append(item)
        gt = int(historical[0]['reference_teeth'])
        for r in historical[1:]:
            if int(r['reference_teeth']) != gt:
                ap.error('Inconsistent ground truth labels for ' + rel)
        try:
            gray = load_gray(path)
            tic = time.perf_counter()
            blurred = cv2.GaussianBlur(gray, (9, 9), 0)
            blur_ms = (time.perf_counter() - tic) * 1000
            for method in NEW_METHODS:
                start = time.perf_counter()
                try:
                    thresh = auto_threshold(blurred, method)
                    r = attempt(blurred, thresh)
                    elapsed = (time.perf_counter() - start) * 1000 + blur_ms
                    pred = r['count']
                    ratio = r['ratio']
                    error = r['error']
                except Exception as ex:
                    thresh = None
                    pred = None
                    ratio = None
                    elapsed = (time.perf_counter() - start) * 1000 + blur_ms
                    error = type(ex).__name__ + ': ' + str(ex)
                item = {'file': rel, 'specimen': historical[0]['specimen'],
                        'model': historical[0]['model'], 'reference_teeth': gt,
                        'lighting': historical[0]['lighting'],
                        'disturbance': historical[0]['disturbance'],
                        'subset': subset(historical[0]), 'method': method,
                        'predicted_teeth': '' if pred is None else pred,
                        'correct': int(pred == gt),
                        'threshold': '' if thresh is None else thresh,
                        'peak_ratio': '' if ratio is None else round(float(ratio), 4),
                        'elapsed_ms': round(elapsed, 3), 'error': error}
                baseline_rows.append(item)
                output_rows.append(item)
        except Exception as ex:
            ap.error(f'Cannot process image {rel}: {type(ex).__name__}: {ex}')
        print(f'[{i}/{len(files)}] {rel}: ' + ' '.join(
              f"{m}={next(r['predicted_teeth'] for r in baseline_rows[::-1] if r['file']==rel and r['method']==m)}"
              for m in NEW_METHODS), flush=True)

    # Every method must have one scored row per image, without silent omissions.
    counts = Counter(r['method'] for r in output_rows)
    assert all(counts[m] == len(files) for m in ALL_METHODS), counts
    for r in output_rows:
        r['all'] = 'all'
    groups = summarise(output_rows, ['subset', 'all', 'model', 'lighting', 'disturbance'])
    # Make an inclusive all-group in the same subset for charting and compact table.
    all_subset_rows = []
    for method in ALL_METHODS:
        rr = [r for r in output_rows if r['method'] == method]
        all_subset_rows.append({'group_by': 'subset', 'group': 'all', 'method': method,
                                'n_images': len(rr), 'n_correct': sum(int(r['correct']) for r in rr),
                                'accuracy_pct': round(sum(int(r['correct']) for r in rr)*100/len(rr),2),
                                'mean_elapsed_ms': round(statistics.mean(float(r['elapsed_ms']) for r in rr),3),
                                'n_failed': len(rr) - sum(int(r['correct']) for r in rr)})
    groups.extend(all_subset_rows)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output/'baseline_details.csv', FIELDS, baseline_rows)
    save_csv(output/'combined_details.csv', FIELDS, output_rows)
    cols = ['group_by','group','method','n_images','n_correct','accuracy_pct','mean_elapsed_ms','n_failed']
    save_csv(output/'baseline_summary.csv', cols, [r for r in groups if r['group_by']=='subset'])
    save_csv(output/'baseline_by_lighting.csv', cols, [r for r in groups if r['group_by']=='lighting'])
    save_csv(output/'baseline_by_model.csv', cols, [r for r in groups if r['group_by']=='model'])
    make_plot(groups, output)
    print('\nSUMMARY for this run:')
    for method in ALL_METHODS:
        values = {r['group']: r for r in groups if r['group_by']=='subset' and r['method']==method}
        print(f'{method:17s} routine={values.get("routine",{}).get("n_correct",0)}/{values.get("routine",{}).get("n_images",0)} '
              f'challenging={values.get("challenging",{}).get("n_correct",0)}/{values.get("challenging",{}).get("n_images",0)} '
              f'all={values["all"]["n_correct"]}/{values["all"]["n_images"]} '
              f'avg={values["all"]["mean_elapsed_ms"]} ms')
    print('Timing warning: four historical methods were evaluated in an earlier run.')
    print('Threshold-baseline parameters are fixed and not selected using this test batch.')
    if args.limit:
        print('This is a limited software check; do not report as the full-batch evaluation.')
    print('Saved to:', output.resolve())


if __name__ == '__main__':
    main()
