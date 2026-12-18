# -*- coding: utf-8 -*-
"""Synthetic stress evaluation of gear polar-contour tooth counting.

Place beside gear_batch_validate.py and gear_polar_pilot.py.
Does not modify images, existing measurement code, or control any robot.

Example:
    python gear_stress48_validate.py --input dataset --output stress48_results
    python gear_stress48_validate.py --input dataset --output stress_test --limit 8

References are determined from exact B/C/D/E directory names or an optional
file,label CSV. They are used exclusively AFTER predictions are obtained.
Synthetic conditions from an original are correlated, not new independent images.
"""
import argparse
import csv
import time
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_batch_validate import infer_label, load_labels, attempt, stable_select

METHODS = ('Fixed50', 'Fixed55', 'StableBand')
CONDITIONS = ('original', 'brightness_0.70', 'brightness_0.85',
              'brightness_1.15', 'brightness_1.30',
              'blur_11x11', 'gaussian_noise_sigma8')
DETAIL_COLS = ('file', 'class', 'reference_teeth', 'condition', 'method',
               'predicted_teeth', 'correct', 'chosen_threshold', 'stable_run',
               'peak_ratio', 'seconds', 'error')


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as fh:
        wr = csv.DictWriter(fh, fieldnames=columns)
        wr.writeheader()
        wr.writerows(rows)


def variants(gray, seed):
    yield 'original', gray
    source = gray.astype(np.float32)
    for alpha in (0.70, 0.85, 1.15, 1.30):
        yield f'brightness_{alpha:.2f}', np.clip(source * alpha, 0, 255).astype(np.uint8)
    yield 'blur_11x11', cv2.GaussianBlur(gray, (11, 11), 0)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 8.0, size=gray.shape).astype(np.float32)
    yield 'gaussian_noise_sigma8', np.clip(source + noise, 0, 255).astype(np.uint8)


def predict_methods(gray, thresholds):
    tic = time.perf_counter()
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    blur_time = time.perf_counter() - tic

    predictions = {}
    for label, threshold in (('Fixed50', 50), ('Fixed55', 55)):
        r = attempt(blurred, threshold)
        predictions[label] = (r['count'], threshold, '', r['ratio'],
                              r['seconds'] + blur_time, r['error'])

    tic = time.perf_counter()
    scan = [attempt(blurred, t) for t in thresholds]
    elapsed = time.perf_counter() - tic + blur_time
    count, selected_t, stable_run, ratio, error = stable_select(scan, thresholds)
    predictions['StableBand'] = (count, selected_t, stable_run, ratio, elapsed, error)
    return predictions


def main():
    parser = argparse.ArgumentParser(description='48-image grouped synthetic stress validation')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('stress48_results'))
    parser.add_argument('--labels', type=Path, default=None, help='Optional CSV: file,label')
    parser.add_argument('--limit', type=int, default=0, help='0 means all images')
    parser.add_argument('--start', type=int, default=30)
    parser.add_argument('--stop', type=int, default=90)
    parser.add_argument('--step', type=int, default=5)
    args = parser.parse_args()
    if args.limit < 0 or args.step <= 0 or args.start >= args.stop:
        parser.error('Invalid limit or threshold range')
    if not (args.start <= 50 <= args.stop and args.start <= 55 <= args.stop):
        parser.error('Threshold range must contain fixed thresholds 50 and 55')
    thresholds = list(range(args.start, args.stop + 1, args.step))

    paths = ([args.input] if args.input.is_file() else sorted(
        x for x in args.input.rglob('*') if x.is_file() and x.suffix.lower() in EXTENSIONS))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error('No supported image files')
    args.output.mkdir(exist_ok=True, parents=True)
    labels = load_labels(args.labels)

    details = []
    unknown = 0
    for i, path in enumerate(paths, 1):
        rel = path.name if args.input.is_file() else path.relative_to(args.input).as_posix()
        cls, gt, label_source = infer_label(path, args.input, labels)
        if gt is None:
            unknown += 1
        gray = load_gray(path)
        seed = (20261116 + zlib.crc32(rel.encode('utf-8'))) % (2 ** 32)
        print(f'[{i:2d}/{len(paths)}] {rel}  GT={cls or "?"}', flush=True)
        for condition, img in variants(gray, seed):
            prediction = predict_methods(img, thresholds)
            summary_line = []
            for method in METHODS:
                count, t, stable_run, ratio, seconds, error = prediction[method]
                details.append({
                    'file': rel, 'class': cls, 'reference_teeth': gt if gt is not None else '',
                    'condition': condition, 'method': method,
                    'predicted_teeth': count if count is not None else '',
                    'correct': int(count == gt) if gt is not None else '',
                    'chosen_threshold': t if t is not None else '',
                    'stable_run': stable_run,
                    'peak_ratio': round(float(ratio), 3) if ratio is not None else '',
                    'seconds': round(float(seconds), 5), 'error': error})
                summary_line.append(f'{method}={count if count is not None else "FAIL"}')
            print(f'    {condition:23s} ' + ' '.join(summary_line), flush=True)
    write_csv(args.output / 'stress_details.csv', DETAIL_COLS, details)

    summary = []
    class_summary = []
    for method in METHODS:
        for condition in CONDITIONS:
            rows = [r for r in details if r['method'] == method and r['condition'] == condition
                    and r['correct'] != '']
            n, hit = len(rows), sum(int(r['correct']) for r in rows)
            summary.append({'method': method, 'condition': condition, 'images': n,
                            'correct': hit, 'accuracy_percent': round(100 * hit / n, 2) if n else '',
                            'average_seconds': round(float(np.mean([r['seconds'] for r in rows])), 5) if n else ''})
        for cls in ('B','C','D','E'):
            rows = [r for r in details if r['method'] == method and r['class'] == cls
                    and r['condition'] != 'original' and r['correct'] != '']
            n, hit = len(rows), sum(int(r['correct']) for r in rows)
            class_summary.append({'method': method, 'class': cls, 'perturbed_cases': n,
                                  'correct': hit,
                                  'accuracy_percent': round(100 * hit / n, 2) if n else ''})
    write_csv(args.output / 'stress_by_condition.csv',
              ('method', 'condition', 'images', 'correct', 'accuracy_percent', 'average_seconds'), summary)
    write_csv(args.output / 'stress_by_class.csv',
              ('method', 'class', 'perturbed_cases', 'correct', 'accuracy_percent'), class_summary)

    image_rows = []
    for file in dict.fromkeys(r['file'] for r in details):
        for method in METHODS:
            rows = [r for r in details if r['file'] == file and r['method'] == method
                    and r['condition'] != 'original' and r['correct'] != '']
            image_rows.append({'file': file, 'method': method,
                               'perturbations': len(rows),
                               'correct_perturbations': sum(int(r['correct']) for r in rows)})
    write_csv(args.output / 'robustness_by_original.csv',
              ('file','method','perturbations','correct_perturbations'), image_rows)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10,5))
        idx = np.arange(len(CONDITIONS))
        for method in METHODS:
            values = [next(r['accuracy_percent'] for r in summary
                           if r['method'] == method and r['condition'] == cond)
                      for cond in CONDITIONS]
            ax.plot(idx, values, marker='o', label=method)
        ax.set_xticks(idx, CONDITIONS, rotation=25, ha='right')
        ax.set_ylim(-3, 103)
        ax.set_ylabel('Correct tooth-count prediction (%)')
        ax.set_xlabel('Image condition')
        ax.set_title('Synthetic robustness, grouped by original images')
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(args.output / 'stress_comparison.png', dpi=160)
        plt.close(fig)
    except ImportError:
        print('matplotlib not installed; CSV outputs are still available')

    print('\nSUMMARY: same originals under synthetic conditions; not independent samples')
    for m in METHODS:
        original = next(r for r in summary if r['method'] == m and r['condition'] == 'original')
        changed = [r for r in details if r['method'] == m and r['condition'] != 'original'
                   and r['correct'] != '']
        print(f'{m:10s} original {original["correct"]}/{original["images"]}; '
              f'synthetic {sum(int(r["correct"]) for r in changed)}/{len(changed)}', flush=True)
    if unknown:
        print(f'WARNING: {unknown} images without reliable labels; use --labels file.csv if needed')
    print('Results saved to:', args.output.resolve())


if __name__ == '__main__':
    main()
