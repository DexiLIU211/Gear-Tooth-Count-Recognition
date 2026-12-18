# -*- coding: utf-8 -*-
"""Recompute the four quality-gate ablations on the SAME 60 A-E source images.

PyCharm script parameters:
    --input dataset --output gate_ablation420_results --stress --expect 420

The six lighting variants are reproduced by the *existing* variants() used
for the full Joint2 / Full13 / LocalRefine experiment. The images are read-only.
The ground-truth tooth count is used only to score decisions, never to accept.

Required existing modules, in the same sci2 directory:
    gear_polar_pilot.py
    gear_gate_unified_timing.py
    gear_geometry_incremental_test.py
    gear_geometry_consistency_pilot.py
    and those modules' existing dependencies.

Outputs:
    ablation_table_sim420.csv       - four Sim420 rows for paper table
    ablation_summary.csv            - all / by-gear / by-condition totals
    ablation_details.csv            - 420 x 4 method decisions
    risk_coverage.csv               - spectral cutoff sweep for Fig. 16
    run_info.json                   - configuration and test counts

This script does not require or contact RobotStudio/RWS, and does not
recalculate Joint3Local; it isolates the gate ablations of Joint2.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_gate_unified_timing import read_gt
from gear_geometry_incremental_test import variants
from gear_geometry_consistency_pilot import analyze, geometry_caution

METHODS = ('TriangleDirect', 'SpectralOnly', 'GeometryOnly', 'SpectralPlusGeometry')
DEFAULT_CUTOFFS = (1.3, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 4.0)
SUMMARY_FIELDS = (
    'dataset', 'subset', 'method', 'ratio_cutoff', 'n', 'accepted_correct',
    'accepted_wrong', 'rejected', 'coverage_pct', 'correct_acceptance_pct',
    'wrong_acceptance_pct', 'accuracy_among_accepted_pct',
)
DETAIL_FIELDS = (
    'dataset', 'file', 'condition', 'model', 'reference_teeth', 'method',
    'decision', 'predicted_teeth', 'accepted_correct', 'accepted_wrong', 'rejected',
    'triangle_count', 'triangle_ratio', 'triangle_geom_caution',
    'background_count', 'background_ratio', 'background_geom_caution',
    'error',
)


def save_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        out = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        out.writeheader()
        out.writerows(rows)


def feature_ok(rec, method, cutoff):
    if rec['predicted_teeth'] == '':
        return False
    if method == 'TriangleDirect':
        return True
    if method in ('GeometryOnly', 'SpectralPlusGeometry') and geometry_caution(rec):
        return False
    if method in ('SpectralOnly', 'SpectralPlusGeometry'):
        ratio = rec.get('peak_ratio', '')
        if ratio == '' or float(ratio) < cutoff:
            return False
    return True


def choose(tri, background, method, cutoff):
    """Triangle first, BackgroundMAD if needed; no ground-truth input."""
    if feature_ok(tri, method, cutoff):
        return 'ACCEPT_TRIANGLE', int(tri['predicted_teeth'])
    if method != 'TriangleDirect' and feature_ok(background, method, cutoff):
        return 'ACCEPT_MAD', int(background['predicted_teeth'])
    return 'REJECT', None


def pct(num, den):
    return round(100.0 * num / den, 2) if den else ''


def aggregate(rows, method, subset, cutoff=2.0, dataset='Sim420'):
    block = [r for r in rows if r['method'] == method and
             (subset == 'all' or subset == r['condition'] or
              subset == r['model'] or
              (subset == 'synthetic' and r['condition'] != 'original'))]
    n = len(block)
    correct = sum(int(r['accepted_correct']) for r in block)
    wrong = sum(int(r['accepted_wrong']) for r in block)
    reject = sum(int(r['rejected']) for r in block)
    if n != correct + wrong + reject:
        raise RuntimeError('Count mismatch for %s / %s' % (method, subset))
    return dict(dataset=dataset, subset=subset, method=method, ratio_cutoff=cutoff,
                n=n, accepted_correct=correct, accepted_wrong=wrong,
                rejected=reject, coverage_pct=pct(correct + wrong, n),
                correct_acceptance_pct=pct(correct, n),
                wrong_acceptance_pct=pct(wrong, n),
                accuracy_among_accepted_pct=pct(correct, correct + wrong))


def main():
    p = argparse.ArgumentParser(description='A-E / 420-input quality-gate ablation')
    p.add_argument('--input', required=True, type=Path, help='60-image A-E dataset root')
    p.add_argument('--output', default=Path('gate_ablation420_results'), type=Path)
    p.add_argument('--stress', action='store_true', help='Original plus six synthetic light variants')
    p.add_argument('--expect', type=int, default=420,
                   help='Expected total inputs, use 0 to disable check')
    p.add_argument('--limit', type=int, default=0, help='For initial smoke test only')
    p.add_argument('--cutoff', type=float, default=2.0)
    args = p.parse_args()

    if not args.input.is_dir():
        p.error('Dataset folder does not exist: ' + str(args.input))
    all_files = sorted(f for f in args.input.rglob('*')
                       if f.is_file() and f.suffix.lower() in EXTENSIONS)
    if args.limit:
        all_files = all_files[:args.limit]
    if not all_files:
        p.error('No source images found under ' + str(args.input))
    n_input = len(all_files) * (7 if args.stress else 1)
    if args.expect and n_input != args.expect:
        p.error('Expected %d test inputs but found %d source images x %d = %d.' %
                (args.expect, len(all_files), (7 if args.stress else 1), n_input))

    labels = []
    for file in all_files:
        model, gt = read_gt(file, args.input)
        if gt is None:
            p.error('Cannot determine A-E ground truth for: ' + str(file))
        labels.append(model)
    by_model = Counter(labels)
    if len(all_files) == 60 and args.stress:
        if any(by_model.get(k, 0) != 12 for k in 'ABCDE'):
            p.error('Expected exactly 12 source images for each A-E class, got: ' + str(by_model))

    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    details = []
    sweep = []
    for index, (file, model) in enumerate(zip(all_files, labels), 1):
        gt = {'A': 50, 'B': 24, 'C': 40, 'D': 25, 'E': 22}[model]
        gray = load_gray(file)
        relative = file.relative_to(args.input).as_posix()
        for condition, img in variants(gray, args.stress):
            blurred = cv2.GaussianBlur(img, (9, 9), 0)
            tri = analyze(blurred, 'TriangleGlobal')
            mad = analyze(blurred, 'BackgroundMAD')
            extra = dict(triangle_count=tri['predicted_teeth'],
                         triangle_ratio=tri['peak_ratio'],
                         triangle_geom_caution=geometry_caution(tri),
                         background_count=mad['predicted_teeth'],
                         background_ratio=mad['peak_ratio'],
                         background_geom_caution=geometry_caution(mad),
                         error='; '.join(filter(None, [tri.get('error', ''), mad.get('error', '')])))
            for method in METHODS:
                decision, pred = choose(tri, mad, method, args.cutoff)
                details.append(dict(dataset='Sim420', file=relative, condition=condition,
                                    model=model, reference_teeth=gt, method=method,
                                    decision=decision,
                                    predicted_teeth='' if pred is None else pred,
                                    accepted_correct=int(pred == gt) if pred is not None else 0,
                                    accepted_wrong=int(pred != gt) if pred is not None else 0,
                                    rejected=int(pred is None), **extra))
            for cutoff in DEFAULT_CUTOFFS:
                for method in ('SpectralOnly', 'SpectralPlusGeometry'):
                    decision, pred = choose(tri, mad, method, cutoff)
                    sweep.append(dict(dataset='Sim420', subset='all', method=method,
                                      ratio_cutoff=cutoff, correct=int(pred == gt) if pred is not None else 0,
                                      wrong=int(pred != gt) if pred is not None else 0,
                                      reject=int(pred is None)))
        if index % 5 == 0 or index == len(all_files):
            print('[%d/%d] %s' % (index, len(all_files), relative), flush=True)

    conditions = ['original', 'brightness_0.70', 'brightness_1.30',
                  'directional_left', 'directional_right',
                  'background_glow_left', 'background_glow_right']
    subsets = ['all'] + list('ABCDE') + (conditions if args.stress else ['original'])
    if args.stress:
        subsets.append('synthetic')
    summary = [aggregate(details, method, subset, args.cutoff)
               for subset in subsets for method in METHODS]
    table = [r for r in summary if r['subset'] == 'all']
    risk_rows = []
    for cutoff in DEFAULT_CUTOFFS:
        for method in ('SpectralOnly', 'SpectralPlusGeometry'):
            sample = [r for r in sweep if r['ratio_cutoff'] == cutoff and r['method'] == method]
            n = len(sample)
            c = sum(r['correct'] for r in sample)
            w = sum(r['wrong'] for r in sample)
            risk_rows.append(dict(dataset='Sim420', subset='all', method=method,
                                  ratio_cutoff=cutoff, n=n,
                                  accepted_correct=c, accepted_wrong=w,
                                  rejected=n-c-w,
                                  coverage_pct=pct(c+w, n),
                                  correct_acceptance_pct=pct(c,n),
                                  wrong_acceptance_pct=pct(w,n),
                                  accuracy_among_accepted_pct=pct(c,c+w)))

    save_csv(args.output / 'ablation_table_sim420.csv', SUMMARY_FIELDS, table)
    save_csv(args.output / 'ablation_summary.csv', SUMMARY_FIELDS, summary)
    save_csv(args.output / 'ablation_details.csv', DETAIL_FIELDS, details)
    save_csv(args.output / 'risk_coverage.csv', SUMMARY_FIELDS, risk_rows)
    with (args.output / 'run_info.json').open('w', encoding='utf-8') as fh:
        json.dump(dict(input=str(args.input), sources=len(all_files),
                       by_model=dict(by_model), conditions=n_input,
                       stress=args.stress, opencv_threads=cv2.getNumThreads(),
                       ratio_cutoff=args.cutoff, sweep_cutoffs=DEFAULT_CUTOFFS,
                       methods=METHODS), fh, ensure_ascii=False, indent=2)

    print('\nSim420 quality-gate ablation (cutoff=%.2f):' % args.cutoff)
    for r in table:
        print('%-22s correct=%3s wrong=%3s rejected=%3s coverage=%6s%% accepted_accuracy=%6s%%' %
              (r['method'], r['accepted_correct'], r['accepted_wrong'],
               r['rejected'], r['coverage_pct'], r['accuracy_among_accepted_pct']))
    joint = next(r for r in table if r['method']=='SpectralPlusGeometry')
    if n_input == 420 and abs(args.cutoff-2.0)<1e-12:
        if (joint['accepted_correct'], joint['accepted_wrong'], joint['rejected']) != (297, 0, 123):
            print('WARNING: Joint2 result differs from earlier 420-input main test (297/0/123).')
            print('Check that input images, algorithm modules and parameters match that run.')
        else:
            print('CHECK PASS: joint gate agrees with prior 420-input Joint2 counts (297/0/123).')
    print('Saved:', args.output.resolve())


if __name__ == '__main__':
    main()
