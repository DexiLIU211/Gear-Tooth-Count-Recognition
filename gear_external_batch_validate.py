# -*- coding: utf-8 -*-
"""Audit and evaluate an older gear-photo batch without renaming or moving images.

Expected filename (Chinese and degree symbol are supported):
    C2_0°_右下_正常_无_001_20260324_143204_287.png
The first five tokens are specimen, rotation, location, lighting, disturbance.
The last four tokens are sequence, date, time, milliseconds.

The ground-truth lookup is used ONLY for evaluation, never for tooth prediction.
Default nominal tooth counts: A1/A2=50, B1/B2=24, C1/C2=40.
Before evaluating, confirm that specimens 1 and 2 share the nominal tooth count.

Dependencies: gear_polar_pilot.py, gear_batch_validate.py,
              gear_stress48_validate.py, gear_adaptive_speed_compare.py.
This script only reads images and writes output CSVs. It never edits photos or
controls the sorting robot. No synthetic perturbations are added.

Usage:
 python gear_external_batch_validate.py --input dataset_external --output external_audit --audit-only
 python gear_external_batch_validate.py --input dataset_external --output external_test
"""
import argparse
import csv
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_batch_validate import attempt
from gear_adaptive_speed_compare import run_full, run_adaptive

DEFAULT_TEETH = {'A1': 50, 'A2': 50, 'B1': 24, 'B2': 24, 'C1': 40, 'C2': 40}
METHODS = ['Fixed50', 'Fixed55', 'Full13', 'Adaptive7to13']


def write_csv(dest, fields, rows):
    with dest.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_mapping(s):
    mapping = {}
    for raw in s.split(','):
        if not raw.strip():
            continue
        if '=' not in raw:
            raise ValueError('Expected mapping like A1=50,A2=50,B1=24,...')
        spec, value = raw.split('=', 1)
        spec = spec.strip().upper()
        if not re.fullmatch(r'[A-Z]\d+', spec) or not value.strip().isdigit():
            raise ValueError('Invalid specimen/teeth value: ' + raw)
        mapping[spec] = int(value.strip())
    if not mapping:
        raise ValueError('No specimen-to-teeth mapping supplied')
    return mapping


def parse_metadata(path, root, mapping):
    rel = path.relative_to(root).as_posix()
    tokens = path.stem.split('_')
    specimen = tokens[0].upper() if tokens else ''
    # Do not infer a known label from unrelated words in the filename.
    known = specimen in mapping
    status = []
    if not known:
        status.append('UNKNOWN_SPECIMEN')
    folder_codes = [x.upper() for x in path.relative_to(root).parts[:-1] if x.upper() in mapping]
    if folder_codes and known and folder_codes[-1] != specimen:
        status.append('FOLDER_FILENAME_MISMATCH')
    if len(tokens) != 9:
        status.append('CHECK_FIELD_COUNT')
    else:
        if not re.fullmatch(r'\d{8}', tokens[6]) or not re.fullmatch(r'\d{6}', tokens[7]):
            status.append('CHECK_DATE_TIME')
    result = {
        'file': rel,
        'specimen': specimen,
        'model': re.sub(r'\d+$', '', specimen) if known else '',
        'reference_teeth': mapping.get(specimen, ''),
        'rotation': tokens[1] if len(tokens) >= 2 else '',
        'position': tokens[2] if len(tokens) >= 3 else '',
        'lighting': tokens[3] if len(tokens) >= 4 else '',
        'disturbance': tokens[4] if len(tokens) >= 5 else '',
        'sequence': tokens[5] if len(tokens) >= 6 else '',
        'date': tokens[6] if len(tokens) >= 7 else '',
        'time': tokens[7] if len(tokens) >= 8 else '',
        'millisecond': tokens[8] if len(tokens) >= 9 else '',
        'audit_status': 'OK' if not status else ';'.join(status),
    }
    return result


def summary_rows(records, fields):
    rows = []
    for field in fields:
        for name in METHODS:
            groups = defaultdict(list)
            for row in records:
                if row['method'] == name:
                    groups[str(row[field])].append(row)
            for group, group_rows in sorted(groups.items()):
                labeled = [r for r in group_rows if r['reference_teeth'] != '']
                success = sum(int(r['correct']) for r in labeled)
                elapsed = [float(r['elapsed_ms']) for r in group_rows if r['elapsed_ms'] != '']
                rows.append({
                    'group_by': field, 'group': group or '(empty)', 'method': name,
                    'images': len(group_rows), 'scored': len(labeled), 'correct': success,
                    'accuracy_pct': round(success * 100.0 / len(labeled), 2) if labeled else '',
                    'avg_elapsed_ms': round(float(np.mean(elapsed)), 3) if elapsed else '',
                    'refined_images': sum(int(r.get('refined') or 0) for r in group_rows),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description='Audit 6 folders and evaluate original old-batch images')
    parser.add_argument('--input', type=Path, required=True, help='Folder containing A1/A2/B1/B2/C1/C2 images')
    parser.add_argument('--output', type=Path, default=Path('external_results'))
    parser.add_argument('--audit-only', action='store_true', help='Only check image naming and count conditions')
    parser.add_argument('--teeth-map', default='A1=50,A2=50,B1=24,B2=24,C1=40,C2=40',
                        help='Ground truth by specimen for evaluation only')
    parser.add_argument('--ratio-cutoff', type=float, default=3.0,
                        help='Previously fixed pilot parameter; avoid tuning on external batch')
    args = parser.parse_args()
    try:
        mapping = parse_mapping(args.teeth_map)
    except ValueError as ex:
        parser.error(str(ex))
    if args.ratio_cutoff <= 0:
        parser.error('--ratio-cutoff must be positive')
    if not args.input.is_dir():
        parser.error('Input folder does not exist: ' + str(args.input))
    paths = sorted(p for p in args.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error('No supported images under input folder')
    args.output.mkdir(parents=True, exist_ok=True)
    audits = [parse_metadata(p, args.input, mapping) for p in paths]
    audit_fields = ['file', 'specimen', 'model', 'reference_teeth', 'rotation', 'position',
                    'lighting', 'disturbance', 'sequence', 'date', 'time', 'millisecond', 'audit_status']
    write_csv(args.output / 'external_label_audit.csv', audit_fields, audits)

    counts = Counter(row['specimen'] for row in audits)
    print('TOTAL IMAGES:', len(audits))
    print('COUNTS BY SPECIMEN:', ', '.join(f'{k}={v}' for k, v in sorted(counts.items())))
    for field in ('lighting', 'disturbance', 'position', 'rotation'):
        vals = Counter(row[field] or '(missing)' for row in audits)
        print(field.upper() + ':', ', '.join(f'{k}={v}' for k, v in sorted(vals.items())))
    problems = [r for r in audits if r['audit_status'] != 'OK']
    print('METADATA WARNINGS:', len(problems))
    if problems:
        for r in problems[:8]:
            print('  WARNING', r['audit_status'], r['file'])
        print('Review external_label_audit.csv before interpreting grouped statistics.')
    if args.audit_only:
        print('Audit-only: image content and tooth-recognition algorithm NOT run.')
        print('Files saved to:', args.output.resolve())
        return

    results = []
    diff = []
    for i, (path, row) in enumerate(zip(paths, audits), start=1):
        try:
            gray = load_gray(path)
            tic = time.perf_counter()
            blurred = cv2.GaussianBlur(gray, (9, 9), 0)
            blur_ms = (time.perf_counter() - tic) * 1000
            # Alternate expensive search order to limit timing-order bias.
            first_two = ['Full13', 'Adaptive7to13'] if i % 2 else ['Adaptive7to13', 'Full13']
            method_order = ['Fixed50', 'Fixed55'] + first_two
            got = {}
            for method in method_order:
                if method in ('Fixed50', 'Fixed55'):
                    threshold = 50 if method == 'Fixed50' else 55
                    r = attempt(blurred, threshold)
                    got[method] = {
                        'predicted': r['count'], 'threshold': threshold,
                        'stable_run': '', 'peak_ratio': r['ratio'],
                        'refined': 0, 'threshold_trials': 1,
                        'elapsed_ms': 1000*r['seconds'], 'error': r['error'],
                    }
                else:
                    got[method] = run_full(blurred) if method == 'Full13' else run_adaptive(blurred, args.ratio_cutoff)
        except Exception as ex:
            blur_ms = 0
            got = {m: {'predicted': None, 'threshold': '', 'stable_run': '',
                       'peak_ratio': None, 'refined': 0, 'threshold_trials': 0,
                       'elapsed_ms': 0, 'error': type(ex).__name__ + ': ' + str(ex)} for m in METHODS}
        for method in METHODS:
            r = got[method]
            ref = row['reference_teeth']
            item = dict(row)
            item.update({
                'method': method,
                'predicted_teeth': '' if r['predicted'] is None else r['predicted'],
                'correct': int(r['predicted'] == ref) if ref != '' else '',
                'threshold': r['threshold'] if r['threshold'] is not None else '',
                'stable_run': r['stable_run'],
                'peak_ratio': round(float(r['peak_ratio']), 4) if r['peak_ratio'] is not None else '',
                'refined': r['refined'], 'threshold_trials': r['threshold_trials'],
                'elapsed_ms': round(float(r['elapsed_ms']) + blur_ms, 3),
                'error': r['error'],
            })
            results.append(item)
        if got['Full13']['predicted'] != got['Adaptive7to13']['predicted']:
            diff.append({
                'file': row['file'], 'specimen': row['specimen'],
                'lighting': row['lighting'], 'disturbance': row['disturbance'],
                'reference_teeth': row['reference_teeth'],
                'Full13': got['Full13']['predicted'],
                'Adaptive7to13': got['Adaptive7to13']['predicted'],
            })
        status = ' '.join(f'{m}={got[m]["predicted"]}' for m in METHODS)
        print(f'[{i}/{len(paths)}] {row["file"]} GT={row["reference_teeth"]} {status}', flush=True)

    result_fields = audit_fields + ['method', 'predicted_teeth', 'correct', 'threshold',
                                  'stable_run', 'peak_ratio', 'refined', 'threshold_trials', 'elapsed_ms', 'error']
    write_csv(args.output / 'external_details.csv', result_fields, results)
    write_csv(args.output / 'external_differences.csv',
              ['file', 'specimen', 'lighting', 'disturbance', 'reference_teeth', 'Full13', 'Adaptive7to13'], diff)
    group_fields = ['all', 'specimen', 'model', 'lighting', 'position', 'rotation', 'disturbance']
    for r in results:
        r['all'] = 'all_original_photos'
    summary = summary_rows(results, group_fields)
    summary_fields = ['group_by', 'group', 'method', 'images', 'scored', 'correct',
                      'accuracy_pct', 'avg_elapsed_ms', 'refined_images']
    write_csv(args.output / 'external_group_summary.csv', summary_fields, summary)
    # Convenient dedicated subset for direct comparison of genuine lighting conditions.
    by_light = [r for r in summary if r['group_by'] == 'lighting']
    write_csv(args.output / 'external_lighting_summary.csv', summary_fields, by_light)

    print('\nFINAL SUMMARY (real original photos only):')
    for r in summary:
        if r['group_by'] == 'all':
            print(f'{r["method"]:14} {r["correct"]}/{r["scored"]} correct, '
                  f'accuracy={r["accuracy_pct"]}%, avg={r["avg_elapsed_ms"]} ms, '
                  f'refined={r["refined_images"]}')
    print('Full13 / Adaptive prediction differences:', len(diff))
    print('Result files saved to:', args.output.resolve())
    print('Note: filenames are used for group labels only; all algorithms receive image pixels only.')


if __name__ == '__main__':
    main()
