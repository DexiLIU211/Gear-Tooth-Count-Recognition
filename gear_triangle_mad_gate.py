# -*- coding: utf-8 -*-
"""Exploratory quality-gated gear tooth identification.

Prototype: Triangle global threshold -> polar-contour FFT.  If its spectral
peak ratio is below 2.0 (or segmentation failed), try a BackgroundMAD
threshold using the same FFT method.  Reject if the second attempt's ratio
is also below 2.0.  This is NOT a validated confidence probability.

IMPORTANT STUDY DESIGN:
 - This two-stage rule and the cutoff of 2.0 were motivated by looking at the
   March 2026 A/B/C image results.  Scores from that same batch are development
   / retrospective pilot results, NOT independent validation.
 - Never use reference tooth counts or file names inside the decision process.
 - Reject uncertain predictions instead of counting rejection as correct.
 - Do not modify, filter, rename, or remove any source photos.

Dependencies in the same folder:
 gear_polar_pilot.py, gear_batch_validate.py, gear_baseline_comparison.py,
 gear_external_batch_validate.py (and their own imports).

Run:
 python gear_triangle_mad_gate.py --input dataset_external --output gate162
 python gear_triangle_mad_gate.py --input dataset_external --output gate_smoke --limit 8
"""
import argparse
import csv
import time
import statistics
from collections import defaultdict
from pathlib import Path

import cv2

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_batch_validate import attempt
from gear_baseline_comparison import auto_threshold
from gear_external_batch_validate import DEFAULT_TEETH, parse_metadata

CUTOFF = 2.0    # Exploratory only. Chosen AFTER inspecting the same batch.
FIELDS = ['file','specimen','model','lighting','disturbance','subset',
          'reference_teeth','triangle_teeth','triangle_ratio','triangle_threshold',
          'background_teeth','background_ratio','background_threshold',
          'decision','predicted_teeth','correct_if_accepted', 'triangle_correct',
          'used_background','elapsed_ms','error']
SUMMARY_FIELDS = ['group_by','group','total','accepted','accepted_correct',
                  'accepted_wrong','rejected','acceptance_pct','accuracy_accepted_pct',
                  'correct_all_pct','used_background','avg_elapsed_ms']


def write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def good(result):
    return (result['count'] is not None and
            result['ratio'] is not None and
            float(result['ratio']) >= CUTOFF)


def process(path, root):
    meta = parse_metadata(path, root, DEFAULT_TEETH)
    original = load_gray(path)
    started = time.perf_counter()
    blurred = cv2.GaussianBlur(original, (9, 9), 0)
    tri_t = auto_threshold(blurred, 'TriangleGlobal')
    tri = attempt(blurred, tri_t)
    other_t, other = None, None
    if good(tri):
        chosen = tri
        decision = 'ACCEPT_TRIANGLE'
    else:
        other_t = auto_threshold(blurred, 'BackgroundMAD')
        other = attempt(blurred, other_t)
        if good(other):
            chosen = other
            decision = 'ACCEPT_BACKGROUND'
        else:
            chosen = None
            decision = 'REJECT_UNCERTAIN'
    ms = (time.perf_counter() - started)*1000
    true_count = meta['reference_teeth']
    pred = chosen['count'] if chosen is not None else None
    meta.update({
        'subset': 'routine' if meta['lighting']=='正常' and meta['disturbance']=='无' else 'challenging',
        'triangle_teeth': tri['count'] if tri['count'] is not None else '',
        'triangle_ratio': round(tri['ratio'], 4) if tri['ratio'] is not None else '',
        'triangle_threshold': tri_t,
        'background_teeth': other['count'] if other is not None and other['count'] is not None else '',
        'background_ratio': round(other['ratio'], 4) if other is not None and other['ratio'] is not None else '',
        'background_threshold': other_t if other_t is not None else '',
        'decision': decision,
        'predicted_teeth': pred if pred is not None else '',
        'correct_if_accepted': int(pred == true_count) if pred is not None and true_count != '' else '',
        'triangle_correct': int(tri['count'] == true_count) if true_count != '' else '',
        'used_background': int(other is not None),
        'elapsed_ms': round(ms, 3),
        'error': '; '.join(x for x in (tri['error'], other['error'] if other is not None else '') if x),
    })
    return meta


def summarise(rows, category, value):
    selected = [r for r in rows if category == 'all' or r.get(category) == value]
    n = len(selected)
    accepted = [r for r in selected if r['decision'].startswith('ACCEPT')]
    n_acc=len(accepted)
    n_good=sum(r['correct_if_accepted'] == 1 for r in accepted)
    n_known=sum(r['correct_if_accepted'] != '' for r in accepted)
    return {'group_by': category, 'group': value, 'total': n,
            'accepted': n_acc, 'accepted_correct': n_good,
            'accepted_wrong': sum(r['correct_if_accepted'] == 0 for r in accepted),
            'rejected': n - n_acc,
            'acceptance_pct': round(100*n_acc/n, 2) if n else '',
            'accuracy_accepted_pct': round(100*n_good/n_known, 2) if n_known else '',
            'correct_all_pct': round(100*n_good/n, 2) if n else '',
            'used_background': sum(r['used_background'] for r in selected),
            'avg_elapsed_ms': round(statistics.mean(r['elapsed_ms'] for r in selected),3) if n else ''}


def main():
    ap = argparse.ArgumentParser(description='Exploratory two-stage Triangle+MAD quality-gate test')
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', default=Path('gate162'), type=Path)
    ap.add_argument('--limit', type=int, default=0)
    args=ap.parse_args()
    if args.limit < 0:
        ap.error('--limit should be non-negative')
    if not args.input.is_dir():
        ap.error('Image folder does not exist: '+str(args.input))
    files=sorted(p for p in args.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit: files=files[:args.limit]
    if not files: ap.error('No images found')
    args.output.mkdir(parents=True, exist_ok=True)
    rows=[]
    for i,p in enumerate(files,1):
        try:
            r=process(p,args.input)
        except Exception as ex:
            print(f'ERROR [{i}/{len(files)}] {p}: {type(ex).__name__}: {ex}', flush=True)
            continue
        rows.append(r)
        print(f'[{i}/{len(files)}] {r["file"]} | {r["decision"]} | '+
              f'pred={r["predicted_teeth"]} GT={r["reference_teeth"]} '+
              f'ratio={r["triangle_ratio"]}',flush=True)
    write_csv(args.output/'gate_details.csv', FIELDS, rows)
    summary=[summarise(rows,'all','all')]
    for category in ('subset','specimen','model','lighting','disturbance'):
        summary.extend(summarise(rows,category,value) for value in sorted(set(r[category] for r in rows)))
    write_csv(args.output/'gate_summary.csv', SUMMARY_FIELDS, summary)
    main_result=summary[0]
    print('\nEXPLORATORY RESULTS (NOT an independent held-out evaluation)')
    print(f'Processed: {len(rows)}/{len(files)}')
    print('Accepted:',main_result['accepted'], 'correct accepted:',main_result['accepted_correct'],
          'wrong accepted:',main_result['accepted_wrong'], 'rejected:',main_result['rejected'])
    print('Acceptance rate:', main_result['acceptance_pct'],'%')
    print('Correct of ALL images:', main_result['correct_all_pct'],'%')
    print('Mean end-to-end time:',main_result['avg_elapsed_ms'],'ms')
    print('Used BackgroundMAD:',main_result['used_background'])
    print('Files saved to:', args.output.resolve())

if __name__ == '__main__':
    main()
