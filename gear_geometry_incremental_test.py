# -*- coding: utf-8 -*-
"""Diagnostic ablation: spectral-only vs spectral+geometry gate on gear photos.

Exploratory only. Uses already-fixed, imperfect heuristic thresholds; not blind validation.
No robot or external control. Does not change images or other scripts.

Place beside:
 gear_polar_pilot.py, gear_baseline_comparison.py,
 gear_external_batch_validate.py, gear_geometry_consistency_pilot.py

Examples in PyCharm script parameters:
 --input dataset --output geometry_incremental48 --stress
 --input dataset --output geometry_incremental_smoke --limit 4 --stress
 --input dataset_external --output geometry_incremental_external

--stress generates synthetic variants of EACH source photo, which are correlated
with their parent original. Synthetic lighting is a simplified stress test, not
realistic physical relighting. Results must NOT be claimed as external validation.
"""
import argparse
import csv
import math
from pathlib import Path
import time

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray
from gear_geometry_consistency_pilot import (analyze, ratio_pass, geometry_caution)

GT = {'A': 50, 'B': 24, 'C': 40, 'D': 25, 'E': 22}
DETAIL_COLS = (
    'file', 'label', 'condition', 'reference_teeth',
    'triangle_teeth', 'triangle_ratio', 'triangle_pitch_cv',
    'triangle_peak_count_error', 'triangle_geom_caution',
    'background_teeth', 'background_ratio', 'background_pitch_cv',
    'background_peak_count_error', 'background_geom_caution',
    'spectral_decision', 'spectral_pred', 'spectral_correct_if_accepted',
    'geometry_decision', 'geometry_pred', 'geometry_correct_if_accepted',
    'error',
)
SUMMARY_COLS = (
    'subset', 'method', 'n_conditions', 'accepted_correct', 'accepted_wrong',
    'rejected', 'coverage_pct', 'accuracy_among_accepted_pct',
    'correct_acceptance_pct', 'wrong_acceptance_pct',
)


def label_of(path, root):
    rel = path.relative_to(root) if root.is_dir() else Path(path.name)
    tokens = list(rel.parts[:-1]) + [path.stem]
    for token in tokens:
        if token and token[0].upper() in GT and (len(token) == 1 or token[1].isdigit() or token[1] == '_'):
            return token[0].upper()
    return ''


def variants(gray, stress):
    yield 'original', gray
    if not stress:
        return
    arr = gray.astype(np.float32)
    h,w = gray.shape
    yield 'brightness_0.70', np.clip(arr*0.7, 0, 255).astype(np.uint8)
    yield 'brightness_1.30', np.clip(arr*1.3, 0, 255).astype(np.uint8)
    for direction in ('left','right'):
        # Uneven exposure (multiplicative lighting).
        factor = np.linspace(1.30, 0.60, w, dtype=np.float32)
        if direction == 'right': factor = factor[::-1].copy()
        yield 'directional_'+direction, np.clip(arr * factor[None,:],0,255).astype(np.uint8)
    for direction in ('left','right'):
        # Light spill onto the background, not a real physically accurate glare.
        x = np.linspace(0,1,w,dtype=np.float32)
        spill = 55.0 * np.exp(-0.5*((x-(0.04 if direction=='left' else 0.96))/0.30)**2)
        yield 'background_glow_'+direction, np.clip(arr + spill[None,:],0,255).astype(np.uint8)


def select(triangle, background, use_geometry):
    ok = lambda r: ratio_pass(r) and (not use_geometry or geometry_caution(r)==0)
    if ok(triangle):
        return 'ACCEPT_TRIANGLE', triangle['predicted_teeth']
    if ok(background):
        return 'ACCEPT_BACKGROUND', background['predicted_teeth']
    return 'REJECT', ''


def save(path, cols, rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)


def aggregate(rows, subset, method):
    rr=[r for r in rows if subset=='all' or r['condition']==subset]
    pred_key='spectral_pred' if method=='SpectralGate' else 'geometry_pred'
    acc=[r for r in rr if r[pred_key] != '']
    c=sum(int(r[pred_key])==int(r['reference_teeth']) for r in acc)
    wrong=len(acc)-c
    n=len(rr)
    return {'subset':subset,'method':method,'n_conditions':n,
      'accepted_correct':c,'accepted_wrong':wrong,'rejected':n-len(acc),
      'coverage_pct':round(100*len(acc)/n,2) if n else '',
      'accuracy_among_accepted_pct':round(100*c/len(acc),2) if acc else '',
      'correct_acceptance_pct':round(100*c/n,2) if n else '',
      'wrong_acceptance_pct':round(100*wrong/n,2) if n else ''}


def main():
    ap=argparse.ArgumentParser(description='Compare spectral-only and geometry-augmented reject decisions without changing base tooth estimator')
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path('geometry_incremental48'))
    ap.add_argument('--stress',action='store_true')
    ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args()
    if a.limit<0: ap.error('--limit must be >= 0')
    paths=([a.input] if a.input.is_file() else sorted(p for p in a.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS))
    if a.limit: paths=paths[:a.limit]
    if not paths: ap.error('No supported images')
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]; missing=[]
    for i,path in enumerate(paths,1):
        label=label_of(path,a.input)
        if not label:
            missing.append(str(path));continue
        rel=path.relative_to(a.input).as_posix() if a.input.is_dir() else path.name
        try: gray=load_gray(path)
        except Exception as ex:
            print('Image decode failed:',rel,str(ex));continue
        for condition,img in variants(gray,a.stress):
            blurred=cv2.GaussianBlur(img,(9,9),0)
            tri=analyze(blurred,'TriangleGlobal')
            mad=analyze(blurred,'BackgroundMAD')
            sd,sp=select(tri,mad,False)
            gd,gp=select(tri,mad,True)
            row={
                'file':rel,'label':label,'condition':condition,
                'reference_teeth':GT[label],
                'triangle_teeth':tri['predicted_teeth'],
                'triangle_ratio':tri['peak_ratio'],
                'triangle_pitch_cv':tri['angular_pitch_cv'],
                'triangle_peak_count_error':tri['peak_count_error'],
                'triangle_geom_caution':geometry_caution(tri),
                'background_teeth':mad['predicted_teeth'],
                'background_ratio':mad['peak_ratio'],
                'background_pitch_cv':mad['angular_pitch_cv'],
                'background_peak_count_error':mad['peak_count_error'],
                'background_geom_caution':geometry_caution(mad),
                'spectral_decision':sd,'spectral_pred':sp,
                'spectral_correct_if_accepted':int(sp==GT[label]) if sp!='' else '',
                'geometry_decision':gd,'geometry_pred':gp,
                'geometry_correct_if_accepted':int(gp==GT[label]) if gp!='' else '',
                'error':'; '.join(x for x in (tri.get('error',''),mad.get('error','')) if x),
            }
            rows.append(row)
        print(f'[{i}/{len(paths)}] {rel}: {len(rows)} conditions processed',flush=True)
    if missing: print('WARNING unrecognized labels in',len(missing),'images; examples:',missing[:4])
    if not rows: ap.error('No labeled rows available')
    save(a.output/'incremental_details.csv',DETAIL_COLS,rows)
    subsets=['all','original']+sorted(set(r['condition'] for r in rows)-{'original'})
    sums=[aggregate(rows,s,m) for s in subsets for m in ('SpectralGate','SpectralPlusGeometry')]
    save(a.output/'incremental_summary.csv',SUMMARY_COLS,sums)
    changed=[r for r in rows if (r['spectral_decision']!=r['geometry_decision'] or r['spectral_pred']!=r['geometry_pred'])]
    save(a.output/'incremental_changes.csv',DETAIL_COLS,changed)
    print('\nSUMMARY (thresholds fixed at spectral R>=2; exploratory geometry warnings)')
    for r in sums[:2]:
        print(f"{r['method']:22s}: good={r['accepted_correct']}, bad={r['accepted_wrong']}, rejected={r['rejected']} / {r['n_conditions']}")
    print('Changed decisions:',len(changed))
    print('Conditions from the same source image are NOT independent samples.')
    print('No robot command was sent. Outputs saved to:',a.output.resolve())

if __name__=='__main__': main()
