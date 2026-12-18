# -*- coding: utf-8 -*-
"""Exploratory gear-contour geometry / spectral reliability audit (NO robot commands).

This script does NOT change the existing Triangle -> BackgroundMAD -> reject
algorithm, its spectral ratio cutoff (2.0), or any input image.  It measures
additional gear-specific geometry evidence to test whether that evidence offers
anything beyond a spectral peak ratio.  Ground-truth labels only score results;
they NEVER determine the segmentation or the estimated tooth count.

Dependencies in the same directory:
 gear_polar_pilot.py, gear_batch_validate.py, gear_baseline_comparison.py,
 gear_external_batch_validate.py and their existing imports.

Run:
 python gear_geometry_consistency_pilot.py --input dataset_external --output geometry162
 python gear_geometry_consistency_pilot.py --input dataset_external --output geometry_smoke --limit 8

Images are only READ.  All outputs are new files under --output.
The March 2026 batch was already viewed when designing prior algorithms;
this is exploratory/development evidence, NOT an independent blind test.
"""
import argparse
import csv
import math
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray, angle_radius_signal, circular_smooth
from gear_baseline_comparison import auto_threshold
from gear_external_batch_validate import DEFAULT_TEETH, parse_metadata

# Fixed, already used in the previous retrospective Triangle -> MAD gate.
SPECTRAL_GATE = 2.0
BAND = np.arange(12, 61)

FEATURE_COLS = [
    'file', 'specimen', 'model', 'lighting', 'disturbance', 'subset',
    'reference_teeth', 'method', 'threshold', 'predicted_teeth', 'correct',
    'peak_ratio', 'n_detected_peaks', 'peak_count_error',
    'angular_pitch_cv', 'mean_pitch_error', 'max_pitch_error',
    'one_pitch_autocorr', 'contour_area_fraction', 'bbox_area_fraction',
    'contour_solidity', 'radial_modulation', 'touch_frame',
    'elapsed_ms', 'error',
]
REVIEW_COLS = [
    'file', 'specimen', 'model', 'subset', 'reference_teeth',
    'triangle_teeth', 'triangle_ratio', 'triangle_pitch_cv',
    'triangle_peak_count_error', 'triangle_touch_frame',
    'background_teeth', 'background_ratio', 'background_pitch_cv',
    'background_peak_count_error', 'background_touch_frame',
    'gate_decision', 'gate_predicted', 'gate_correct_if_accepted',
    'tri_geom_caution', 'chosen_geom_caution', 'gate_elapsed_ms',
]
SUMMARY_COLS = [
    'group', 'method', 'n_images', 'correct', 'wrong',
    'peak_ratio_median_correct', 'peak_ratio_median_wrong',
    'angular_pitch_cv_median_correct', 'angular_pitch_cv_median_wrong',
    'peak_count_error_median_correct', 'peak_count_error_median_wrong',
    'modulation_median_correct', 'modulation_median_wrong',
    'frame_touch_count', 'feature_failures',
]
GATE_SUMMARY_COLS = [
    'subset', 'total', 'accepted_correct', 'accepted_wrong', 'rejected',
    'triangle_accepted', 'mad_accepted', 'background_attempted',
    'correct_accepted_geom_cautions', 'rejected_with_geom_cautions',
    'mean_elapsed_ms',
]


def save_csv(path, cols, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def nan_median(vals):
    xs = [float(x) for x in vals if x is not None and x != '' and np.isfinite(float(x))]
    return round(float(np.median(xs)), 5) if xs else ''


def tooth_peak_geometry(profile, k):
    """Find local tooth-tip peaks without forcing exactly k peaks to exist.

    k is only a candidate tooth count from FFT, not ground truth. The smooth,
    prominence and minimum-distance rules are exploratory heuristic feature
    extraction choices and should NOT be described as validated standards.
    """
    n = len(profile)
    pitch_bins = n / float(k)
    z = circular_smooth(profile, max(2.0, 0.050 * pitch_bins))
    amp = float(np.percentile(z, 90) - np.percentile(z, 10))
    if amp <= 1e-8:
        return {'n_detected_peaks': 0, 'peak_count_error': 1.0,
                'angular_pitch_cv': None, 'mean_pitch_error': None,
                'max_pitch_error': None, 'one_pitch_autocorr': None}
    cand = np.flatnonzero((z > np.roll(z, 1)) & (z >= np.roll(z, -1)))
    half = max(2, int(round(0.44 * pitch_bins)))
    min_sep = max(2, int(round(0.60 * pitch_bins)))
    # Height and prominence thresholds scale with the signal itself: no GT.
    base_height = float(np.median(z) + 0.07 * amp)
    min_prom = 0.18 * amp
    eligible = []
    offsets = np.arange(1, half + 1)
    for j in cand:
        if z[j] < base_height:
            continue
        left = float(np.min(z[(j - offsets) % n]))
        right = float(np.min(z[(j + offsets) % n]))
        prominence = float(z[j] - max(left, right))
        if prominence >= min_prom:
            eligible.append((prominence, int(j)))
    # Non-maximum suppression on the circular angular domain.
    eligible.sort(reverse=True)
    selected = []
    for _, j in eligible:
        if all(min(abs(j - q), n - abs(j - q)) >= min_sep for q in selected):
            selected.append(j)
    selected.sort()
    num = len(selected)
    cv, mean_err, max_err = None, None, None
    if num >= 3:
        gaps = np.diff(np.r_[selected, selected[0] + n]).astype(float)
        cv = float(np.std(gaps) / max(np.mean(gaps), 1e-9))
        relative = np.abs(gaps / pitch_bins - 1.0)
        mean_err = float(np.mean(relative))
        max_err = float(np.max(relative))
    z = z - z.mean()
    lag = int(round(pitch_bins))
    corr = float(np.dot(z, np.roll(z, lag)) / max(np.dot(z, z), 1e-9))
    return {
        'n_detected_peaks': num,
        'peak_count_error': float(abs(num - k) / k),
        'angular_pitch_cv': cv,
        'mean_pitch_error': mean_err,
        'max_pitch_error': max_err,
        'one_pitch_autocorr': corr,
    }


def analyze(blurred, method):
    """Same segmentation / tooth count as existing pipeline + extra geometry."""
    started = time.perf_counter()
    t = None
    output = {key: '' for key in FEATURE_COLS}
    output['method'] = method
    try:
        t = int(auto_threshold(blurred, method))
        _, binary = cv2.threshold(blurred, t, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise ValueError('No foreground contour')
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < 1000:
            raise ValueError('Largest contour too small')
        moment = cv2.moments(contour)
        if moment['m00'] == 0:
            raise ValueError('Zero contour area')
        center = (moment['m10'] / moment['m00'], moment['m01'] / moment['m00'])
        radial = angle_radius_signal(contour, center)
        smooth = circular_smooth(radial, 3)
        profile = smooth - circular_smooth(smooth, 150)
        spectrum = np.abs(np.fft.rfft(profile))
        ranked = BAND[np.argsort(spectrum[BAND])[::-1]]
        k, second = int(ranked[0]), int(ranked[1])
        ratio = float(spectrum[k] / max(spectrum[second], 1e-9))
        peaks = tooth_peak_geometry(profile, k)
        h, w = blurred.shape
        x, y, bw, bh = cv2.boundingRect(contour)
        hull = cv2.convexHull(contour)
        solidity = area / max(float(cv2.contourArea(hull)), 1e-9)
        modulation = float((np.percentile(radial, 95) - np.percentile(radial, 5)) /
                           max(float(np.median(radial)), 1e-9))
        output.update({
            'threshold': t, 'predicted_teeth': k, 'peak_ratio': round(ratio, 5),
            'contour_area_fraction': round(area/(w*h), 6),
            'bbox_area_fraction': round((bw*bh)/(w*h), 6),
            'contour_solidity': round(solidity, 6),
            'radial_modulation': round(modulation, 6),
            'touch_frame': int(x<=1 or y<=1 or x+bw>=w-1 or y+bh>=h-1),
        })
        for name, value in peaks.items():
            output[name] = round(value, 6) if isinstance(value, float) and np.isfinite(value) else ('' if value is None else value)
    except (ValueError, cv2.error, IndexError, FloatingPointError) as exc:
        output['error'] = str(exc)
        output['threshold'] = '' if t is None else t
    output['elapsed_ms'] = round((time.perf_counter() - started)*1000, 3)
    return output


def ratio_pass(r):
    return (r['predicted_teeth'] != '' and r['peak_ratio'] != '' and
            float(r['peak_ratio']) >= SPECTRAL_GATE)


def geometry_caution(r):
    """DIAGNOSTIC ONLY, not a new validated gate. No labels are used."""
    if r is None or r['predicted_teeth'] == '':
        return 1
    # Physically interpretable warning flags; exploratory values only.
    return int(r['touch_frame'] == 1 or
               r['angular_pitch_cv'] == '' or
               float(r['angular_pitch_cv']) > 0.35 or
               float(r['peak_count_error']) > 0.15 or
               float(r['radial_modulation']) < 0.015)


def group_summary(feature_rows, method, group):
    subset = [r for r in feature_rows if r['method'] == method and
              (group == 'all' or r['subset'] == group)]
    correct = [r for r in subset if r['correct'] == 1]
    wrong = [r for r in subset if r['correct'] == 0]
    med = lambda arr, field: nan_median([r[field] for r in arr])
    return dict(
        group=group, method=method, n_images=len(subset), correct=len(correct), wrong=len(wrong),
        peak_ratio_median_correct=med(correct,'peak_ratio'),
        peak_ratio_median_wrong=med(wrong,'peak_ratio'),
        angular_pitch_cv_median_correct=med(correct,'angular_pitch_cv'),
        angular_pitch_cv_median_wrong=med(wrong,'angular_pitch_cv'),
        peak_count_error_median_correct=med(correct,'peak_count_error'),
        peak_count_error_median_wrong=med(wrong,'peak_count_error'),
        modulation_median_correct=med(correct,'radial_modulation'),
        modulation_median_wrong=med(wrong,'radial_modulation'),
        frame_touch_count=sum(r['touch_frame']==1 for r in subset),
        feature_failures=sum(r['predicted_teeth']=='' for r in subset),
    )


def gate_group_summary(review, subset):
    a = [r for r in review if subset=='all' or r['subset']==subset]
    accepted=[r for r in a if r['gate_decision'].startswith('ACCEPT')]
    return {
        'subset':subset, 'total':len(a),
        'accepted_correct':sum(r['gate_correct_if_accepted']==1 for r in accepted),
        'accepted_wrong':sum(r['gate_correct_if_accepted']==0 for r in accepted),
        'rejected':len(a)-len(accepted),
        'triangle_accepted':sum(r['gate_decision']=='ACCEPT_TRIANGLE' for r in a),
        'mad_accepted':sum(r['gate_decision']=='ACCEPT_BACKGROUND' for r in a),
        'background_attempted':sum(r['gate_decision']!='ACCEPT_TRIANGLE' for r in a),
        'correct_accepted_geom_cautions':sum(r['gate_correct_if_accepted']==1 and r['chosen_geom_caution']==1 for r in accepted),
        'rejected_with_geom_cautions':sum(r['chosen_geom_caution']==1 for r in a if r['gate_decision']=='REJECT_UNCERTAIN'),
        'mean_elapsed_ms':round(statistics.mean(r['gate_elapsed_ms'] for r in a),3) if a else '',
    }


def main():
    ap=argparse.ArgumentParser(description='Explore gear contour geometry vs spectral ratio (no robot commands)')
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path('geometry162'))
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    if not args.input.is_dir():
        ap.error('Input directory does not exist: '+str(args.input))
    if args.limit<0:ap.error('--limit must be >= 0')
    paths=sorted(p for p in args.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit:paths=paths[:args.limit]
    if not paths:ap.error('No images found')
    args.output.mkdir(parents=True,exist_ok=True)
    features=[]
    reviews=[]
    for i,path in enumerate(paths,1):
        meta=parse_metadata(path,args.input,DEFAULT_TEETH)
        group='routine' if meta['lighting']=='正常' and meta['disturbance']=='无' else 'challenging'
        gray=load_gray(path)
        start=time.perf_counter()
        blurred=cv2.GaussianBlur(gray,(9,9),0)
        tri=analyze(blurred,'TriangleGlobal')
        mad=None
        if ratio_pass(tri):
            selected=tri
            decision='ACCEPT_TRIANGLE'
        else:
            mad=analyze(blurred,'BackgroundMAD')
            if ratio_pass(mad):
                selected=mad
                decision='ACCEPT_BACKGROUND'
            else:
                selected=None
                decision='REJECT_UNCERTAIN'
        # For a FAIR geometry comparison compute MAD features for every image,
        # but NOT part of actual gate_elapsed_ms in cases where it was unnecessary.
        elapsed_gate_ms=(time.perf_counter()-start)*1000
        if mad is None:
            mad=analyze(blurred,'BackgroundMAD')
        gt=meta['reference_teeth']
        for row in (tri,mad):
            row.update({k:meta[k] for k in ('file','specimen','model','lighting','disturbance','reference_teeth')})
            row['subset']=group
            row['correct']=int(row['predicted_teeth']==gt) if row['predicted_teeth']!='' and gt!='' else (0 if gt!='' else '')
            features.append(row)
        pred=selected['predicted_teeth'] if selected is not None else ''
        chosen=selected if selected is not None else mad
        rev={
            'file':meta['file'], 'specimen':meta['specimen'], 'model':meta['model'],
            'subset':group, 'reference_teeth':gt,
            'triangle_teeth':tri['predicted_teeth'], 'triangle_ratio':tri['peak_ratio'],
            'triangle_pitch_cv':tri['angular_pitch_cv'],
            'triangle_peak_count_error':tri['peak_count_error'],
            'triangle_touch_frame':tri['touch_frame'],
            'background_teeth':mad['predicted_teeth'], 'background_ratio':mad['peak_ratio'],
            'background_pitch_cv':mad['angular_pitch_cv'],
            'background_peak_count_error':mad['peak_count_error'],
            'background_touch_frame':mad['touch_frame'],
            'gate_decision':decision, 'gate_predicted':pred,
            'gate_correct_if_accepted':int(pred==gt) if pred!='' and gt!='' else '',
            'tri_geom_caution':geometry_caution(tri),
            'chosen_geom_caution':geometry_caution(chosen),
            'gate_elapsed_ms':round(elapsed_gate_ms,3),
        }
        reviews.append(rev)
        print(f'[{i}/{len(paths)}] {meta["file"]} | gate={decision} '
              f'| tri={tri["predicted_teeth"]} (R={tri["peak_ratio"]}, '
              f'peak={tri["n_detected_peaks"]}, CV={tri["angular_pitch_cv"]}) '
              f'| MAD={mad["predicted_teeth"]}',flush=True)
    save_csv(args.output/'geometry_details.csv',FEATURE_COLS,features)
    save_csv(args.output/'geometry_gate_review.csv',REVIEW_COLS,reviews)
    rows=[group_summary(features,method,group)
          for group in ('all','routine','challenging')
          for method in ('TriangleGlobal','BackgroundMAD')]
    save_csv(args.output/'geometry_summary.csv',SUMMARY_COLS,rows)
    gsum=[gate_group_summary(reviews,group) for group in ('all','routine','challenging')]
    save_csv(args.output/'geometry_gate_summary.csv',GATE_SUMMARY_COLS,gsum)
    total=gsum[0]
    print('\nGEOMETRY FEATURE PILOT (not independent held-out evaluation)')
    print('Processed:',len(reviews),'/',len(paths))
    print('Existing gate (unchanged): accepted correct=', total['accepted_correct'],
          ', accepted wrong=',total['accepted_wrong'],', rejected=',total['rejected'],sep='')
    print('Correct accepted with exploratory geometry caution:',total['correct_accepted_geom_cautions'])
    print('Outputs: geometry_details.csv, geometry_summary.csv, '
          'geometry_gate_review.csv, geometry_gate_summary.csv')
    print('IMPORTANT: Geometry warnings have NOT been used for classification.')
    print('Files saved to:',args.output.resolve())

if __name__=='__main__':
    main()
