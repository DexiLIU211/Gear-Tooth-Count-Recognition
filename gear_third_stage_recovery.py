# -*- coding: utf-8 -*-
"""Exploratory three-stage gear tooth-count recovery experiment.

Uses unchanged segmentation and FFT components from the previous study:
Triangle -> BackgroundMAD -> (only if still untrusted) Full13 stable-band.
Compares spectral-only and spectral+geometry gates at 2 or 3 stages.
Labels are used ONLY to score outputs and never for routing/acceptance.

Install alongside the existing Python modules in E:/gear 2/sci2.
Usage:
 python gear_third_stage_recovery.py --input dataset_external --output recovery162
 python gear_third_stage_recovery.py --input dataset_external --output recovery_smoke --limit 8

This is a DEVELOPMENT experiment on previously inspected images. Avoid claiming
independent validation or universal zero false acceptance.
"""
import argparse
import csv
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from gear_polar_pilot import EXTENSIONS, load_gray, angle_radius_signal, circular_smooth
from gear_geometry_consistency_pilot import analyze, geometry_caution, tooth_peak_geometry
from gear_adaptive_speed_compare import run_full
from gear_gate_unified_timing import read_gt

RATIO_GATE = 2.0  # fixed, exploratory value from prior study
MODES = ('Spectral2', 'Spectral3', 'Joint2', 'Joint3')
COLS = ('file','model','reference_teeth','subset','lighting','disturbance','method',
        'decision','predicted_teeth','accepted_correct','accepted_wrong','rejected',
        'triangle_peak_ratio','mad_peak_ratio','full13_peak_ratio','full13_threshold',
        'full13_geom_caution','used_background','used_full13','elapsed_ms','error')
SUMCOLS = ('subset','method','images','correct_accept','wrong_accept','rejected',
           'coverage_pct','correct_accept_pct','error_accept_pct','precision_accepted_pct',
           'background_calls','full13_calls','mean_elapsed_ms','median_elapsed_ms','p90_elapsed_ms')


def write(path, cols, data):
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(data)


def accepted(r, joint):
    """Never uses the true tooth count or filename to decide acceptance."""
    if not r or r.get('predicted_teeth','') == '' or r.get('peak_ratio','') == '':
        return False
    if float(r['peak_ratio']) < RATIO_GATE:
        return False
    return (not joint) or (not geometry_caution(r))


def full13_geometry(blurred, threshold):
    """Use same polar/FFT and geometric diagnostics on Full13-selected contour."""
    _, binary = cv2.threshold(blurred, int(threshold), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('No Full13 contour')
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1000:
        raise ValueError('Full13 contour is too small')
    m = cv2.moments(contour)
    if m['m00'] == 0:
        raise ValueError('Zero contour area')
    center = (m['m10']/m['m00'], m['m01']/m['m00'])
    radial = angle_radius_signal(contour, center)
    smooth = circular_smooth(radial, 3)
    profile = smooth-circular_smooth(smooth,150)
    spec = np.abs(np.fft.rfft(profile))
    band = np.arange(12,61)
    order = band[np.argsort(spec[band])[::-1]]
    k,second=int(order[0]),int(order[1])
    ratio = float(spec[k] / max(spec[second],1e-9))
    peaks = tooth_peak_geometry(profile,k)
    h,w = blurred.shape
    x,y,bw,bh=cv2.boundingRect(contour)
    modulation=(float(np.percentile(radial,95)-np.percentile(radial,5)) /
                max(float(np.median(radial)),1e-9))
    return dict(predicted_teeth=k,peak_ratio=ratio,
                angular_pitch_cv='' if peaks['angular_pitch_cv'] is None else peaks['angular_pitch_cv'],
                peak_count_error=peaks['peak_count_error'],
                radial_modulation=modulation,
                touch_frame=int(x<=1 or y<=1 or x+bw>=w-1 or y+bh>=h-1))


def process(gray, method):
    began=time.perf_counter()
    blur=cv2.GaussianBlur(gray,(9,9),0)
    joint=method.startswith('Joint')
    stage3=method.endswith('3')
    ratios={'triangle_peak_ratio':'','mad_peak_ratio':'','full13_peak_ratio':''}
    full_t='';geom='';bg_called=0;full_called=0;err=''
    dec='REJECT';pred=None
    try:
        t=analyze(blur,'TriangleGlobal')
        ratios['triangle_peak_ratio']=t.get('peak_ratio','')
        if accepted(t,joint):
            dec='ACCEPT_TRIANGLE';pred=int(t['predicted_teeth'])
        else:
            bg_called=1
            b=analyze(blur,'BackgroundMAD')
            ratios['mad_peak_ratio']=b.get('peak_ratio','')
            if accepted(b,joint):
                dec='ACCEPT_MAD';pred=int(b['predicted_teeth'])
            elif stage3:
                full_called=1
                f=run_full(blur)
                ratios['full13_peak_ratio']='' if f['peak_ratio'] is None else f['peak_ratio']
                full_t='' if f['threshold'] is None else f['threshold']
                if f['predicted'] is not None and f['peak_ratio'] is not None and f['peak_ratio'] >= RATIO_GATE:
                    detailed=full13_geometry(blur, f['threshold'])
                    # Sanity check that the geometric analysis is on the same FFT tooth count.
                    if int(detailed['predicted_teeth']) == int(f['predicted']):
                        geom=int(geometry_caution(detailed))
                        if not joint or geom==0:
                            dec='ACCEPT_FULL13';pred=int(f['predicted'])
    except (cv2.error,ValueError,IndexError,FloatingPointError,TypeError) as ex:
        err=type(ex).__name__+': '+str(ex)
    elapsed=(time.perf_counter()-began)*1000
    return dict(decision=dec,predicted_teeth='' if pred is None else pred,
                **ratios,full13_threshold=full_t,full13_geom_caution=geom,
                used_background=bg_called,used_full13=full_called,
                elapsed_ms=round(elapsed,3),error=err)


def subset_from_stem(path):
    parts=path.stem.split('_')
    if len(parts)>=6:
        lighting,disturbance=parts[3],parts[4]
        group='routine' if lighting=='正常' and disturbance=='无' else 'challenging'
    else:
        lighting,disturbance,group='','','unknown'
    return group,lighting,disturbance


def summarize(rows,method,subset):
    items=[r for r in rows if r['method']==method and (subset=='all' or r['subset']==subset)]
    n=len(items)
    good=sum(x['accepted_correct'] for x in items)
    bad=sum(x['accepted_wrong'] for x in items)
    rej=n-good-bad
    times=[float(x['elapsed_ms']) for x in items]
    def pct(a,b):return round(100*a/b,2) if b else ''
    return dict(subset=subset,method=method,images=n,correct_accept=good,wrong_accept=bad,
                rejected=rej,coverage_pct=pct(good+bad,n),correct_accept_pct=pct(good,n),
                error_accept_pct=pct(bad,n),precision_accepted_pct=pct(good,good+bad),
                background_calls=sum(x['used_background'] for x in items),
                full13_calls=sum(x['used_full13'] for x in items),
                mean_elapsed_ms=round(float(np.mean(times)),3) if n else '',
                median_elapsed_ms=round(float(np.median(times)),3) if n else '',
                p90_elapsed_ms=round(float(np.percentile(times,90)),3) if n else '')


def main():
    p=argparse.ArgumentParser(description='Optional Full13 recovery only on low-quality images (no robot)')
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('third_stage_recovery'))
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    if not a.input.is_dir():p.error('Input directory not found: '+str(a.input))
    if a.limit<0:p.error('--limit must be >=0')
    files=sorted(x for x in a.input.rglob('*') if x.is_file() and x.suffix.lower() in EXTENSIONS)
    if a.limit:files=files[:a.limit]
    if not files:p.error('No images found')
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[];skipped=[]
    for i,path in enumerate(files,1):
        rel=path.relative_to(a.input).as_posix()
        model,gt=read_gt(path,a.input)
        if gt is None:
            skipped.append(rel);continue
        try:
            gray=load_gray(path)
        except Exception as ex:
            skipped.append(rel+' : '+str(ex));continue
        group,light,disturb=subset_from_stem(path)
        for method in MODES:
            r=process(gray,method)
            pred=r['predicted_teeth']
            rows.append(dict(file=rel,model=model,reference_teeth=gt,
                             subset=group,lighting=light,disturbance=disturb,method=method,
                             accepted_correct=int(pred!='' and pred==gt),
                             accepted_wrong=int(pred!='' and pred!=gt),
                             rejected=int(pred==''),**r))
        if i%8==0 or i==len(files):
            print(f'[{i}/{len(files)}] {rel}',flush=True)
    if not rows:p.error('No labeled photos were processed')
    summary=[summarize(rows,m,g) for g in ('all','routine','challenging','unknown') for m in MODES if any(r['subset']==g for r in rows) or g=='all']
    write(a.output/'recovery_details.csv',COLS,rows)
    write(a.output/'recovery_summary.csv',SUMCOLS,summary)
    print('\nSUMMARY [all images]')
    for r in summary[:len(MODES)]:
        print(f"{r['method']:10} correct={r['correct_accept']:3} wrong={r['wrong_accept']:3} rejected={r['rejected']:3} "
              f"mean={r['mean_elapsed_ms']} ms Full13_calls={r['full13_calls']}")
    if skipped:print('Skipped images (not silently dropped):',len(skipped),skipped[:5])
    print('NOTE: This is exploratory, on previously reviewed images. No claim of independent validation.')
    print('Files saved to:',a.output.resolve())

if __name__=='__main__': main()
