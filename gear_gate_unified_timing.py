# -*- coding: utf-8 -*-
"""Time four gear-recognition/rejection variants on the SAME computer, same images.

No robot connection. No training or threshold tuning; no changes to images.
Image loading is EXCLUDED; 9x9 blur + threshold + FFT (and geometry if needed)
are INCLUDED. Each method is independently executed (no cached outputs reused
across different methods). OpenCV single-threaded for more stable comparison.

Place alongside: gear_polar_pilot.py, gear_batch_validate.py,
 gear_baseline_comparison.py, gear_geometry_consistency_pilot.py,
 gear_external_batch_validate.py, and their imported Python files.

First smoke test:
 --input dataset_external --output gate_timing_smoke --limit 8 --repeats 2
Then full test:
 --input dataset_external --output gate_timing162 --repeats 3

On original 48, optionally:
 --input dataset --output gate_timing48 --repeats 3

All thresholds are exploratory, and images from the same acquisition / image
augments are correlated. Timing claims should include the measurement scope.
"""
import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from gear_polar_pilot import EXTENSIONS, load_gray
from gear_batch_validate import attempt
from gear_baseline_comparison import auto_threshold
from gear_geometry_consistency_pilot import analyze, geometry_caution

GT={'A':50,'B':24,'C':40,'D':25,'E':22}
METHODS=('TriangleDirect','SpectralOnly','GeometryOnly','SpectralPlusGeometry')
CUTOFF=2.0
DETAIL_FIELDS=('file','model','reference_teeth','method','decision','predicted_teeth',
               'accepted_correct','accepted_wrong','background_attempted','elapsed_median_ms',
               'elapsed_mean_ms','elapsed_min_ms','elapsed_max_ms','repeats','error')
SUMMARY_FIELDS=('method','n_images','accepted_correct','accepted_wrong','rejected',
                'coverage_pct','accuracy_among_accepted_pct','correct_acceptance_pct',
                'wrong_acceptance_pct','used_background','mean_time_ms',
                'median_time_ms','p90_time_ms','max_time_ms','repeats')
TRIAL_FIELDS=('file','method','repeat_index','elapsed_ms','decision','predicted_teeth')


def write_csv(path,fields,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def read_gt(path,root):
    rel=path.relative_to(root) if root.is_dir() else Path(path.name)
    for token in list(rel.parts[:-1])+[path.stem]:
        name=token.upper()
        if name and name[0] in GT and (len(name)==1 or name[1].isdigit() or name[1]=='_'):
            return name[0],GT[name[0]]
    return '',None


def classify_original(blurred,method):
    """Independent methods: blur already prepared within timer for each call."""
    if method in ('TriangleDirect','SpectralOnly'):
        t=auto_threshold(blurred,'TriangleGlobal')
        tri=attempt(blurred,t)
        tri_count=tri['count']
        if method=='TriangleDirect':
            return ('ACCEPT_TRIANGLE',tri_count,False,tri['error']) if tri_count is not None else ('REJECT',None,False,tri['error'])
        if tri_count is not None and tri['ratio'] is not None and tri['ratio']>=CUTOFF:
            return 'ACCEPT_TRIANGLE',tri_count,False,tri['error']
        mt=auto_threshold(blurred,'BackgroundMAD')
        mad=attempt(blurred,mt)
        if mad['count'] is not None and mad['ratio'] is not None and mad['ratio']>=CUTOFF:
            return 'ACCEPT_BACKGROUND',mad['count'],True,mad['error']
        return 'REJECT',None,True,'; '.join(filter(None,[tri['error'],mad['error']]))

    tri=analyze(blurred,'TriangleGlobal')
    def passes(r):
        if r['predicted_teeth']=='':return False
        geom_ok=not geometry_caution(r)
        if method=='GeometryOnly':return geom_ok
        return geom_ok and r['peak_ratio']!='' and float(r['peak_ratio'])>=CUTOFF
    if passes(tri):return 'ACCEPT_TRIANGLE',int(tri['predicted_teeth']),False,tri['error']
    mad=analyze(blurred,'BackgroundMAD')
    if passes(mad):return 'ACCEPT_BACKGROUND',int(mad['predicted_teeth']),True,mad['error']
    return 'REJECT',None,True,'; '.join(filter(None,[tri['error'],mad['error']]))


def run_once(gray,method):
    start=time.perf_counter()
    blurred=cv2.GaussianBlur(gray,(9,9),0)
    decision,pred,fallback,error=classify_original(blurred,method)
    ms=(time.perf_counter()-start)*1000
    return decision,pred,fallback,error,ms


def summarise(rows,method,repeats):
    part=[r for r in rows if r['method']==method]
    n=len(part)
    good=sum(r['accepted_correct']==1 for r in part)
    bad=sum(r['accepted_wrong']==1 for r in part)
    times=np.array([float(r['elapsed_median_ms']) for r in part],dtype=float)
    return dict(method=method,n_images=n,accepted_correct=good,accepted_wrong=bad,
      rejected=n-good-bad,
      coverage_pct=round((good+bad)*100/n,2) if n else '',
      accuracy_among_accepted_pct=round(good*100/(good+bad),2) if good+bad else '',
      correct_acceptance_pct=round(good*100/n,2) if n else '',
      wrong_acceptance_pct=round(bad*100/n,2) if n else '',
      used_background=sum(int(r['background_attempted']) for r in part),
      mean_time_ms=round(float(np.mean(times)),3) if n else '',
      median_time_ms=round(float(np.median(times)),3) if n else '',
      p90_time_ms=round(float(np.percentile(times,90)),3) if n else '',
      max_time_ms=round(float(np.max(times)),3) if n else '',repeats=repeats)


def main():
    p=argparse.ArgumentParser(description='Single-machine, equal-scope recognition+gate latency benchmark')
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('gate_timing162'))
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--warmup',type=int,default=2)
    a=p.parse_args()
    if not a.input.is_dir():p.error('Input folder missing: '+str(a.input))
    if a.limit<0 or a.repeats<1 or a.warmup<0:p.error('Use limit>=0, repeats>=1, warmup>=0')
    images=sorted(x for x in a.input.rglob('*') if x.is_file() and x.suffix.lower() in EXTENSIONS)
    if a.limit:images=images[:a.limit]
    if not images:p.error('No image files under '+str(a.input))
    cv2.setNumThreads(1)
    print('Timing excludes file loading. Includes fresh blur, thresholding, FFT, optional geometry and fallback.')
    print('OpenCV threads:',cv2.getNumThreads(),'| repeats per image:',a.repeats)
    print('No robot commands; ground truth used ONLY for scoring.')
    # Warm up using first source image, with every method.
    g0=load_gray(images[0])
    for _ in range(a.warmup):
        for method in METHODS:run_once(g0,method)
    details=[];trials=[]; skipped=[]
    for i,path in enumerate(images):
        rel=path.relative_to(a.input).as_posix()
        model,gt=read_gt(path,a.input)
        if gt is None:
            skipped.append(rel);continue
        try:
            gray=load_gray(path)
        except Exception as ex:
            skipped.append(rel+' decode_error: '+str(ex));continue
        buckets={m:[] for m in METHODS}
        for rep in range(a.repeats):
            methods=list(METHODS)
            offset=(rep+i)%len(methods)
            methods=methods[offset:]+methods[:offset]
            for method in methods:
                decision,pred,fallback,error,elapsed=run_once(gray,method)
                buckets[method].append((decision,pred,fallback,error,elapsed))
                trials.append(dict(file=rel,method=method,repeat_index=rep+1,
                                   elapsed_ms=round(elapsed,3),decision=decision,
                                   predicted_teeth='' if pred is None else pred))
        for method in METHODS:
            vals=buckets[method]
            results={(x[0],x[1],x[2]) for x in vals}
            if len(results)>1:
                raise RuntimeError('Non-deterministic decision for '+rel+' '+method)
            dec,pred,fallback,error,_=vals[0]
            times=[x[4] for x in vals]
            details.append(dict(file=rel,model=model,reference_teeth=gt,method=method,
                decision=dec,predicted_teeth='' if pred is None else pred,
                accepted_correct=int(pred==gt) if pred is not None else 0,
                accepted_wrong=int(pred!=gt) if pred is not None else 0,
                background_attempted=int(fallback),
                elapsed_median_ms=round(statistics.median(times),3),
                elapsed_mean_ms=round(statistics.mean(times),3),
                elapsed_min_ms=round(min(times),3),elapsed_max_ms=round(max(times),3),
                repeats=a.repeats,error=error))
        if (i+1)%8==0 or i+1==len(images):
            print(f'[{i+1}/{len(images)}] {rel}',flush=True)
    if not details:p.error('No valid labeled images were processed')
    a.output.mkdir(parents=True,exist_ok=True)
    sums=[summarise(details,m,a.repeats) for m in METHODS]
    write_csv(a.output/'timing_summary.csv',SUMMARY_FIELDS,sums)
    write_csv(a.output/'timing_details.csv',DETAIL_FIELDS,details)
    write_csv(a.output/'timing_trials.csv',TRIAL_FIELDS,trials)
    for r in sums:
        print(f"{r['method']:22s} {r['n_images']} images: "+
              f"correct={r['accepted_correct']} wrong={r['accepted_wrong']} "+
              f"reject={r['rejected']} fallback={r['used_background']} "+
              f"mean={r['mean_time_ms']} ms, median={r['median_time_ms']} ms")
    if skipped: print('WARNING skipped unlabeled or unreadable images:',len(skipped),skipped[:5])
    print('Results are exploratory; these data were consulted when designing gate thresholds.')
    print('Files saved to:',a.output.resolve())

if __name__=='__main__': main()
