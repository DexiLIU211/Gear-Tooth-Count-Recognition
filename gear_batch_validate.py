# -*- coding: utf-8 -*-
"""Independent-image validation for polar-tooth recognition.

No robot motion, no image mutation, and no training on ground-truth labels.

Put beside gear_polar_pilot.py and run e.g.:
    python gear_batch_validate.py --input dataset --output batch20 --limit 20
    python gear_batch_validate.py --input dataset --output batch_all

Optional label file: CSV with file,label columns; 'file' is relative to --input
or an unambiguous filename, 'label' is B/C/D/E (or an integer tooth count).
This script evaluates ORIGINAL images only. Synthetic variants are excluded.
"""
import argparse
import csv
import re
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

from gear_polar_pilot import (
    EXTENSIONS, REFERENCE_TEETH, load_gray, angle_radius_signal, circular_smooth
)

TEETH_TO_MODEL = {v: k for k, v in REFERENCE_TEETH.items()}
FIELDS = ['file','label_source','reference_model','reference_teeth','method',
          'predicted_teeth','predicted_model','correct','threshold',
          'stable_run','peak_ratio','seconds','error']


def write_csv(path, fieldnames, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def parse_ref(value):
    s = str(value).strip().upper()
    if s in REFERENCE_TEETH:
        return s, REFERENCE_TEETH[s]
    if s.isdigit():
        n = int(s)
        return TEETH_TO_MODEL.get(n, ''), n
    raise ValueError('Invalid reference label: ' + str(value))


def load_labels(path):
    lookup = {}
    if path is None:
        return lookup
    with path.open(encoding='utf-8-sig', newline='') as fh:
        r = csv.DictReader(fh)
        if not {'file','label'}.issubset(r.fieldnames or []):
            raise ValueError('Label CSV needs columns: file,label')
        for row in r:
            key = row['file'].replace('\\', '/').strip().lower()
            if not key:
                continue
            val = parse_ref(row['label'])
            if key in lookup and lookup[key] != val:
                raise ValueError('Conflicting labels for ' + key)
            lookup[key] = val
    return lookup


def infer_label(path, root, labels):
    rel = path.name if root.is_file() else path.relative_to(root).as_posix()
    lower_rel = rel.lower()
    if lower_rel in labels:
        return (*labels[lower_rel], 'labels_csv')
    if path.name.lower() in labels:
        return (*labels[path.name.lower()], 'labels_csv_filename')
    # Prefer an exact class directory (B/, C/, D/, E/); never infer from internal
    # parts of words such as 'background', 'data', or 'exposure'.
    if not root.is_file():
        for part in path.relative_to(root).parts[:-1][::-1]:
            if part.upper() in REFERENCE_TEETH:
                return part.upper(), REFERENCE_TEETH[part.upper()], 'folder'
    name = path.stem.upper()
    m = re.match(r'^([BCDE])(?=$|[\s_\-.]|\d)', name)
    if m:
        model = m.group(1)
        return model, REFERENCE_TEETH[model], 'filename_prefix'
    return '', None, 'unlabeled'


def estimate_preblur(blurred, th):
    # Same algorithm as gear_threshold_sweep.estimate, except that the
    # 9x9 Gaussian blur is computed once per image, not once per threshold.
    _, binary = cv2.threshold(blurred, int(th), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('No foreground contour')
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1000:
        raise ValueError('Foreground contour too small')
    mom = cv2.moments(contour)
    if mom['m00'] == 0:
        raise ValueError('Zero foreground contour area')
    center = (mom['m10']/mom['m00'], mom['m01']/mom['m00'])
    radial = angle_radius_signal(contour, center)
    smoothed = circular_smooth(radial, 3)
    profile = smoothed - circular_smooth(smoothed, 150)
    spec = np.abs(np.fft.rfft(profile))
    band = np.arange(12, 61)
    ordered = band[np.argsort(spec[band])[::-1]]
    best, second = int(ordered[0]), int(ordered[1])
    return best, float(spec[best]/max(spec[second],1e-9))


def attempt(img, threshold):
    start = time.perf_counter()
    try:
        count, ratio = estimate_preblur(img, threshold)
        return {'count':count,'ratio':ratio,'error':'',
                'seconds':time.perf_counter()-start}
    except (ValueError, cv2.error, IndexError, FloatingPointError) as ex:
        return {'count':None,'ratio':None,'error':str(ex),
                'seconds':time.perf_counter()-start}


def stable_select(scan, thresholds, min_run=2):
    groups, current = [], []
    for th, entry in zip(thresholds,scan):
        if entry['count'] is not None and (not current or entry['count']==current[-1][1]['count']):
            current.append((th,entry))
        else:
            if current:
                groups.append(current)
            current = [(th,entry)] if entry['count'] is not None else []
    if current:
        groups.append(current)
    if not groups:
        return None, None, 0, None, 'no valid threshold'
    def score(group):
        ratios = [max(0.0, x[1]['ratio']) for x in group]
        return (len(group), float(np.median(np.log1p(ratios))))
    best = max(groups,key=score)
    mid_th, mid = best[len(best)//2]
    if len(best)<min_run:
        return None,None,len(best),None,'no stable interval'
    return mid['count'],mid_th,len(best),mid['ratio'],''


def main():
    ap = argparse.ArgumentParser(description='Batch validation on independent original images')
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', default=Path('batch_results'), type=Path)
    ap.add_argument('--labels', type=Path, help='Optional CSV: file,label')
    ap.add_argument('--limit', type=int, default=0, help='0: all images')
    ap.add_argument('--start',type=int,default=30)
    ap.add_argument('--stop',type=int,default=90)
    ap.add_argument('--step',type=int,default=5)
    args = ap.parse_args()
    if args.step<=0 or args.start>=args.stop or args.limit<0:
        ap.error('Invalid range/limit')
    paths = ([args.input] if args.input.is_file() else
             sorted(p for p in args.input.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        ap.error('No images under --input')
    labels = load_labels(args.labels)
    args.output.mkdir(parents=True,exist_ok=True)
    thresholds=list(range(args.start,args.stop+1,args.step))
    rows=[]; label_rows=[]
    for i,p in enumerate(paths,1):
        rel=p.name if args.input.is_file() else p.relative_to(args.input).as_posix()
        model,ref,source=infer_label(p,args.input,labels)
        label_rows.append({'file':rel,'label':model or '', 'label_source':source})
        try:
            gray=load_gray(p)
            tic=time.perf_counter()
            blurred=cv2.GaussianBlur(gray,(9,9),0)
            blur_seconds=time.perf_counter()-tic
            fixed=attempt(blurred,50)
            t_otsu,_=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            t_otsu=int(round(t_otsu))
            otsu=attempt(blurred,t_otsu)
            tic=time.perf_counter()
            scanned=[attempt(blurred,th) for th in thresholds]
            select_seconds=time.perf_counter()-tic+blur_seconds
            s_count,s_t,s_run,s_ratio,s_error=stable_select(scanned,thresholds)
            methods=[('Fixed50',fixed['count'],50,'',fixed['ratio'],fixed['seconds']+blur_seconds,fixed['error']),
                     ('Otsu',otsu['count'],t_otsu,'',otsu['ratio'],otsu['seconds']+blur_seconds,otsu['error']),
                     ('StableBand',s_count,s_t,s_run,s_ratio,select_seconds,s_error)]
        except Exception as exc:
            methods=[(method,None,None,'',None,None,type(exc).__name__+': '+str(exc))
                     for method in ('Fixed50','Otsu','StableBand')]
        results={}
        for method,pred,threshold,run,ratio,seconds,error in methods:
            results[method]=pred
            rows.append({'file':rel,'label_source':source,'reference_model':model,'reference_teeth':'' if ref is None else ref,
                         'method':method,'predicted_teeth':'' if pred is None else pred,
                         'predicted_model':TEETH_TO_MODEL.get(pred,'UNKNOWN') if pred is not None else 'FAILED',
                         'correct':'' if ref is None else int(pred==ref),
                         'threshold':'' if threshold is None else threshold,
                         'stable_run':run,
                         'peak_ratio':'' if ratio is None else round(float(ratio),3),
                         'seconds':'' if seconds is None else round(seconds,4),
                         'error':error})
        print(f'[{i}/{len(paths)}] {rel} | GT={model or "?"} | '
              f'Fixed50={results["Fixed50"]} Otsu={results["Otsu"]} StableBand={results["StableBand"]}')
    write_csv(args.output/'batch_details.csv',FIELDS,rows)
    write_csv(args.output/'label_audit.csv',['file','label','label_source'],label_rows)
    methods=['Fixed50','Otsu','StableBand']
    summary=[]
    for m in methods:
        arr=[r for r in rows if r['method']==m]
        scored=[r for r in arr if r['correct']!='']
        correct=sum(r['correct'] for r in scored)
        summary.append({'method':m,'images_processed':len(arr),
                        'images_with_ground_truth':len(scored),'correct':correct,
                        'accuracy_percent':round(100*correct/len(scored),2) if scored else '',
                        'average_seconds_per_image':round(float(np.mean([r['seconds'] for r in arr if r['seconds']!=''])),4) if any(r['seconds']!='' for r in arr) else '',
                        'failures_or_rejections':sum(r['predicted_teeth']=='' for r in arr)})
    write_csv(args.output/'batch_summary.csv',
              ['method','images_processed','images_with_ground_truth','correct',
               'accuracy_percent','average_seconds_per_image','failures_or_rejections'],summary)
    for s in summary:
        print(f"SUMMARY {s['method']}: {s['correct']}/{s['images_with_ground_truth']} "
              f"labeled originals correct, avg {s['average_seconds_per_image']} s/image")
    class_rows=[]
    for m in methods:
        for cls in ('B','C','D','E'):
            subset=[r for r in rows if r['method']==m and r['reference_model']==cls]
            correct=sum(int(r['correct']) for r in subset if r['correct']!='')
            class_rows.append({'method':m,'class':cls,'total':len(subset),
                               'correct':correct,
                               'accuracy_percent':round(100*correct/len(subset),2) if subset else ''})
    write_csv(args.output/'per_class_summary.csv',
              ['method','class','total','correct','accuracy_percent'],class_rows)
    unmatched=sum(r['label_source']=='unlabeled' for r in label_rows)
    if unmatched:
        print(f'WARNING: {unmatched} images have no reference label; check label_audit.csv. '
              'Accuracy excludes those images. You can supply --labels labels.csv.')
    print('Files saved to:',args.output.resolve())

if __name__=='__main__':
    main()
