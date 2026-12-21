"""Paired YuNet/SFace image ablation on an explicitly supplied, consented manifest.

No application database access. No downloads. Thresholds must be selected on
validation before test. The output is raw per-image/per-variant evidence.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from vision.face_recognizer import FaceRecognitionEngine
from vision.preprocess import ImagePreprocessor

VARIANTS=('raw','gamma','clahe','adaptive')


def transform(image,variant,processor):
    if variant=='raw': return image.copy()
    if variant=='adaptive': return processor.enhance_illumination(image)[0]
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB); light,a,b=cv2.split(lab)
    if variant=='gamma':
        # Use the same adaptive gamma formula, alone, with no CLAHE.
        from config import ADAPTIVE_GAMMA_MIN,ADAPTIVE_GAMMA_MAX,LOW_LIGHT_LUMINANCE_THRESHOLD
        mean=float(light.mean())
        gamma=max(ADAPTIVE_GAMMA_MIN,min(ADAPTIVE_GAMMA_MAX,math.log(.5)/math.log(max(mean/255,.05)))) if mean<LOW_LIGHT_LUMINANCE_THRESHOLD else 1.
        light=cv2.LUT(light,processor._get_gamma_lut(gamma))
    elif variant=='clahe': light=processor.clahe.apply(light)
    else: raise ValueError('Unknown ablation variant')
    return cv2.cvtColor(cv2.merge((light,a,b)),cv2.COLOR_LAB2BGR)


def match_boxes(predicted,truth):
    candidates=[]
    for i,p in enumerate(predicted):
        a=p['box']
        for j,gt in enumerate(truth):
            b=gt['box']; intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
            if union>0 and intersection/union>=.5: candidates.append((intersection/union,i,j))
    matches={}; used=set()
    for _,i,j in sorted(candidates,reverse=True):
        if i not in matches and j not in used: matches[i]=j; used.add(j)
    return matches


def run(manifest,thresholds,output):
    manifest,thresholds,output=map(Path,(manifest,thresholds,output))
    records=[json.loads(line) for line in manifest.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not records:
        raise ValueError('CHƯA ĐO — manifest chưa có ảnh/ground truth được cho phép.')
    settings=json.loads(thresholds.read_text(encoding='utf-8-sig'))
    if settings.get('status')!='validated' or settings.get('selected_on')!='validation':
        raise ValueError('CHƯA ĐO — cần ngưỡng đã chọn trên validation và status=validated.')
    threshold=float(settings['cosine_threshold'])
    if not -1 <= threshold <= 1: raise ValueError('Ngưỡng cosine không hợp lệ.')
    groups={}
    for r in records:
        if r['split'] not in ('gallery','validation','test'): raise ValueError('split không hợp lệ.')
        key=r['capture_session']
        groups.setdefault(key,set()).add(r['split'])
        if len(groups[key])>1: raise ValueError('Leakage: một phiên quay thuộc nhiều split.')
    engine=FaceRecognitionEngine(cosine_threshold=threshold); processor=ImagePreprocessor()
    fields=['image_id','capture_session','split','variant','cosine_threshold','gt_faces','detected_faces',
            'detected_gt_faces','false_positive_faces','wrong_identity','unknown_faces','latency_ms','images_per_second']
    with output.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for variant in VARIANTS:
            gallery={}
            for r in records:
                if r['split']!='gallery': continue
                image=cv2.imread(str(manifest.parent/r['path']))
                if image is None: raise ValueError(f"Không đọc được ảnh: {r['path']}")
                image=transform(image,variant,processor); faces=engine.detect_faces(image)
                if len(faces)!=1 or len(r['faces'])!=1: raise ValueError('Ảnh gallery phải có đúng một mặt.')
                _,embedding=engine.align_and_extract(image,faces[0]['raw'])
                pid=r['faces'][0]['student_id']
                gallery.setdefault(pid,{'full_name':pid,'embeddings':[]})['embeddings'].append(embedding)
            if not gallery: raise ValueError('Cần ảnh gallery riêng, không dùng ảnh test làm gallery.')
            for r in records:
                if r['split']=='gallery': continue
                image=cv2.imread(str(manifest.parent/r['path']))
                if image is None: raise ValueError(f"Không đọc được ảnh: {r['path']}")
                start=time.perf_counter(); enhanced=transform(image,variant,processor)
                faces=engine.detect_faces(enhanced); matches=match_boxes(faces,r['faces'])
                unknown=wrong=0
                for i,face in enumerate(faces):
                    _,embedding=engine.align_and_extract(enhanced,face['raw'])
                    pid,_,_=engine.match_embedding(embedding,gallery)
                    if i in matches:
                        gt=r['faces'][matches[i]]['student_id']
                        unknown+=int(pid is None)
                        wrong+=int(pid is not None and pid!=gt)
                elapsed=time.perf_counter()-start
                writer.writerow(dict(image_id=r['image_id'],capture_session=r['capture_session'],split=r['split'],variant=variant,
                    cosine_threshold=threshold,gt_faces=len(r['faces']),detected_faces=len(faces),detected_gt_faces=len(matches),
                    false_positive_faces=len(faces)-len(matches),wrong_identity=wrong,unknown_faces=unknown,
                    latency_ms=elapsed*1000,images_per_second=1/elapsed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--thresholds',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    try: run(args.manifest,args.thresholds,args.output)
    except (ValueError,KeyError,OSError) as exc: parser.exit(2,str(exc)+'\n')


if __name__=='__main__': main()
