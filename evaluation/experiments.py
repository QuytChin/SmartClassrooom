"""Consent-based experiment templates and summaries; never reads the application DB.

python -m evaluation.experiments init --directory experiments
python -m evaluation.experiments summarize --csv experiments/trials.csv
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

FIELDS = ['trial_id','person_id','capture_session','split','condition','lighting','distance_m',
          'glasses','cosine_threshold','pad_policy','identity_correct','pad_accept','final_accept',
          'gt_faces','detected_gt_faces','wrong_identity','unknown_faces','latency_ms',
          'processed_frames','processing_seconds','notes']
CONDITIONS = ('genuine','impostor','print','screen','replay')


def rate(values):
    return {'value':sum(values)/len(values) if values else None,'n':len(values)}


def flag(row,key):
    value=row.get(key,'').strip()
    if value not in ('','0','1'):
        raise ValueError(f'{key} phải là 0, 1 hoặc để trống khi chưa đo.')
    return int(value) if value else None


def summarize(rows):
    rows=list(rows)
    if not rows:
        return {'status':'CHƯA ĐO','attempts':0}
    ids=[r['trial_id'] for r in rows]
    if any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('trial_id phải có giá trị và không trùng.')
    for row in rows:
        if row['condition'] not in CONDITIONS or row['split'] not in ('validation','test'):
            raise ValueError('condition hoặc split không hợp lệ.')
        if not row.get('person_id') or not row.get('capture_session'):
            raise ValueError('Cần mã người ẩn danh và mã phiên quay.')
        for key in ('identity_correct','pad_accept','final_accept'): flag(row,key)
        for key in ('gt_faces','detected_gt_faces','wrong_identity','unknown_faces','latency_ms','processed_frames','processing_seconds'):
            if row.get(key,''):
                import math
                value=float(row[key])
                if not math.isfinite(value) or value<0: raise ValueError(f'{key} không hợp lệ.')
    groups={}
    for row in rows:
        splits=groups.setdefault((row['person_id'],row['capture_session']),set())
        splits.add(row['split'])
        if len(splits)>1: raise ValueError('Một người/phiên quay bị chia sang validation và test.')
    results={}
    for split in ('validation','test'):
        selected=[r for r in rows if r['split']==split]
        if not selected: continue
        genuine=[r for r in selected if r['condition']=='genuine']
        impostors=[r for r in selected if r['condition']=='impostor']
        final=lambda rs:[flag(r,'final_accept') for r in rs if flag(r,'final_accept') is not None]
        pad=lambda rs:[flag(r,'pad_accept') for r in rs if flag(r,'pad_accept') is not None]
        gt=sum(float(r['gt_faces']) for r in selected if r.get('gt_faces') and r.get('detected_gt_faces'))
        tp=sum(float(r['detected_gt_faces']) for r in selected if r.get('gt_faces') and r.get('detected_gt_faces'))
        if tp>gt: raise ValueError('Số GT được phát hiện vượt tổng GT.')
        latencies=sorted(float(r['latency_ms']) for r in selected if r.get('latency_ms'))
        seconds=sum(float(r['processing_seconds']) for r in selected if r.get('processing_seconds') and r.get('processed_frames'))
        frames=sum(float(r['processed_frames']) for r in selected if r.get('processing_seconds') and r.get('processed_frames'))
        identity_rows=[r for r in selected if r.get('detected_gt_faces') and r.get('unknown_faces') and r.get('wrong_identity')]
        identity_denominator=sum(float(r['detected_gt_faces']) for r in identity_rows)
        unknown=sum(float(r['unknown_faces']) for r in identity_rows)
        wrong=sum(float(r['wrong_identity']) for r in identity_rows)
        results[split]={'attempts':len(selected),'FAR_final_impostor':rate(final(impostors)),
            'FRR_final_genuine':rate([1-v for v in final(genuine)]),
            'identity_error_genuine':rate([1-flag(r,'identity_correct') for r in genuine if flag(r,'identity_correct') is not None]),
            'PAD_BPCER':rate([1-v for v in pad(genuine)]),
            'PAD_APCER_by_attack':{c:rate(pad([r for r in selected if r['condition']==c])) for c in ('print','screen','replay')},
            'detection_recall':tp/gt if gt else None,
            'unknown_faces':sum(float(r['unknown_faces']) for r in selected if r.get('unknown_faces')),
            'wrong_identity_faces':sum(float(r['wrong_identity']) for r in selected if r.get('wrong_identity')),
            'unknown_rate':unknown/identity_denominator if identity_denominator else None,
            'wrong_identity_rate':wrong/identity_denominator if identity_denominator else None,
            'latency_median_ms':median(latencies) if latencies else None,
            'latency_p95_ms':latencies[max(0,__import__('math').ceil(.95*len(latencies))-1)] if latencies else None,
            'processing_FPS':frames/seconds if seconds else None}
    return {'status':'RECORDED_INPUT_ONLY','results':results}


def initialize(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    with (directory/'trials.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        csv.DictWriter(stream,fieldnames=FIELDS).writeheader()
    (directory/'images.jsonl').write_text('',encoding='utf-8')
    (directory/'thresholds.json').write_text(json.dumps({'status':'CHƯA ĐO','selected_on':'validation',
        'cosine_threshold':None},ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    init=sub.add_parser('init'); init.add_argument('--directory',type=Path,required=True)
    summary=sub.add_parser('summarize'); summary.add_argument('--csv',type=Path,required=True)
    record=sub.add_parser('record'); record.add_argument('--csv',type=Path,required=True)
    record.add_argument('--json',required=True,help='Một JSON object có các cột của trials.csv')
    args=parser.parse_args()
    if args.action=='init':
        initialize(args.directory); print('CHƯA ĐO — đã tạo template, không tạo kết quả giả.')
    else:
        with args.csv.open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
        if args.action=='record':
            row={k:'' for k in FIELDS}; payload=json.loads(args.json)
            if set(payload)-set(FIELDS): parser.error('Có cột không được hỗ trợ.')
            row.update({k:str(v) for k,v in payload.items()}); summarize([*rows,row])
            with args.csv.open('a',encoding='utf-8',newline='') as stream: csv.DictWriter(stream,fieldnames=FIELDS).writerow(row)
        else:
            print(json.dumps(summarize(rows),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
