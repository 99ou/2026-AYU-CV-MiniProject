"""Score three methods on exactly the same frozen validation/test set."""
import argparse,json,re,shutil,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from core import TAGS, load_rows, data_hash, load_annotations, index_predictions, cohort_hash, mask_file, inside, scores, write_csv
from figures import make_figure

def resolve(config_file,value):
    p=Path(value);return p if p.is_absolute() else config_file.parent/p

def checked_run(path,rows,digest,purpose,device=None):
    run=json.loads(Path(path).read_text())
    if run.get('cohort_hash')!=cohort_hash(rows) or run.get('data_hash')!=digest or run.get('split')!=rows[0]['split']:raise ValueError('Timing report uses different data/split')
    if run.get('purpose')!=purpose:raise ValueError('Do not mix demonstration and actual results')
    if device and run.get('device')!=device:raise ValueError('CPU timing must use device=cpu')
    ms=run.get('mean_ms')
    if not isinstance(ms,(int,float)) or not np.isfinite(ms) or ms<0:raise ValueError('Invalid measured time')
    if run.get('n')!=len(rows) or run.get('batch_size')!=1:raise ValueError('Invalid timing count or batch size')
    for key in ('std_ms',):
        v=run.get(key)
        if not isinstance(v,(int,float)) or not np.isfinite(v) or v<0:raise ValueError('Invalid timing statistic')
    return run

def evaluate(data,split,config_path,output,annotations=None):
    data=Path(data);cfg_path=Path(config_path).resolve();out=Path(output)
    if out.exists():raise ValueError('Output exists; use a new directory')
    cfg=json.loads(cfg_path.read_text());methods=cfg.get('methods',[])
    purpose=cfg.get('purpose','actual')
    if purpose not in ('actual','synthetic_validation'):raise ValueError('Invalid purpose')
    if len(methods)!=3 or len({m['name'] for m in methods})!=3:raise ValueError('Exactly three distinct methods required')
    names=[m['name'] for m in methods]
    if any(not re.fullmatch(r'[A-Za-z0-9_-]{1,26}',n) for n in names):raise ValueError('Use 1-26 ASCII letters/digits/underscores/hyphens for names')
    reference=cfg.get('case_reference',names[0])
    if reference not in names:raise ValueError('Unknown case reference method')
    rows=load_rows(data,split);ids=[r['image_id'] for r in rows];digest=data_hash(data,rows)
    tags=load_annotations(annotations,set(ids))
    predictions={};runs={};gpu_runs={};warnings=[]
    for m in methods:
        name=m['name'];predictions[name]=index_predictions(resolve(cfg_path,m['predictions']),ids)
        if m.get('cpu_run'):
            runs[name]=checked_run(resolve(cfg_path,m['cpu_run']),rows,digest,purpose,'cpu')
            # Timing must describe these very predictions, not another checkpoint.
            from benchmark import prediction_digest
            if runs[name].get('prediction_hash')!=prediction_digest(predictions[name],ids):raise ValueError(f'Timing/prediction mismatch: {name}')
        if m.get('gpu_run'):
            g=checked_run(resolve(cfg_path,m['gpu_run']),rows,digest,purpose)
            if g['device'] not in ('cuda','mps'):raise ValueError('GPU run must use cuda or mps')
            if name not in runs or g['model_signature']!=runs[name]['model_signature']:raise ValueError('GPU timing requires same model as CPU run')
            gpu_runs[name]=g
    conditions=['host','platform','processor','scope','threads','batch_size','warmup','repeats']
    if runs:
        sample=next(iter(runs.values()))
        for run in runs.values():
            if any(run.get(k)!=sample.get(k) for k in conditions):raise ValueError('CPU timings are not comparable: different host or protocol')
    for name in names:
        if name not in runs:warnings.append(f'{name}: CPU time/parameter count not measured; left blank')
    per_image=[];lookup={};targets={}
    for row in rows:
        key=row['image_id'];gt=mask_file(inside(data,row['mask_path']));targets[key]=gt
        for name in names:
            pred=mask_file(predictions[name][key]);s=scores(pred,gt)
            result=dict(image_id=key,method=name,split=split,**s,**{t:tags.get(key,{}).get(t,'') for t in TAGS})
            per_image.append(result);lookup[(key,name)]=s
    summary=[]
    for name in names:
        values=[r for r in per_image if r['method']==name];run=runs.get(name,{})
        entry=dict(method=name,n=len(values),iou_mean=float(np.mean([r['iou'] for r in values])),iou_std=float(np.std([r['iou'] for r in values])),dice_mean=float(np.mean([r['dice'] for r in values])),dice_std=float(np.std([r['dice'] for r in values])),failure_count=sum(r['failed'] for r in values),failure_rate=float(np.mean([r['failed'] for r in values])),cpu_ms=run.get('mean_ms',''),cpu_ms_std=run.get('std_ms',''),gpu_ms=gpu_runs.get(name,{}).get('mean_ms',''),gpu_device=gpu_runs.get(name,{}).get('device',''),total_parameters=run.get('total_parameters',''),trainable_parameters=run.get('trainable_parameters',''))
        for key in ('total_parameters','trainable_parameters'):
            if entry[key] is None:entry[key]=''
        summary.append(entry)
    failures=[]
    for name in names:
        for tag in TAGS:
            known=[r for r in per_image if r['method']==name and r[tag] in ('0','1')]
            present=[r for r in known if r[tag]=='1']
            failures.append(dict(method=name,type=tag,annotated_images=len(known),type_images=len(present),failed_images=sum(r['failed'] for r in present),failure_rate=sum(r['failed'] for r in present)/len(present) if present else ''))
    # Consistent case selection: same three-method comparison for each selected image.
    success=sorted((key for key in ids if lookup[(key,reference)]['iou']>=0.65),key=lambda k:(-lookup[(k,reference)]['iou'],k))[:3]
    failure=sorted((key for key in ids if lookup[(key,reference)]['iou']<0.65),key=lambda k:(lookup[(k,reference)]['iou'],k))[:3]
    for kind,keys in [('success',success),('failure',failure)]:
        if len(keys)<3:warnings.append(f'Only {len(keys)} {kind} cases for {reference}; no cases fabricated')
    out.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    try:
        write_csv(temp/'per_image.csv',per_image);write_csv(temp/'comparison.csv',summary);write_csv(temp/'failure_types.csv',failures)
        write_csv(temp/'annotation_template.csv',[dict(image_id=k,**{t:'' for t in TAGS},notes='') for k in ids])
        (temp/'figures').mkdir()
        byid={r['image_id']:r for r in rows}
        for kind,keys in [('success',success),('failure',failure)]:
            for key in keys:
                with Image.open(inside(data,byid[key]['image_path'])) as im:rgb=im.convert('RGB')
                make_figure(temp/'figures'/f'{kind}_{key}.png',key,rgb,targets[key],{n:mask_file(predictions[n][key]) for n in names},{n:lookup[(key,n)] for n in names},kind,purpose!='actual')
        report={'purpose':purpose,'split':split,'cohort_hash':cohort_hash(rows),'data_hash':digest,'failure_threshold':0.65,'std_ddof':0,'aggregation':'unweighted mean of per-image scores; ordinary IoU, not thresholded ISIC score','empty_policy':'both empty=1; only one empty=0','methods':summary,'case_reference':reference,'cases':{'success':success,'failure':failure},'warnings':warnings,'complete_cpu_comparison':len(runs)==3}
        (temp/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        lines=['# '+('SYNTHETIC DEMO - NOT MODEL RESULTS' if purpose!='actual' else 'Segmentation evaluation'),'',f'Split: {split}; n=300; ordinary per-image IoU/Dice; population standard deviation.','', '| Method | IoU mean ± std | Dice mean ± std | Failures | CPU ms | GPU ms | Total params | Trainable params |','|---|---|---|---|---|---|---|---|']
        for r in summary:
            lines.append(f'| {r["method"]} | {r["iou_mean"]:.4f} ± {r["iou_std"]:.4f} | {r["dice_mean"]:.4f} ± {r["dice_std"]:.4f} | {r["failure_count"]}/300 | {r["cpu_ms"] if r["cpu_ms"]!="" else "Not measured"} | {r["gpu_ms"] if r["gpu_ms"]!="" else "Not measured"} | {r["total_parameters"]} | {r["trainable_parameters"]} |')
        lines+=['',f'Cases selected by {reference}: highest 3 successes and lowest 3 failures (IoU < 0.65).','Failure tags are human annotations of observed conditions, not proven causal explanations.','']+['- '+w for w in warnings]
        (temp/'report.md').write_text('\n'.join(lines),encoding='utf-8');temp.rename(out)
    except BaseException:shutil.rmtree(temp,ignore_errors=True);raise
    print(f'Evaluation saved: {out}');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--annotations')
    a=p.parse_args();evaluate(a.data,a.split,a.config,a.output,a.annotations)
