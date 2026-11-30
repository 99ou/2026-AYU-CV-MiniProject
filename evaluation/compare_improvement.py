"""Paired before/after comparison; only combine results from identical data."""
import argparse,json
from pathlib import Path
import numpy as np
from core import read_csv,write_csv

def compare(before,after,method,output,after_method=None):
    before,after=Path(before),Path(after);out=Path(output)
    if out.exists():raise ValueError('Output exists')
    a=json.loads((before/'summary.json').read_text());b=json.loads((after/'summary.json').read_text())
    for key in ('cohort_hash','data_hash','split','purpose','failure_threshold','std_ddof','empty_policy'):
        if a.get(key)!=b.get(key):raise ValueError(f'Incomparable results: {key}')
    arows={r['image_id']:r for r in read_csv(before/'per_image.csv') if r['method']==method}
    brows={r['image_id']:r for r in read_csv(after/'per_image.csv') if r['method']==(after_method or method)}
    if not arows or arows.keys()!=brows.keys():raise ValueError('Missing method or mismatched image IDs')
    rows=[]
    for key,x in arows.items():
        y=brows[key];r=dict(image_id=key)
        for metric in ('iou','dice'):
            r[metric+'_before']=float(x[metric]);r[metric+'_after']=float(y[metric]);r[metric+'_delta']=float(y[metric])-float(x[metric])
        r['failed_before']=int(x['failed']);r['failed_after']=int(y['failed']);rows.append(r)
    result={'purpose':a['purpose'],'split':a['split'],'method_before':method,'method_after':after_method or method,'n':len(rows),'iou_mean_delta':float(np.mean([r['iou_delta'] for r in rows])),'dice_mean_delta':float(np.mean([r['dice_delta'] for r in rows])),'failures_before':sum(r['failed_before'] for r in rows),'failures_after':sum(r['failed_after'] for r in rows),'failures_resolved':sum(r['failed_before']==1 and r['failed_after']==0 for r in rows),'new_failures':sum(r['failed_before']==0 and r['failed_after']==1 for r in rows),'note':'Paired differences only; no statistical significance or causal claim.'}
    for metric in ('iou','dice'):
        result[metric+'_mean_before']=float(np.mean([r[metric+'_before'] for r in rows]))
        result[metric+'_mean_after']=float(np.mean([r[metric+'_after'] for r in rows]))
    result['failure_rate_before']=result['failures_before']/len(rows)
    result['failure_rate_after']=result['failures_after']/len(rows)
    out.mkdir(parents=True);write_csv(out/'paired_comparison.csv',rows);(out/'improvement.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--before',required=True);p.add_argument('--after',required=True);p.add_argument('--method',required=True);p.add_argument('--after-method');p.add_argument('--output',required=True)
    a=p.parse_args();compare(a.before,a.after,a.method,a.output,a.after_method)
