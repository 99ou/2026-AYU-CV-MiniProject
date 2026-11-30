"""Synthetic prediction validation on real val images. These are NOT model results."""
import argparse,json,sys,shutil
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from evaluate import evaluate
from compare_improvement import compare
from benchmark import benchmark

class Dummy:
    signature={'kind':'synthetic_constant_zero_for_testing'}
    total_parameters=None;trainable_parameters=None
    def predict(self,rgb):return np.zeros((256,256),np.uint8)
    def sync(self):pass

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.output).resolve()
    if root.exists():raise ValueError('Choose new output')
    root.mkdir(parents=True);rows=load_rows(a.data,'val')
    for name in ('demo_classical','demo_unet','demo_deeplab'):(root/name).mkdir()
    expected={name:[] for name in ('demo_classical','demo_unet','demo_deeplab')}
    annotations=[]
    for i,r in enumerate(rows):
        gt=mask_file(Path(a.data)/r['mask_path'])
        mocks={'demo_classical':gt if i%2==0 else np.zeros_like(gt),'demo_unet':gt,'demo_deeplab':np.zeros_like(gt)}
        for name,mask in mocks.items():
            Image.fromarray(mask.astype(np.uint8)*255).save(root/name/f'{r["image_id"]}_pred.png');expected[name].append(scores(mask,gt))
        annotations.append(dict(image_id=r['image_id'],hair='1' if i%2 else '0',low_contrast='',shadow='',small_lesion='',notes='SYNTHETIC TAG FOR TEST ONLY'))
    cfg={'purpose':'synthetic_validation','case_reference':'demo_classical','methods':[{'name':n,'predictions':n} for n in expected]}
    (root/'config.json').write_text(json.dumps(cfg));write_csv(root/'annotations.csv',annotations)
    report=evaluate(a.data,'val',root/'config.json',root/'before',root/'annotations.csv')
    assert len(list((root/'before/figures').glob('*.png')))==6
    for r in report['methods']:
        values=expected[r['method']]
        np.testing.assert_allclose(r['dice_mean'],np.mean([x['dice'] for x in values]))
        assert r['cpu_ms']=='' and r['total_parameters']==''
    assert report['methods'][0]['dice_mean']==0.5 and report['methods'][0]['dice_std']==0.5
    types=read_csv(root/'before/failure_types.csv');hair=next(r for r in types if r['method']=='demo_classical' and r['type']=='hair')
    assert int(hair['failed_images'])==150 and float(hair['failure_rate'])==1
    for i,r in enumerate(rows[:20]):
        gt=mask_file(Path(a.data)/r['mask_path']);Image.fromarray(gt.astype(np.uint8)*255).save(root/'demo_classical'/f'{r["image_id"]}_pred.png')
    evaluate(a.data,'val',root/'config.json',root/'after')
    improvement=compare(root/'before',root/'after','demo_classical',root/'improvement')
    assert improvement['failures_resolved']==10 and improvement['new_failures']==0
    # End-to-end measured timing, without pretending dummy timing is a real model result.
    timed=benchmark(a.data,'val',Dummy(),'cpu',root/'dummy_run',warmup=1,repeats=2,purpose='synthetic_validation')
    cfg['methods'][2].update(predictions='dummy_run/predictions',cpu_run='dummy_run/run.json')
    (root/'timed_config.json').write_text(json.dumps(cfg))
    timed_report=evaluate(a.data,'val',root/'timed_config.json',root/'timed_evaluation')
    assert timed_report['methods'][2]['cpu_ms']>=0
    runpath=root/'dummy_run/run.json';original=json.loads(runpath.read_text());changed=dict(original);changed['split']='test';runpath.write_text(json.dumps(changed))
    try:evaluate(a.data,'val',root/'timed_config.json',root/'must_not_exist')
    except ValueError:pass
    else:raise AssertionError('Mismatched timing accepted')
    assert not (root/'must_not_exist').exists();runpath.write_text(json.dumps(original))
    # Prediction integrity check catches stale run metadata.
    first=rows[0]['image_id'];p=root/'dummy_run/predictions'/f'{first}_pred.png';Image.fromarray(np.full((256,256),255,np.uint8)).save(p)
    try:evaluate(a.data,'val',root/'timed_config.json',root/'must_not_exist')
    except ValueError:pass
    else:raise AssertionError('Stale timing accepted')
    Image.fromarray(np.zeros((256,256),np.uint8)).save(p)
    (root/'validation.json').write_text(json.dumps({'purpose':'synthetic_validation','images':300,'metrics_and_population_std':'PASS','six_case_figures':'PASS','annotation_counts':'PASS','improvement_pairing':'PASS','measured_timing_ingestion':'PASS','mismatched_split_and_stale_timing_rejected':'PASS'},indent=2))
    print('INTEGRATION CHECK PASSED; all predictions here are synthetic')
if __name__=='__main__':main()
