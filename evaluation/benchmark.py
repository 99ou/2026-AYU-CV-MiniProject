"""Uniform batch-one inference timing on prepared RGB images; does not train models."""
import argparse,hashlib,importlib.util,json,platform,shutil,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
from core import load_rows,inside,binary,mask_file,cohort_hash,data_hash,write_csv
MEAN=np.array([0.485,0.456,0.406],dtype=np.float32)
STD=np.array([0.229,0.224,0.225],dtype=np.float32)
SCOPE='prepared_RGB_256_to_binary_mask; includes_method_preprocessing_inference_postprocessing_transfers; excludes_shared_resize_file_IO_metrics'

def prediction_digest(paths,ids):
    h=hashlib.sha256()
    for key in ids:h.update(key.encode());h.update(mask_file(paths[key]).tobytes())
    return h.hexdigest()

class SMPPredictor:
    def __init__(self,architecture,checkpoint,device='cpu',frozen_encoder=False):
        import torch
        import segmentation_models_pytorch as smp
        if architecture not in ('unet','deeplabv3plus'):raise ValueError('Unknown architecture')
        constructor=smp.Unet if architecture=='unet' else smp.DeepLabV3Plus
        self.model=constructor(encoder_name='resnet34',encoder_weights=None,in_channels=3,classes=1,activation=None)
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if isinstance(state,dict) and 'model_state_dict' in state:state=state['model_state_dict']
        elif isinstance(state,dict) and 'state_dict' in state:state=state['state_dict']
        if not isinstance(state,dict) or not state:raise ValueError('Expected a nonempty state_dict checkpoint')
        if all(k.startswith('module.') for k in state):state={k[7:]:v for k,v in state.items()}
        self.model.load_state_dict(state,strict=True)
        if frozen_encoder:
            for p in self.model.encoder.parameters():p.requires_grad_(False)
        self.total_parameters=sum(p.numel() for p in self.model.parameters())
        self.trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.device=torch.device(device);self.model.to(self.device).eval()
        self.signature={'architecture':architecture,'encoder':'resnet34','checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),'frozen_encoder':frozen_encoder}
    def sync(self):
        import torch
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        elif self.device.type=='mps':torch.mps.synchronize()
    def predict(self,rgb):
        import torch
        x=np.ascontiguousarray(((rgb.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1))
        with torch.inference_mode():
            logits=self.model(torch.from_numpy(x)[None].to(self.device))
            if tuple(logits.shape)!=(1,1,256,256):raise ValueError('Expected 1x1x256x256 output')
            return (logits.sigmoid()[0,0]>=0.5).cpu().numpy()

class ClassicalPredictor:
    def __init__(self,module_path,params=None):
        module_path=Path(module_path)
        spec=importlib.util.spec_from_file_location('classical_team_module',module_path.resolve())
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        if not hasattr(module,'segment') or not hasattr(module,'DEFAULT'):raise ValueError('Expected segment(bgr, params) and DEFAULT')
        self.segment=module.segment
        supplied=json.loads(Path(params).read_text()) if params else {}
        if set(supplied)-set(module.DEFAULT):raise ValueError('Unknown classical parameter keys')
        self.params={**module.DEFAULT,**supplied}
        self.signature={'module_sha256':hashlib.sha256(module_path.read_bytes()).hexdigest(),'params':self.params}
        self.total_parameters=None;self.trainable_parameters=None
    def sync(self):pass
    def predict(self,rgb):return self.segment(np.ascontiguousarray(rgb[:,:,::-1]),self.params)

def benchmark(data,split,predictor,device,out,threads=1,warmup=10,repeats=3,purpose='actual'):
    out=Path(out);data=Path(data)
    if out.exists():raise ValueError('Output exists; choose a new directory')
    if threads<1 or warmup<0 or repeats<1:raise ValueError('Invalid benchmark settings')
    rows=load_rows(data,split);digest=data_hash(data,rows)
    versions={'numpy':np.__version__}
    try:
        import torch
        torch.set_num_threads(threads);versions['torch']=torch.__version__
    except ImportError:pass
    try:
        import cv2
        cv2.setNumThreads(threads);versions['opencv']=cv2.__version__
    except ImportError:pass
    def load(row):
        with Image.open(inside(data,row['image_path'])) as im:return np.asarray(im.convert('RGB')).copy()
    for i in range(warmup):binary(predictor.predict(load(rows[i%len(rows)])));predictor.sync()
    out.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    try:
        (temp/'predictions').mkdir();timings=[]
        for i,row in enumerate(rows,1):
            rgb=load(row);ms=[];reference=None
            for _ in range(repeats):
                inp=rgb.copy();predictor.sync();start=time.perf_counter_ns()
                result=predictor.predict(inp);predictor.sync()
                elapsed=(time.perf_counter_ns()-start)/1e6
                mask=binary(result)
                if reference is not None and not np.array_equal(reference,mask):raise ValueError('Stochastic output across timing repeats; disable inference randomness')
                reference=mask;ms.append(elapsed)
            Image.fromarray(reference.astype(np.uint8)*255).save(temp/'predictions'/f'{row["image_id"]}_pred.png')
            timings.append(dict(image_id=row['image_id'],ms=float(np.mean(ms)),repeat_ms=json.dumps(ms)))
            if i%100==0:print(f'Predicted {i}/{len(rows)}',flush=True)
        write_csv(temp/'timings.csv',timings)
        report=dict(purpose=purpose,split=split,cohort_hash=cohort_hash(rows),data_hash=digest,prediction_hash=prediction_digest({r['image_id']:temp/'predictions'/f'{r["image_id"]}_pred.png' for r in rows},[r['image_id'] for r in rows]),model_signature=predictor.signature,device=device,host=platform.node(),platform=platform.platform(),processor=platform.processor(),scope=SCOPE,batch_size=1,threads=threads,warmup=warmup,repeats=repeats,n=len(rows),mean_ms=float(np.mean([r['ms'] for r in timings])),std_ms=float(np.std([r['ms'] for r in timings])),total_parameters=predictor.total_parameters,trainable_parameters=predictor.trainable_parameters,parameter_note='Reconstructed model: all parameters trainable unless --frozen-encoder. Confirm this matches training.',versions=versions)
        (temp/'run.json').write_text(json.dumps(report,indent=2));temp.rename(out)
    except BaseException:shutil.rmtree(temp,ignore_errors=True);raise
    print(f'Benchmark saved: {out}');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--kind',choices=['classical','unet','deeplabv3plus'],required=True);p.add_argument('--classical-module');p.add_argument('--params');p.add_argument('--checkpoint');p.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu');p.add_argument('--frozen-encoder',action='store_true');p.add_argument('--threads',type=int,default=1);p.add_argument('--warmup',type=int,default=10);p.add_argument('--repeats',type=int,default=3);p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.kind=='classical':
        if not a.classical_module or a.device!='cpu':p.error('Classical requires --classical-module and --device cpu')
        predictor=ClassicalPredictor(a.classical_module,a.params)
    else:
        if not a.checkpoint:p.error('Deep learning requires --checkpoint (trained state_dict)')
        predictor=SMPPredictor(a.kind,a.checkpoint,a.device,a.frozen_encoder)
    benchmark(a.data,a.split,predictor,a.device,a.output,a.threads,a.warmup,a.repeats)
