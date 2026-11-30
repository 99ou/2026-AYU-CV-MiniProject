"""Checkpoint load/normalization/threshold tests, using random weights, not real performance."""
import argparse,gc,json,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark import SMPPredictor,MEAN,STD

def main():
    import torch
    import segmentation_models_pytorch as smp
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42)
    image=np.random.default_rng(42).integers(0,256,(256,256,3),dtype=np.uint8)
    result={}
    with tempfile.TemporaryDirectory() as tmp:
        for name,constructor in [('unet',smp.Unet),('deeplabv3plus',smp.DeepLabV3Plus)]:
            model=constructor(encoder_name='resnet34',encoder_weights=None,classes=1,activation=None).eval()
            checkpoint=Path(tmp)/f'{name}.pth'
            state=model.state_dict()
            torch.save(state if name=='unet' else {'model_state_dict':{'module.'+k:v for k,v in state.items()}},checkpoint)
            tensor=torch.from_numpy(np.ascontiguousarray(((image.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1)))[None]
            with torch.inference_mode():expected=(model(tensor).sigmoid()[0,0]>=0.5).numpy()
            count=sum(p.numel() for p in model.parameters());del model,state;gc.collect()
            predictor=SMPPredictor(name,checkpoint,'cpu')
            actual=predictor.predict(image)
            np.testing.assert_array_equal(actual,expected)
            assert predictor.total_parameters==count==predictor.trainable_parameters
            assert actual.shape==(256,256) and actual.dtype==bool
            result[name]={'checkpoint_load':'PASS','normalized_prediction_matches_reference':'PASS','parameters':count,'mask_shape':[256,256]}
            if name=='unet':
                frozen=SMPPredictor(name,checkpoint,'cpu',True)
                assert frozen.total_parameters==count and frozen.trainable_parameters<count
                del frozen
            del predictor,actual;gc.collect()
    Path(a.report).write_text(json.dumps({'scope':'CPU random weights, no real model accuracy claims','models':result},indent=2));print('MODEL ADAPTER TESTS PASSED')
if __name__=='__main__':main()
