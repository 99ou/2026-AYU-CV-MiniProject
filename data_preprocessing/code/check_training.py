"""Check train/val loading and two model interfaces; not a performance experiment."""
import argparse,json,gc
from pathlib import Path
import numpy as np
from PIL import Image
from dataset import ISICDataset,transform_pair,MEAN,STD

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--report',required=True)
    a=p.parse_args()
    import torch
    import torchvision
    import segmentation_models_pytorch as smp
    torch.set_num_threads(2);torch.manual_seed(42)
    train=ISICDataset(a.data,'train');val=ISICDataset(a.data,'val')
    # Asymmetric pattern catches separate geometric transforms.
    mask=np.zeros((8,8),np.uint8);mask[1:3,2:6]=255;mask[6,0]=255
    image=np.repeat(mask[:,:,None],3,axis=2)
    for h in (False,True):
        for v in (False,True):
            for k in range(4):
                x,y=transform_pair(image,mask,horizontal=h,vertical=v,quarter_turns=k)
                if not np.array_equal(x[:,:,0],y):raise AssertionError('Misaligned transform')
    noaug=ISICDataset(a.data,'train',augment=False)
    item=noaug[0]
    with Image.open(Path(a.data)/noaug.rows[0]['image_path']) as im:rgb=np.asarray(im,dtype=np.float32)
    preset=torchvision.models.ResNet34_Weights.IMAGENET1K_V1.transforms()
    reference=torchvision.transforms.functional.normalize(torch.from_numpy(rgb/255).permute(2,0,1),mean=preset.mean,std=preset.std)
    np.testing.assert_allclose(item['image'],reference.numpy(),rtol=1e-5,atol=1e-6)
    if item['image'].dtype!=np.float32 or item['mask'].dtype!=np.float32:raise AssertionError('Wrong dtype')
    original=val[0];val.set_epoch(3);np.testing.assert_array_equal(original['image'],val[0]['image'])
    for split in ('val','test'):
        try:ISICDataset(a.data,split,augment=True)
        except ValueError:pass
        else:raise AssertionError('Evaluation augmentation enabled')
    train.set_epoch(2)
    batch0=next(iter(torch.utils.data.DataLoader(train,batch_size=2,num_workers=0)))
    loader2=torch.utils.data.DataLoader(train,batch_size=2,num_workers=2,persistent_workers=False)
    it=iter(loader2);batch2=next(it);del it
    if not torch.equal(batch0['image'],batch2['image']):raise AssertionError('Worker count changes augmentation')
    train.set_epoch(3)
    next_batch=next(iter(loader2))
    if torch.equal(batch2['image'],next_batch['image']):raise AssertionError('Epoch does not change augmentation')
    result={}
    for name,constructor in [('Unet',smp.Unet),('DeepLabV3Plus',smp.DeepLabV3Plus)]:
        # No pretrained download required: check architecture/input/loss compatibility.
        model=constructor(encoder_name='resnet34',encoder_weights=None,in_channels=3,classes=1,activation=None)
        model.train();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        logits=model(batch0['image'])
        if logits.shape!=batch0['mask'].shape:raise AssertionError('Output/target shape mismatch')
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,batch0['mask'])
        if not torch.isfinite(loss):raise AssertionError('Nonfinite loss')
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise AssertionError('Nonfinite gradient')
        optimizer.step()
        result[name]={'forward_backward_optimizer_step':'PASS','shape':list(logits.shape),'loss':float(loss.detach()),'parameters':sum(p.numel() for p in model.parameters())}
        del model,optimizer,logits,loss;gc.collect()
    report={'torch':torch.__version__,'torchvision':torchvision.__version__,'smp':smp.__version__,'numpy':np.__version__,'paired_geometry_16_settings':'PASS','normalization_matches_torchvision_resnet34_imagenet':'PASS','dataloader_workers_0_and_2':'PASS','epoch_changes_train_augmentation':'PASS','eval_augmentation_disabled':'PASS','models':result,'scope':'CPU, batch 2, one optimizer step per model, random initialization. Does not verify full 40-epoch training, pretrained checkpoint download, batch 16 memory, CUDA speed or model quality.'}
    Path(a.report).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
