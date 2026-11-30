"""Shared NumPy dataset; PyTorch DataLoader default collation converts arrays to tensors."""
from common import read_rows, validate_rows, safe_path
from pathlib import Path
import numpy as np
from PIL import Image

MEAN=np.array([0.485,0.456,0.406],dtype=np.float32)
STD=np.array([0.229,0.224,0.225],dtype=np.float32)

def augmentation_settings(seed, epoch, index):
    """Draw the paired transform for one training sample in one epoch."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(index)]))
    return dict(horizontal=rng.random() < 0.5, vertical=rng.random() < 0.5,
                quarter_turns=int(rng.integers(0, 4)))

def transform_pair(image,mask,*,horizontal=False,vertical=False,quarter_turns=0):
    """Identical lossless geometry for RGB image HWC and binary mask HW."""
    if horizontal: image,mask=np.flip(image,1),np.flip(mask,1)
    if vertical: image,mask=np.flip(image,0),np.flip(mask,0)
    image=np.rot90(image,quarter_turns,axes=(0,1))
    mask=np.rot90(mask,quarter_turns,axes=(0,1))
    return np.ascontiguousarray(image),np.ascontiguousarray(mask)

class ISICDataset:
    def __init__(self,root,split='train',augment=None,seed=42):
        self.root=Path(root)
        if split not in ('train','val','test'): raise ValueError('Unknown split')
        self.split=split
        self.augment=(split=='train') if augment is None else bool(augment)
        if self.augment and split!='train': raise ValueError('Augmentation is allowed only for train')
        self.seed=seed
        self.epoch=0
        if not isinstance(seed,int) or seed<0: raise ValueError('seed must be a nonnegative integer')
        self.rows=read_rows(self.root/f'{split}.csv')
        validate_rows(self.rows,split)
        all_rows=read_rows(self.root/'manifest.csv')
        validate_rows(all_rows)
        if self.rows != [r for r in all_rows if r['split']==split]: raise ValueError('Split CSV differs from full manifest')
    def __len__(self): return len(self.rows)
    def set_epoch(self,epoch):
        """Call before each training epoch. DataLoader persistent_workers must be False."""
        if not isinstance(epoch,int) or epoch<0: raise ValueError('epoch must be nonnegative')
        self.epoch=int(epoch)
    def __getitem__(self,index):
        if index < 0 or index >= len(self.rows): raise IndexError(index)
        row=self.rows[index]
        with Image.open(safe_path(self.root,row['image_path'])) as im: image=np.asarray(im.convert('RGB'))
        with Image.open(safe_path(self.root,row['mask_path'])) as im: mask=np.asarray(im.convert('L'))
        if image.shape!=(256,256,3) or mask.shape!=(256,256): raise ValueError('Unexpected image size')
        if not np.isin(mask,[0,255]).all(): raise ValueError('Mask must contain only 0/255')
        if self.augment:
            image,mask=transform_pair(image,mask,**augmentation_settings(self.seed,self.epoch,index))
        # float32 CHW image; float32 1HW mask for binary segmentation.
        image=(image.astype(np.float32)/255.0-MEAN)/STD
        image=np.ascontiguousarray(image.transpose(2,0,1))
        mask=np.ascontiguousarray((mask>0).astype(np.float32)[None])
        return {'image':image,'mask':mask,'image_id':row['image_id']}
