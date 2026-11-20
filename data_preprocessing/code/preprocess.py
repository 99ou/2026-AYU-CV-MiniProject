"""Resize frozen pairs; publish a complete output only after all pairs succeed."""
import argparse,json,shutil,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from common import read_rows,validate_rows,safe_path,write_csv

def resize_pair(ip,mp):
    with Image.open(ip) as image, Image.open(mp) as mask:
        if image.size!=mask.size:raise ValueError(f'Image/mask size mismatch: {ip}')
        if mask.mode!='L':raise ValueError(f'Expected grayscale mask: {mp}')
        raw=np.asarray(mask)
        if not np.isin(raw,[0,255]).all() or not np.any(raw):raise ValueError(f'Invalid mask: {mp}')
        original_size=image.size
        image=image.convert('RGB').resize((256,256),Image.Resampling.BILINEAR)
        mask=mask.resize((256,256),Image.Resampling.NEAREST)
        if not np.any(mask):raise ValueError(f'Lesion disappeared after resize: {mp}')
        return image,mask,original_size

def preprocess(source,out):
    source,out=Path(source).resolve(),Path(out).resolve()
    if source==out or out.is_relative_to(source):raise ValueError('Output must be separate from source')
    if out.exists():raise ValueError('Output already exists; choose a new directory')
    rows=read_rows(source/'manifest.csv');validate_rows(rows)
    for r in rows:
        for key in ('image_path','mask_path'):
            if not safe_path(source,r[key]).is_file():raise ValueError(f'Missing {r[key]}')
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    try:
        for s in ('train','val','test'):
            for d in ('images','masks'):(staging/s/d).mkdir(parents=True)
        def convert(row):
            key,s=row['image_id'],row['split']
            image,mask,size=resize_pair(safe_path(source,row['image_path']),safe_path(source,row['mask_path']))
            ip=f'{s}/images/{key}.png';mp=f'{s}/masks/{key}_segmentation.png'
            image.save(staging/ip);mask.save(staging/mp)
            return dict(image_id=key,split=s,image_path=ip,mask_path=mp,width=256,height=256,original_width=size[0],original_height=size[1])
        with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(convert,rows))
        write_csv(staging/'manifest.csv',records)
        for s in ('train','val','test'):write_csv(staging/f'{s}.csv',[r for r in records if r['split']==s])
        report={'pairs':1500,'split_counts':{'train':900,'val':300,'test':300},'size':[256,256],'image':'RGB PNG 0..255; Pillow bilinear','mask':'L PNG 0/255; nearest neighbor','normalization':'Only in loader','augmentation':'Only train, at load time','aspect_ratio':'Direct resize without padding'}
        (staging/'preprocessing_report.json').write_text(json.dumps(report,indent=2))
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    print('Prepared 1,500 image/mask pairs')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();preprocess(a.source,a.output)
