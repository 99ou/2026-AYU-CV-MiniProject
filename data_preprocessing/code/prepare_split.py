"""Reproduce the frozen seed-42 split from official extracted 2018 training data."""
import argparse, hashlib, json, random, shutil, tempfile
from pathlib import Path
from common import read_rows, validate_rows, write_csv

def index_files(root, suffix, mask=False):
    result={}
    for p in sorted(Path(root).rglob('*'+suffix)):
        if '__MACOSX' in p.parts or p.name.startswith('._'): continue
        key=p.stem.removesuffix('_segmentation') if mask else p.stem
        if key in result: raise ValueError(f'Duplicate source ID: {key}')
        result[key]=p
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'splits/manifest.csv')
    a=p.parse_args()
    images=index_files(a.images,'.jpg');masks=index_files(a.masks,'.png',True)
    if len(images)!=2594 or images.keys()!=masks.keys():
        raise ValueError('Expected exactly 2,594 matched official 2018 training pairs')
    ids=sorted(images);random.Random(42).shuffle(ids)
    selected=ids[:1500]
    frozen=read_rows(a.manifest);validate_rows(frozen)
    expected=[(s,i) for s,items in [('train',selected[:900]),('val',selected[900:1200]),('test',selected[1200:])] for i in items]
    if expected!=[(r['split'],r['image_id']) for r in frozen]:
        raise ValueError('Seed-42 selection differs from the frozen manifest')
    out=a.output.resolve()
    if out.exists(): raise ValueError('Output already exists; choose a new directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    try:
        for row in frozen:
            key=row['image_id']
            if hashlib.sha256(images[key].read_bytes()).hexdigest()!=row['image_sha256']:
                raise ValueError(f'Source image differs from frozen version: {key}')
            for col,src in [('image_path',images[key]),('mask_path',masks[key])]:
                dst=staging/row[col];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        write_csv(staging/'manifest.csv',frozen)
        for s in ('train','val','test'):write_csv(staging/f'{s}.csv',[r for r in frozen if r['split']==s])
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    print('Created frozen split: 900 / 300 / 300')
if __name__=='__main__':main()
