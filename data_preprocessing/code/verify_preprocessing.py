"""Verify all saved pairs against raw originals and frozen manifests, without model scoring."""
import argparse,hashlib,json,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from common import read_rows,validate_rows,safe_path
from preprocess import resize_pair

def verify(raw,processed,report,official_images=None):
    raw,processed=Path(raw),Path(processed)
    frozen=read_rows(Path(__file__).resolve().parents[1]/'splits/manifest.csv')
    original=read_rows(raw/'manifest.csv');rows=read_rows(processed/'manifest.csv')
    validate_rows(original);validate_rows(rows)
    if original!=frozen:raise ValueError('Raw manifest differs from frozen split')
    if [(r['image_id'],r['split']) for r in original]!=[(r['image_id'],r['split']) for r in rows]:raise ValueError('Changed split membership/order')
    for s in ('train','val','test'):
        if read_rows(processed/f'{s}.csv')!=[r for r in rows if r['split']==s]:raise ValueError(f'Wrong {s}.csv')
        for folder,key in [('images','image_path'),('masks','mask_path')]:
            actual={p.name for p in (processed/s/folder).iterdir() if p.is_file() and not p.name.startswith('.')}
            expected={Path(r[key]).name for r in rows if r['split']==s}
            if actual!=expected:raise ValueError(f'Extra/missing files: {s}/{folder}')
    if official_images:
        ids=sorted(p.stem for p in Path(official_images).rglob('*.jpg') if not p.name.startswith('._'))
        if len(ids)!=2594:raise ValueError('Expected 2594 official source images')
        random.Random(42).shuffle(ids)
        if ids[:1500]!=[r['image_id'] for r in rows]:raise ValueError('Seed-42 selection mismatch')
    def check(pair):
        old,new=pair
        ip,mp=safe_path(raw,old['image_path']),safe_path(raw,old['mask_path'])
        if hashlib.sha256(ip.read_bytes()).hexdigest()!=old['image_sha256']:raise ValueError(f'Changed raw file: {ip}')
        expected_image,expected_mask,size=resize_pair(ip,mp)
        with Image.open(ip) as image:
            rgb=image.convert('RGB');pixel_hash=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        with Image.open(safe_path(processed,new['image_path'])) as image,Image.open(safe_path(processed,new['mask_path'])) as mask:
            if image.mode!='RGB' or mask.mode!='L' or image.size!=(256,256) or mask.size!=(256,256):raise ValueError('Invalid mode/size')
            if not np.array_equal(image,expected_image) or not np.array_equal(mask,expected_mask):raise ValueError(f'Pixel mismatch: {new["image_id"]}')
            if set(np.unique(mask))!={0,255}:raise ValueError('Invalid mask values')
        return new['image_id'],new['split'],pixel_hash
    with ThreadPoolExecutor(max_workers=4) as pool:
        result=[]
        for i,item in enumerate(pool.map(check,zip(original,rows)),1):
            result.append(item)
            if i%300==0:print(f'Checked {i}/1500',flush=True)
    hashes={};duplicates=[]
    for image_id,split,h in result:
        if h in hashes:duplicates.append([hashes[h],(image_id,split)])
        hashes[h]=(image_id,split)
    payload={'checked_pairs':1500,'split_counts':{'train':900,'val':300,'test':300},'frozen_manifest_and_split_lists':'PASS','seed_42_selection':'PASS' if official_images else 'NOT_CHECKED','original_image_hashes':'PASS','all_resized_image_and_mask_pixels':'PASS','modes_sizes_and_labels':'PASS','identical_decoded_image_pairs':duplicates,'limitation':'Exact duplicates only; patient overlap and near-duplicates are not ruled out. No model selection or scoring used test data.'}
    report=Path(report);report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(payload,indent=2))
    if duplicates:raise ValueError('Identical decoded images found; inspect report')
    print(json.dumps(payload),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--processed',required=True);p.add_argument('--report',required=True);p.add_argument('--official-images')
    a=p.parse_args();verify(a.raw,a.processed,a.report,a.official_images)
