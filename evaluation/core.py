"""Fixed-cohort binary segmentation evaluation (ISIC 2018 team plan)."""
import csv, hashlib, json, re
from pathlib import Path
import numpy as np
from PIL import Image
SIZE=(256,256)
TAGS=('hair','low_contrast','shadow','small_lesion')

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows,fields=None):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def inside(root,relative):
    root=Path(root).resolve(); p=(root/relative).resolve()
    if Path(relative).is_absolute() or not p.is_relative_to(root):raise ValueError(f'Path outside data directory: {relative}')
    return p

def load_rows(data,split):
    if split not in ('val','test'):raise ValueError('Use val or test; training metrics are not final evaluation')
    rows=read_csv(Path(data)/f'{split}.csv')
    required={'image_id','split','image_path','mask_path'}
    if not rows or not required.issubset(rows[0]):raise ValueError('Invalid manifest columns')
    if len(rows)!=300 or len({r['image_id'] for r in rows})!=300:raise ValueError('Expected 300 unique IDs')
    for r in rows:
        key=r['image_id']
        if not re.fullmatch(r'ISIC_\d+',key) or r['split']!=split:raise ValueError('Invalid ID/split')
        for col,stem in [('image_path',key),('mask_path',key+'_segmentation')]:
            p=inside(data,r[col])
            if p.stem!=stem or not p.is_file():raise ValueError(f'Missing/mismatched {col}: {key}')
    frozen=read_csv(Path(__file__).resolve().parent/'splits'/f'{split}.csv')
    if {r['image_id'] for r in rows}!={r['image_id'] for r in frozen}:raise ValueError('IDs differ from the agreed frozen split')
    # Canonical order ensures deterministic figures and hashes, regardless of CSV ordering.
    by_id={r['image_id']:r for r in rows}
    return [by_id[r['image_id']] for r in frozen]

def binary(array):
    a=np.asarray(array)
    if a.shape!=SIZE:raise ValueError(f'Expected 256x256 mask, got {a.shape}')
    if not np.isfinite(a).all():raise ValueError('NaN/infinite mask values')
    values=set(np.unique(a))
    if not (values <= {0,1} or values <= {0,255}):raise ValueError('Mask must be binary 0/1 or 0/255; threshold probabilities explicitly')
    return a>0

def mask_file(path):
    with Image.open(path) as image:
        if image.mode not in ('L','1'):raise ValueError(f'Expected single-channel mask: {path}')
        return binary(np.asarray(image))

def scores(pred,target):
    p,g=binary(pred),binary(target)
    inter=int(np.count_nonzero(p & g));union=int(np.count_nonzero(p | g));total=int(p.sum()+g.sum())
    iou=inter/union if union else 1.0;dice=2*inter/total if total else 1.0
    return dict(iou=iou,dice=dice,failed=int(iou<0.65),pred_area=int(p.sum()),target_area=int(g.sum()))

def index_predictions(folder,ids):
    folder=Path(folder)
    if not folder.is_dir():raise ValueError(f'Prediction folder not found: {folder}')
    found={}
    for p in folder.glob('*.png'):
        if p.name.startswith('._'):continue
        key=p.stem
        for suffix in ('_segmentation','_pred'):
            if key.endswith(suffix):key=key[:-len(suffix)];break
        if key in found:raise ValueError(f'Duplicate prediction ID: {key}')
        found[key]=p
    missing=set(ids)-set(found);extra=set(found)-set(ids)
    if missing or extra:raise ValueError(f'Prediction IDs mismatch: {len(missing)} missing, {len(extra)} extra')
    return found

def cohort_hash(rows):
    return hashlib.sha256(json.dumps([(r['image_id'],r['split']) for r in rows],separators=(',',':')).encode()).hexdigest()

def data_hash(data,rows):
    h=hashlib.sha256()
    for r in rows:
        h.update(r['image_id'].encode())
        for col in ('image_path','mask_path'):
            with Image.open(inside(data,r[col])) as im:
                if im.size!=SIZE:raise ValueError('Use the prepared 256x256 data')
                if col=='image_path':
                    if im.mode!='RGB':raise ValueError('Expected RGB image')
                    h.update(im.tobytes())
                else:h.update(mask_file(inside(data,r[col])).tobytes())
    return h.hexdigest()

def load_annotations(path,ids):
    if not path:return {}
    rows=read_csv(path);result={}
    for row in rows:
        key=row['image_id']
        if key not in ids or key in result:raise ValueError('Unknown or duplicate annotation ID')
        for tag in TAGS:
            if row.get(tag,'') not in ('','0','1'):raise ValueError('Annotation tags must be 0, 1, or blank')
        result[key]=row
    return result
