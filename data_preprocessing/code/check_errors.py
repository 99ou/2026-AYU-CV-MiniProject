import sys,tempfile,csv,json
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import validate_rows, safe_path,write_csv
from preprocess import preprocess
from dataset import ISICDataset

def rejected(fn):
    try: fn()
    except (ValueError,FileNotFoundError): return
    raise AssertionError('Invalid input accepted')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);src=root/'source';src.mkdir()
    rows=[]
    for idx in range(1500):
        s='train' if idx<900 else ('val' if idx<1200 else 'test')
        key=f'ISIC_{idx:07d}'
        row=dict(image_id=key,split=s,image_path=f'{s}/images/{key}.jpg',mask_path=f'{s}/masks/{key}_segmentation.png')
        for col in ('image_path','mask_path'):(src/row[col]).parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(8,8),(90,80,70)).save(src/row['image_path'])
        a=np.zeros((8,8),np.uint8);a[2:6,2:6]=255;Image.fromarray(a).save(src/row['mask_path'])
        rows.append(row)
    write_csv(src/'manifest.csv',rows)
    bad=src/rows[300]['mask_path'];Image.new('L',(8,8),127).save(bad)
    rejected(lambda:preprocess(src,root/'failed'))
    assert not (root/'failed').exists() and not list(root.glob('failed.partial-*'))
    a=np.zeros((8,8),np.uint8);a[2:6,2:6]=255;Image.fromarray(a).save(bad)
    preprocess(src,root/'success')
    rejected(lambda:preprocess(src,root/'success'))
    rejected(lambda:preprocess(src,src))
    rejected(lambda:safe_path(src,'../escape.png'))
    broken=[dict(r) for r in rows];broken[1]['image_id']=broken[0]['image_id']
    rejected(lambda:validate_rows(broken))
    path=root/'success/train.csv'
    with path.open(encoding='utf-8-sig') as f:train=list(csv.DictReader(f))
    train.reverse();write_csv(path,train)
    rejected(lambda:ISICDataset(root/'success','train'))
result={'partial_output_cleanup':'PASS','successful_fresh_preprocessing_1500_synthetic_pairs':'PASS','overwrite_and_source_protection':'PASS','out_of_root_paths':'REJECTED','duplicate_ids':'REJECTED','modified_split_csv':'REJECTED'}
(Path(__file__).resolve().parents[1]/'error_checks.json').write_text(json.dumps(result,indent=2))
print(result)
