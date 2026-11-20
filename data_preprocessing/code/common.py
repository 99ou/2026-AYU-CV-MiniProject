"""Validation shared by preparation and data loading."""
import csv
from pathlib import Path
COUNTS = {'train': 900, 'val': 300, 'test': 300}

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    required = {'image_id', 'split', 'image_path', 'mask_path'}
    if not required.issubset(rows[0]):
        raise ValueError('Manifest is missing required columns')
    return rows

def safe_path(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    path = (root / rel).resolve()
    if rel.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Expected path inside data root: {relative}')
    return path

def validate_rows(rows, split=None):
    ids = [r['image_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate image IDs')
    expected = COUNTS if split is None else {split: COUNTS[split]}
    actual = {s: sum(r['split'] == s for r in rows) for s in expected}
    if actual != expected or len(rows) != sum(expected.values()):
        raise ValueError(f'Unexpected split counts: {actual}')
    for row in rows:
        image_id, s = row['image_id'], row['split']
        if not image_id.startswith('ISIC_') or not image_id[5:].isdigit():
            raise ValueError(f'Invalid image ID: {image_id}')
        for key, folder, stem in [('image_path','images',image_id),('mask_path','masks',image_id+'_segmentation')]:
            p = Path(row[key])
            if p.parts[:2] != (s, folder) or len(p.parts) != 3 or p.stem != stem:
                raise ValueError(f'ID/path mismatch: {row[key]}')

def write_csv(path, rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
