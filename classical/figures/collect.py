"""그림에 필요한 숫자를 한 번에 계산해 캐시로 저장 (val·test 각 300장, 약 5분).

  results.pkl : val·test 이미지별 네 버전(기본값·베이스라인·K-means·하이브리드)의 IoU·Dice·예측 마스크
  grid.pkl    : 베이스라인 파라미터 54조합의 val Dice (파라미터 민감도 그림용)
  channel.pkl : 채널별(R·G·B·gray·V·L) 피부-병변 값 차이와 val Dice
  ablation.pkl: 하이브리드 이후 추가 시도의 val Dice

사용 예
  python collect.py --data C:\\data\\ISIC2018_preprocessed_256
"""
import itertools
import pickle

import cv2
import numpy as np

from common import parse_args
import classical_seg as cs
import ablation as ab

a = parse_args(__doc__)
P = a.params_dir
methods = {"default": dict(cs.DEFAULT), "baseline": cs.load_params(P / "best_params.json"),
           "kmeans": cs.load_params(P / "best_params_kmeans.json"),
           "hybrid": cs.load_params(P / "best_params_hybrid.json")}
images = {s: [(r["image_id"], cv2.imread(str(a.data / r["image_path"])),
               np.where(cv2.imread(str(a.data / r["mask_path"]), 0) > 127, 255, 0).astype(np.uint8))
              for r in cs.load_rows(a.data, s)] for s in ("val", "test")}

# 1) 네 버전 결과
results = {}
for s, imgs in images.items():
    recs = []
    for i, bgr, gt in imgs:
        rec = dict(id=i)
        for n, p in methods.items():
            m, st = cs.segment(bgr, p, return_steps=True)
            iou, dice = cs.iou_dice(m, gt)
            rec[n] = dict(iou=float(iou), dice=float(dice), mask=np.packbits(m > 0), used=st.get("used"))
        recs.append(rec)
    results[s] = recs
    for n in methods:
        I = np.array([x[n]["iou"] for x in recs]); Dd = np.array([x[n]["dice"] for x in recs])
        print(f"{s:5s} {n:9s} Dice {Dd.mean():.4f}  IoU {I.mean():.4f}  실패 {(I < 0.65).sum()}")
pickle.dump(results, open(a.work / "results.pkl", "wb"))
val = images["val"]

# 2) 파라미터 54조합 (val)
grid = dict(channel=["gray", "blue"], hair_kernel=[0, 9, 15], blur=[3, 5, 7], morph_kernel=[3, 7, 11])
rows = []
for combo in itertools.product(*grid.values()):
    p = {**cs.DEFAULT, **dict(zip(grid, combo))}
    rows.append({**dict(zip(grid, combo)), "dice": float(np.mean([cs.iou_dice(cs.segment(b, p), g)[1] for _, b, g in val]))})
pickle.dump(rows, open(a.work / "grid.pkl", "wb"))

# 3) 채널 비교 (val): 고른 채널을 3채널로 복사해 'blue'로 넣으면 같은 파이프라인에 그 채널만 들어감
chans = {"R (빨강)": lambda b: b[:, :, 2], "V (HSV 밝기)": lambda b: cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[:, :, 2],
         "L (Lab 밝기)": lambda b: cv2.cvtColor(b, cv2.COLOR_BGR2LAB)[:, :, 0],
         "gray (회색조)": lambda b: cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), "G (초록)": lambda b: b[:, :, 1],
         "B (파랑)": lambda b: b[:, :, 0]}
pb = methods["baseline"]
channel = {}
for name, fn in chans.items():
    con, ds = [], []
    for _, b, g in val:
        ch = fn(b); m = g > 0
        con.append(ch[~m].astype(float).mean() - ch[m].astype(float).mean())
        ds.append(cs.iou_dice(cs.segment(np.dstack([ch] * 3), {**pb, "channel": "blue"}), g)[1])
    channel[name] = dict(contrast=float(np.median(con)), dice=float(np.mean(ds)))
pickle.dump(channel, open(a.work / "channel.pkl", "wb"))

# 4) 추가 시도 (val)
ablation = {name: float(np.mean([cs.iou_dice(fn(b), g)[1] for _, b, g in val]))
            for name, fn in ab.variants(methods["hybrid"]).items()}
pickle.dump(ablation, open(a.work / "ablation.pkl", "wb"))
print("저장:", a.work)
