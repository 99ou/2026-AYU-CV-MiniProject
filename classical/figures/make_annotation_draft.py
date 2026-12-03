"""팀 공통 평가 annotation 양식(hair, low_contrast, shadow, small_lesion)의 자동 후보 초안 + 확인용 시트.

자동 판정은 '후보'일 뿐입니다. 확인용 시트를 보고 틀린 값을 고친 뒤 evaluate.py --annotations에 넣으세요.
기준 (test 300장 분포를 보고 정함)
  hair         : 병변 바깥의 가늘고 긴 어두운 선(블랙햇 → 길이 35px 이상, 채움 비율 0.25 미만) 비율 >= 0.045
  low_contrast : 파랑 채널에서 병변 밖 평균 - 병변 안 평균 < 25  (정답 마스크 사용)
  shadow       : 네 모서리가 피부보다 크게 어두움(>= 30%) 또는 가장자리 띠가 피부보다 10% 이상 어두움
  small_lesion : 정답 병변이 사진의 3% 미만  (팀이 기준을 정해 보고서에 명시해야 함)
사용 예
  python make_annotation_draft.py --data C:\\data\\ISIC2018_preprocessed_256          (기본: test)
"""
import argparse, csv, sys

import numpy as np, cv2

from common import CLASSICAL, load
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--split", default="test", choices=["val", "test"])
p.add_argument("--work", default=str(CLASSICAL / "results" / "figures"))
a = p.parse_args(); a.data = Path(a.data)
OUT = Path(a.work) / "annotation"; OUT.mkdir(parents=True, exist_ok=True)
import classical_seg as cs


def feats(split,i):
    bgr,gt=load(a.data,split,i); gt=gt>0
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    # 털: 블랙햇 응답 중 '가늘고 긴' 연결 요소만 (피부 결 같은 점·얼룩 제외)
    bh=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(17,17)))
    out_les=~cv2.dilate(gt.astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool)   # 병변과 그 주변 제외
    m=((bh>18)&out_les).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(m,8); hair=np.zeros_like(m)
    for k in range(1,n):
        x,y,w,h,area=st[k]; L=max(w,h)
        if L>=35 and area/(w*h)<0.25: hair[lab==k]=1
    hair_ratio=hair.sum()/max(out_les.sum(),1)
    # 그림자: 네 모서리·가장자리 띠가 피부보다 크게 어두움 (비네팅·그림자)
    c=32; corners=np.concatenate([gray[:c,:c].ravel(),gray[:c,-c:].ravel(),gray[-c:,:c].ravel(),gray[-c:,-c:].ravel()])
    skin=gray[~gt]; skin_med=np.median(skin) if skin.size else 255
    band=np.ones_like(gt); band[16:-16,16:-16]=False; band&=~gt
    shadow=float(np.median(gray[band])) if band.any() else skin_med
    dark_corner=(corners<0.6*skin_med).mean()
    border_drop=(skin_med-shadow)/max(skin_med,1)
    blue=bgr[:,:,0].astype(float); contrast=blue[~gt].mean()-blue[gt].mean()
    return dict(hair_ratio=hair_ratio,dark_corner=dark_corner,border_drop=border_drop,contrast=contrast,lesion_ratio=gt.mean())

F = {r["image_id"]: feats(a.split, r["image_id"]) for r in cs.load_rows(a.data, a.split)}
TAGS = ["hair", "low_contrast", "shadow", "small_lesion"]
RULE = dict(hair=lambda f: f["hair_ratio"] >= 0.045,
            low_contrast=lambda f: f["contrast"] < 25,
            shadow=lambda f: f["dark_corner"] >= 0.30 or f["border_drop"] >= 0.10,
            small_lesion=lambda f: f["lesion_ratio"] < 0.03)
SCORE = dict(hair=("hair_ratio", "{:.3f}"), low_contrast=("contrast", "{:.0f}"),
             shadow=("border_drop", "{:.2f}"), small_lesion=("lesion_ratio", "{:.1%}"))

rows = []
for i, f in F.items():
    tags = {t: int(RULE[t](f)) for t in TAGS}
    note = ("자동후보-확인필요; hair_ratio={:.3f} contrast={:.0f} dark_corner={:.2f} border_drop={:.2f} lesion={:.1%}"
            .format(f["hair_ratio"], f["contrast"], f["dark_corner"], f["border_drop"], f["lesion_ratio"]))
    rows.append(dict(image_id=i, **tags, notes=note))
rows.sort(key=lambda r: r["image_id"])
with open(OUT / f"annotations_{a.split}_draft.csv", "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=["image_id"] + TAGS + ["notes"]); w.writeheader(); w.writerows(rows)

# 확인용 시트: 태그별로 '1'로 판정된 사진을 모아 보여줌 (초록 = 정답 병변)
def thumb(i, label):
    bgr, gt = load(a.data, a.split, i)
    cnts, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(bgr, cnts, -1, (0, 200, 0), 2)
    im = cv2.resize(bgr, (180, 180))
    cv2.rectangle(im, (0, 0), (180, 18), (0, 0, 0), -1)
    cv2.putText(im, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return im

counts = {}
for t in TAGS:
    key, fmt = SCORE[t]
    ids = [r["image_id"] for r in rows if r[t] == 1]
    ids.sort(key=lambda i: F[i][key], reverse=(t in ("hair", "shadow")))
    counts[t] = len(ids)
    ims = [thumb(i, f"{i[5:]} {key}={fmt.format(F[i][key])}") for i in ids]
    while len(ims) % 8: ims.append(np.full((180, 180, 3), 255, np.uint8))
    for p in range(0, max(len(ims), 1), 48):           # 시트 한 장에 48장
        chunk = ims[p:p + 48]
        if chunk:
            cv2.imwrite(str(OUT / f"check_{t}_{p // 48 + 1}.png"),
                        np.vstack([np.hstack(chunk[r:r + 8]) for r in range(0, len(chunk), 8)]))
print(f"1로 표시된 장수 ({a.split} 300장):", counts)
