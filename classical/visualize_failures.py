"""고전 기법 실패 사례 시각화 + 원인 분류 보조.

검증(val) 세트에서만 사용합니다. test 결과를 보고 방법을 바꾸면 안 됩니다.

하는 일
  1) 각 이미지에 고전 기법을 다시 돌려 IoU를 계산
  2) 원인 분류를 돕는 수치를 자동 계산
       hair_ratio    : 블랙햇 응답 픽셀 비율 (참고용. 피부 결도 섞여 자동 판정엔 안 씀)
       dark_corner   : 네 모서리 영역의 어두운 픽셀 비율 (높으면 검은 테두리·비네팅)
       wrong_sat     : 잘못 예측한 영역의 평균 채도 (높으면 색 스티커·마커)
       contrast      : 병변 안/밖 밝기 차이 (작으면 저대비)
       lesion_ratio  : 정답 병변이 이미지에서 차지하는 비율 (작으면 작은 병변)
       pred_ratio    : 예측 면적 / 정답 면적 (>1 과대 분할, <1 과소 분할)
       touches_border: 예측이 이미지 테두리에 닿는지
  3) 위 수치로 원인 후보(auto_cause)를 붙이고, 사람이 고칠 수 있게 manual_cause 열을 비워 둠
  4) 실패 사례마다 [원본 | 정답 | 예측 | Otsu 직후] 4칸 그림 저장
  5) 실패 사례 전체를 한눈에 보는 모음 그림(sheet_XX.png) 저장

사용 예
  python visualize_failures.py --data C:\\data\\ISIC2018_preprocessed_256 ^
      --params results\\best_params.json --out results\\failures
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from classical_seg import DEFAULT, iou_dice, load_params, load_rows, segment

GREEN, RED, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)

# 원인 후보 판정 기준. val 300장에서 성공/실패 분포를 비교해 정함
#  - contrast: 실패 중앙값 36 vs 성공 중앙값 77
#  - 털(hair_ratio)은 피부 결까지 잡혀 성공/실패 차이가 작아 자동 판정에서 뺌 → 그림 보고 직접 판단
TH = dict(border_ratio=1.3, marker_sat=90, contrast=25, small=0.03)


def features(bgr, gt, pred):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    hair = (blackhat > 10) & (gt == 0)               # 병변 밖에서만 털을 셈
    c = h // 8                                        # 모서리 32x32 네 곳
    corners = np.concatenate([gray[:c, :c].ravel(), gray[:c, -c:].ravel(),
                              gray[-c:, :c].ravel(), gray[-c:, -c:].ravel()])
    blue = bgr[:, :, 0].astype(float)
    g = gt > 0
    p = pred > 0
    ys, xs = np.nonzero(p)
    wrong = p & ~g                                     # 정답이 아닌데 예측한 영역
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    return dict(
        hair_ratio=hair.sum() / (~g).sum(),
        dark_corner=(corners < 50).mean(),
        contrast=blue[~g].mean() - blue[g].mean() if g.any() and (~g).any() else 0.0,
        lesion_ratio=g.mean(),
        pred_ratio=p.sum() / max(g.sum(), 1),
        wrong_sat=sat[wrong].mean() if wrong.any() else 0.0,   # 높으면 색 스티커·마커
        touches_border=bool(len(xs)) and bool(xs.min() == 0 or ys.min() == 0
                                              or xs.max() == w - 1 or ys.max() == h - 1),
    )


def auto_cause(f, iou):
    """여러 원인이 겹칠 수 있어 모두 나열합니다. 최종 판단은 그림을 보고 사람이 합니다.

    border_artifact : 예측이 테두리에 닿고, 정답보다 훨씬 크거나 정답과 거의 안 겹침(IoU<0.1)
                      → 병변 대신 가장자리 물체를 고름
      ├ color_marker : 그 영역이 채도 높음(주황·노랑·빨강 스티커 등)
      └ dark_border  : 채도 낮음(비네팅·그림자·검은 테두리·자 눈금 등)
    """
    c = []
    if f["touches_border"] and (f["pred_ratio"] > TH["border_ratio"] or iou < 0.1):
        c.append("color_marker" if f["wrong_sat"] > TH["marker_sat"] else "dark_border")
    if f["contrast"] < TH["contrast"]:
        c.append("low_contrast")
    if f["lesion_ratio"] < TH["small"]:
        c.append("small_lesion")
    if not c:
        c.append("over_seg" if f["pred_ratio"] > 1.3 else "under_seg" if f["pred_ratio"] < 0.7 else "other")
    return "+".join(c)


def overlay(bgr, mask, color):
    out = bgr.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


def label(img, text, y=18, scale=0.5):
    """글자 뒤에 진한 띠를 깔고 흰 글씨를 씁니다 (테두리 없이, 어떤 배경에서도 잘 보이게)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0, y0, x1, y1 = 0, max(y - th - 6, 0), min(tw + 10, img.shape[1]), min(y + base + 2, img.shape[0])
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (roi * 0.3).astype(img.dtype)
    cv2.putText(img, text, (5, y), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)
    return img


def panel(bgr, gt, pred, otsu, info):
    a = label(bgr.copy(), "original")
    b = label(overlay(bgr, gt, GREEN), "GT (green)")
    c = overlay(overlay(bgr, gt, GREEN), pred, RED)
    label(c, "pred (red)")
    d = label(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR), "otsu raw")
    row = np.hstack([a, b, c, d])
    bar = np.zeros((26, row.shape[1], 3), np.uint8)
    label(bar, info, y=18, scale=0.5)
    return np.vstack([bar, row])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--params", help="tune이 만든 best_params.json (없으면 기본값)")
    ap.add_argument("--split", default="val", choices=["val"],
                    help="실패 분석은 검증 세트에서만 합니다")
    ap.add_argument("--fail-iou", type=float, default=0.65)
    ap.add_argument("--out", default="results/failures")
    ap.add_argument("--per-sheet", type=int, default=12)
    a = ap.parse_args()

    p = load_params(a.params) if a.params else DEFAULT
    data, out = Path(a.data), Path(a.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)

    records, fails = [], []
    for r in load_rows(data, a.split):
        bgr = cv2.imread(str(data / r["image_path"]), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(data / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        gt = np.where(gt > 127, 255, 0).astype(np.uint8)
        pred, steps = segment(bgr, p, return_steps=True)
        iou, dice = iou_dice(pred, gt)
        f = features(bgr, gt, pred)
        cause = auto_cause(f, iou) if iou < a.fail_iou else ""
        rec = dict(image_id=r["image_id"], iou=round(iou, 4), dice=round(dice, 4),
                   fail=int(iou < a.fail_iou), auto_cause=cause, manual_cause="",
                   **{k: round(float(v), 4) if not isinstance(v, bool) else int(v) for k, v in f.items()})
        records.append(rec)
        if iou < a.fail_iou:
            used = f"  used={steps['used']}" if "used" in steps else ""
            info = f"{r['image_id']}  IoU={iou:.2f}  [{cause}]{used}"
            img = panel(bgr, gt, pred, steps["otsu"], info)
            cv2.imwrite(str(out / "panels" / f"{iou:.3f}_{r['image_id']}.png"), img)  # IoU 낮은 순 정렬
            fails.append((iou, img))

    # 1) 이미지별 표 (엑셀로 열어 manual_cause를 채우면 됨)
    with open(out / "failure_table.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(sorted(records, key=lambda x: x["iou"]))

    # 2) 원인별 개수 요약
    counts = {}
    for rec in records:
        for c in filter(None, rec["auto_cause"].split("+")):
            counts[c] = counts.get(c, 0) + 1
    summary = dict(n=len(records), fails=len(fails), fail_iou=a.fail_iou,
                   thresholds=TH, auto_cause_counts=dict(sorted(counts.items(), key=lambda x: -x[1])))
    (out / "failure_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # 3) 모음 그림: 한 장에 per_sheet개, IoU 낮은 순
    fails.sort(key=lambda x: x[0])
    for i in range(0, len(fails), a.per_sheet):
        sheet = np.vstack([img for _, img in fails[i:i + a.per_sheet]])
        cv2.imwrite(str(out / f"sheet_{i // a.per_sheet + 1:02d}.png"), sheet)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved -> {out.resolve()}")


if __name__ == "__main__":
    main()
