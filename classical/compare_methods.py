"""지금까지의 고전 기법 버전을 같은 사진에서 나란히 비교하는 그림을 만듭니다. (val 전용)

열 구성: 원본 | 정답 | ① Otsu 기본값 | ② Otsu tune(베이스라인) | ③ K-means | ④ 하이브리드(개선안)
         각 칸 위에 IoU 표시. 초록 선 = 정답 경계, 빨간 선 = 예측 경계

만드는 그림 (results/compare/)
  improved.png  : 하이브리드가 베이스라인보다 가장 많이 좋아진 사진들
  worsened.png  : 하이브리드가 오히려 나빠진 사진들 (정직한 분석용)
  still_fail.png: 하이브리드로도 IoU < 0.65인, 아직 못 푼 사진들
  success.png   : 베이스라인·하이브리드 모두 잘 맞힌 사진들
  pipeline_<id>.png : 한 장의 사진이 Otsu 파이프라인 각 단계에서 어떻게 변하는지 (발표용)
  compare_val.csv : 사진별 네 방법의 IoU

사용 예
  python compare_methods.py --data C:\\data\\ISIC2018_preprocessed_256 --params-dir results
  (params-dir 안에 best_params.json, best_params_kmeans.json, best_params_hybrid.json 필요)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import classical_seg as cs

GREEN, RED, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


def label(img, text, y=18, scale=0.5):
    """글자 뒤에 진한 띠를 깔고 흰 글씨를 씁니다 (테두리 없이, 어떤 배경에서도 잘 보이게)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0, y0, x1, y1 = 0, max(y - th - 6, 0), min(tw + 10, img.shape[1]), min(y + base + 2, img.shape[0])
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (roi * 0.3).astype(img.dtype)
    cv2.putText(img, text, (5, y), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)
    return img


def contour(img, mask, color):
    out = img.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


def row(bgr, gt, preds, names, title):
    cells = [label(bgr.copy(), "original"), label(contour(bgr, gt, GREEN), "GT")]
    for (m, iou), n in zip(preds, names):
        cells.append(label(contour(contour(bgr, gt, GREEN), m, RED), f"{n} IoU={iou:.2f}"))
    r = np.hstack(cells)
    bar = np.zeros((24, r.shape[1], 3), np.uint8)
    label(bar, title, y=17)
    return np.vstack([bar, r])


def header(width, names):
    h = np.full((30, width, 3), 40, np.uint8)
    cols = ["original", "GT (green)"] + names
    for i, c in enumerate(cols):
        cv2.putText(h, c, (i * 256 + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return h


def pipeline_figure(bgr, gt, p):
    """Otsu 파이프라인 단계별 그림 (베이스라인 파라미터 기준)."""
    ch = cs.to_channel(bgr, p["channel"])
    blur = cv2.GaussianBlur(ch, (p["blur"], p["blur"]), 0) if p["blur"] > 1 else ch
    t, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"], p["morph_kernel"]))
    morph = cv2.morphologyEx(cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    comp = cs.select_component(morph, p["component"])
    final = cs.fill_holes(comp) if p["fill_holes"] else comp
    g = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
    steps = [
        (bgr.copy(), "1 original"),
        (g(ch), f"2 {p['channel']} channel"),
        (g(blur), f"3 blur {p['blur']}x{p['blur']}"),
        (g(otsu), f"4 Otsu (t={int(t)})"),
        (g(morph), f"5 morph {p['morph_kernel']}"),
        (g(comp), f"6 largest comp"),
        (contour(contour(bgr, gt, GREEN), final, RED), "7 final vs GT"),
    ]
    return np.hstack([label(im, txt) for im, txt in steps])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--params-dir", default="results")
    ap.add_argument("--out", default="results/compare")
    ap.add_argument("--n", type=int, default=6, help="그림당 사진 수")
    a = ap.parse_args()

    pd_ = Path(a.params_dir)
    methods = {
        "1 default": dict(cs.DEFAULT),
        "2 baseline": cs.load_params(pd_ / "best_params.json"),
        "3 kmeans": cs.load_params(pd_ / "best_params_kmeans.json"),
        "4 hybrid": cs.load_params(pd_ / "best_params_hybrid.json"),
    }
    names = list(methods)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = []
    for r in cs.load_rows(data, "val"):
        bgr = cv2.imread(str(data / r["image_path"]), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(data / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        gt = np.where(gt > 127, 255, 0).astype(np.uint8)
        preds = []
        for p in methods.values():
            m = cs.segment(bgr, p)
            preds.append((m, cs.iou_dice(m, gt)[0]))
        recs.append(dict(id=r["image_id"], bgr=bgr, gt=gt, preds=preds,
                         iou={n: pr[1] for n, pr in zip(names, preds)}))

    with open(out / "compare_val.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image_id"] + names + ["hybrid_minus_baseline"])
        for x in recs:
            w.writerow([x["id"]] + [round(x["iou"][n], 4) for n in names]
                       + [round(x["iou"]["4 hybrid"] - x["iou"]["2 baseline"], 4)])

    gain = lambda x: x["iou"]["4 hybrid"] - x["iou"]["2 baseline"]
    groups = {
        "improved": sorted([x for x in recs if gain(x) > 0.05], key=gain, reverse=True),
        "worsened": sorted([x for x in recs if gain(x) < -0.05], key=gain),
        "still_fail": sorted([x for x in recs if x["iou"]["4 hybrid"] < 0.65], key=lambda x: x["iou"]["4 hybrid"]),
        "success": sorted([x for x in recs if min(x["iou"]["2 baseline"], x["iou"]["4 hybrid"]) >= 0.85],
                          key=lambda x: -x["iou"]["4 hybrid"]),
    }
    for g, xs in groups.items():
        if not xs:
            continue
        rows = [row(x["bgr"], x["gt"], x["preds"], names,
                    f"{x['id']}  baseline->hybrid IoU {x['iou']['2 baseline']:.2f} -> {x['iou']['4 hybrid']:.2f}")
                for x in xs[:a.n]]
        sheet = np.vstack([header(rows[0].shape[1], names)] + rows)
        cv2.imwrite(str(out / f"{g}.png"), sheet)
        print(f"{g:10s}: {len(xs):3d}장 (그림에는 상위 {min(a.n, len(xs))}장)")

    # 발표용 파이프라인 그림: 베이스라인이 잘 맞힌 사진 1장 + 스티커 때문에 틀린 사진 1장
    base = methods["2 baseline"]
    picks = groups["success"][:1] + groups["improved"][:1]
    for x in picks:
        cv2.imwrite(str(out / f"pipeline_{x['id']}.png"), pipeline_figure(x["bgr"], x["gt"], base))

    mean = {n: float(np.mean([x["iou"][n] for x in recs])) for n in names}
    print("val 평균 IoU:", {n: round(v, 3) for n, v in mean.items()})
    print(f"saved -> {out.resolve()}")


if __name__ == "__main__":
    main()
