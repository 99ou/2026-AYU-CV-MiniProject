"""하이브리드 이후 추가 개선 시도 (ablation). 검증(val) 세트에서만 실행합니다.

목적: 남은 실패(저대비·과소 분할·경계 부정확)를 겨냥한 고전 기법을 하나씩 더해 보고,
      효과가 있는지 같은 조건에서 비교해 결과표로 남깁니다. (효과 없는 시도도 기록)

비교 항목 (모두 best_params_hybrid.json을 기준으로 한 가지씩만 바꿈)
  base          : 현재 하이브리드
  morph15/21    : Otsu 모폴로지 커널 확대 (tune 후보 3/7/11 중 11이 최댓값이었으므로 범위 확인)
  clahe         : 파랑 채널에 CLAHE(국소 대비 강화) 후 Otsu       → 저대비 겨냥
  thr_x1.05/1.10: Otsu 기준값을 조금 높여 더 넓게 잡음            → 과소 분할 겨냥
  grabcut       : 하이브리드 결과를 시작점으로 GrabCut 경계 다듬기 → 경계 정확도 겨냥

사용 예
  python ablation.py --data C:\\data\\ISIC2018_preprocessed_256 --params results\\best_params_hybrid.json --out results
출력: results/ablation_val.csv, results/ablation_val.md (보고서에 붙일 표)
"""
import argparse
import csv
import copy
import time
from pathlib import Path

import cv2
import numpy as np

import classical_seg as cs


def otsu_variant(bgr, p, clahe=False, thr_scale=1.0, return_steps=False):
    """classical_seg의 Otsu 파이프라인과 같고, CLAHE와 기준값 배율만 선택적으로 추가."""
    gray = cs.to_channel(bgr, p["channel"])
    clean, _ = cs.remove_hair(bgr, gray, p["hair_kernel"], p["hair_thresh"])
    gray = cs.to_channel(clean, p["channel"])
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if p["blur"] > 1:
        gray = cv2.GaussianBlur(gray, (p["blur"], p["blur"]), 0)
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, m = cv2.threshold(gray, min(t * thr_scale, 255), 255, cv2.THRESH_BINARY_INV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"], p["morph_kernel"]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cs.select_component(m, p["component"])
    if p["fill_holes"]:
        m = cs.fill_holes(m)
    return m


def hybrid_variant(bgr, ph, **kw):
    """하이브리드와 같은 전환 규칙. Otsu 부분만 otsu_variant로 바꿈."""
    m = otsu_variant(bgr, ph["otsu"], **kw)
    if cs.touches_border(m) and (m > 0).mean() > ph["switch_area"]:
        m = cs.segment(bgr, ph["kmeans"])
    return m


def grabcut_refine(bgr, m, band=15, iters=3):
    """하이브리드 마스크 안쪽=확실한 병변, 바깥 띠=애매, 그 밖=확실한 배경으로 두고 GrabCut."""
    if not m.any():
        return m
    k = np.ones((band, band), np.uint8)
    sure_fg, maybe = cv2.erode(m, k), cv2.dilate(m, k)
    gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
    gc[maybe > 0] = cv2.GC_PR_BGD
    gc[m > 0] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    if not (gc == cv2.GC_FGD).any():
        gc[m > 0] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m
    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cs.fill_holes(cs.select_component(out, "largest"))


def variants(ph):
    def with_morph(mk):
        q = copy.deepcopy(ph)
        q["otsu"]["morph_kernel"] = mk
        return lambda b: hybrid_variant(b, q)
    return {
        "base (현재 하이브리드)": lambda b: hybrid_variant(b, ph),
        "morph15 (모폴로지 15)": with_morph(15),
        "morph21 (모폴로지 21)": with_morph(21),
        "clahe (저대비 겨냥)": lambda b: hybrid_variant(b, ph, clahe=True),
        "thr_x1.05 (과소 분할 겨냥)": lambda b: hybrid_variant(b, ph, thr_scale=1.05),
        "thr_x1.10 (과소 분할 겨냥)": lambda b: hybrid_variant(b, ph, thr_scale=1.10),
        "grabcut (경계 다듬기)": lambda b: grabcut_refine(b, hybrid_variant(b, ph)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--params", required=True, help="best_params_hybrid.json")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    ph = cs.load_params(a.params)
    assert ph.get("method") == "hybrid", "best_params_hybrid.json을 넣어 주세요"
    data = Path(a.data)
    imgs = [(cv2.imread(str(data / r["image_path"]), cv2.IMREAD_COLOR),
             cv2.imread(str(data / r["mask_path"]), cv2.IMREAD_GRAYSCALE))
            for r in cs.load_rows(data, "val")]

    rows = []
    for name, fn in variants(ph).items():
        I, D, T = [], [], []
        for bgr, gt in imgs:
            t0 = time.perf_counter()
            m = fn(bgr)
            T.append((time.perf_counter() - t0) * 1000)
            i, d = cs.iou_dice(m, gt)
            I.append(i); D.append(d)
        I = np.array(I)
        rows.append(dict(variant=name, dice=round(float(np.mean(D)), 4), iou=round(float(I.mean()), 4),
                         fail_iou_lt_065=int((I < 0.65).sum()), ms=round(float(np.mean(T)), 1)))
        r = rows[-1]
        print(f"{name:28s} Dice {r['dice']:.3f}  IoU {r['iou']:.3f}  fail {r['fail_iou_lt_065']:3d}  {r['ms']:6.1f}ms", flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "ablation_val.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    base = rows[0]["dice"]
    md = ["| 시도 | val Dice | 기준 대비 | val IoU | 실패(IoU<0.65) | ms/장 |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['dice']:.3f} | {r['dice'] - base:+.3f} | {r['iou']:.3f} | "
                  f"{r['fail_iou_lt_065']} | {r['ms']} |")
    (out / "ablation_val.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"saved -> {out.resolve() / 'ablation_val.md'}")


if __name__ == "__main__":
    main()
