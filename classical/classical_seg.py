"""ISIC 2018 Task 1 고전 기법 베이스라인 (학습 없음).

파이프라인: 회색조 변환 → 블랙햇 털 제거(inpaint) → 블러 → Otsu(반전) →
           모폴로지(열림·닫힘) → 구멍 메우기 → 연결 요소 선택

입력: data_preprocessing/code/preprocess.py가 만든 ISIC2018_preprocessed_256 폴더
      ({split}.csv의 image_path, mask_path 열 사용, 마스크 0/255)

사용 예
  # 1) 검증 세트에서만 파라미터 탐색 (테스트 세트 사용 금지)
  python classical_seg.py tune --data /데이터/ISIC2018_preprocessed_256 --out results/classical
  # 2) 고정된 파라미터로 테스트 세트 1회 평가 + 예측 마스크 저장
  python classical_seg.py eval --data /데이터/ISIC2018_preprocessed_256 --split test \
      --params results/classical/best_params.json --out results/classical --save-masks
"""
import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

# 기본값(개선 전 베이스라인). improve 옵션은 실패 분석 후 켜는 개선 단계입니다.
DEFAULT = dict(
    channel="gray",          # gray | blue | lab_l
    hair_kernel=15,          # 블랙햇 구조 요소 크기 (0이면 털 제거 생략)
    hair_thresh=10,          # 블랙햇 응답 임계값
    blur=5,                  # 가우시안 블러 커널
    morph_kernel=5,          # 열림·닫힘 타원 커널
    fill_holes=True,
    component="largest",     # largest | center (개선: 테두리 제외 + 중심 가까운 것)
)


# ---------- 단계별 함수 ----------
def to_channel(bgr, channel):
    if channel == "blue":
        return bgr[:, :, 0]
    if channel == "lab_l":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def remove_hair(bgr, gray, k, thresh):
    """블랙햇(닫힘 - 원본)으로 가늘고 어두운 털을 찾고 inpaint로 채웁니다."""
    if k <= 0:
        return bgr, gray
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair = cv2.threshold(blackhat, thresh, 255, cv2.THRESH_BINARY)
    clean = cv2.inpaint(bgr, hair, 3, cv2.INPAINT_TELEA)
    return clean, hair


def fill_holes(mask):
    h, w = mask.shape
    flood = mask.copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)          # (0,0)이 배경이라고 가정
    return mask | cv2.bitwise_not(flood)


def select_component(mask, mode):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    idx = np.arange(1, n)
    if mode == "center":
        # 개선안: 이미지 테두리에 닿는 성분(검은 모서리·비네팅) 제외, 중심에 가까울수록 우대
        h, w = mask.shape
        x, y, bw, bh = (stats[idx, i] for i in range(4))
        touches = (x == 0) | (y == 0) | (x + bw >= w) | (y + bh >= h)
        keep = idx[~touches] if (~touches).any() else idx
        d = np.hypot(cents[keep, 0] - w / 2, cents[keep, 1] - h / 2) / np.hypot(w / 2, h / 2)
        score = stats[keep, cv2.CC_STAT_AREA] * (1.0 - 0.5 * d)
        best = keep[np.argmax(score)]
    else:
        best = idx[np.argmax(stats[idx, cv2.CC_STAT_AREA])]
    return np.where(labels == best, 255, 0).astype(np.uint8)


def segment(bgr, p, return_steps=False):
    steps = {}
    gray = to_channel(bgr, p["channel"])
    clean, hair = remove_hair(bgr, gray, p["hair_kernel"], p["hair_thresh"])
    gray = to_channel(clean, p["channel"])
    steps["hair"], steps["clean"] = hair, clean
    if p["blur"] > 1:
        gray = cv2.GaussianBlur(gray, (p["blur"], p["blur"]), 0)
    # 병변이 주변 피부보다 어두우므로 반전 Otsu
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    steps["otsu"] = m.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"], p["morph_kernel"]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = select_component(m, p["component"])
    if p["fill_holes"]:
        m = fill_holes(m)
    steps["final"] = m
    return (m, steps) if return_steps else m


# ---------- 평가 ----------
def iou_dice(pred, gt):
    p, g = pred > 0, gt > 0
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    s = p.sum() + g.sum()
    return (inter / union if union else 1.0), (2 * inter / s if s else 1.0)


def load_rows(data, split):
    # utf-8-sig: 팀 CSV 맨 앞의 BOM 문자를 자동으로 제거
    with open(Path(data) / f"{split}.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run(data, split, p, save_dir=None):
    data = Path(data)
    rows, out = load_rows(data, split), []
    for r in rows:
        bgr = cv2.imread(str(data / r["image_path"]), cv2.IMREAD_COLOR)   # OpenCV는 BGR
        gt = cv2.imread(str(data / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter()
        pred = segment(bgr, p)
        ms = (time.perf_counter() - t0) * 1000
        iou, dice = iou_dice(pred, gt)
        out.append(dict(image_id=r["image_id"], iou=iou, dice=dice, ms=ms))
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(save_dir) / f"{r['image_id']}_pred.png"), pred)
    return out


def summary(res):
    a = lambda k: np.array([r[k] for r in res])
    return dict(n=len(res),
                iou_mean=a("iou").mean(), iou_std=a("iou").std(),
                dice_mean=a("dice").mean(), dice_std=a("dice").std(),
                ms_mean=a("ms").mean(),
                fail_iou_lt_065=int((a("iou") < 0.65).sum()))


def write_results(res, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader(); w.writerows(res)


# ---------- CLI ----------
def tune(args):
    grid = dict(channel=["gray", "blue"], hair_kernel=[0, 9, 15], blur=[3, 5, 7],
                morph_kernel=[3, 7, 11], component=["largest"] + (["center"] if args.improve else []))
    best, log = None, []
    for combo in itertools.product(*grid.values()):
        p = {**DEFAULT, **dict(zip(grid, combo))}
        s = summary(run(args.data, "val", p))
        log.append({**p, **s})
        if best is None or s["dice_mean"] > best[1]["dice_mean"]:
            best = (p, s)
        print(f"{combo} val Dice={s['dice_mean']:.4f} IoU={s['iou_mean']:.4f}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    name = "best_params_improved.json" if args.improve else "best_params.json"
    (out / name).write_text(json.dumps(best[0], indent=2, ensure_ascii=False))
    write_results(log, out / name.replace(".json", "_grid.csv"))
    print("best:", best[0], best[1])


def evaluate(args):
    p = {**DEFAULT, **json.loads(Path(args.params).read_text())} if args.params else DEFAULT
    out = Path(args.out)
    res = run(args.data, args.split, p, out / f"pred_{args.split}" if args.save_masks else None)
    tag = Path(args.params).stem if args.params else "default"
    write_results(res, out / f"{args.split}_{tag}_per_image.csv")
    s = summary(res)
    (out / f"{args.split}_{tag}_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune"); t.add_argument("--data", required=True)
    t.add_argument("--out", default="results/classical"); t.add_argument("--improve", action="store_true")
    e = sub.add_parser("eval"); e.add_argument("--data", required=True)
    e.add_argument("--split", default="val", choices=["val", "test"])
    e.add_argument("--params"); e.add_argument("--out", default="results/classical")
    e.add_argument("--save-masks", action="store_true")
    a = ap.parse_args()
    tune(a) if a.cmd == "tune" else evaluate(a)
