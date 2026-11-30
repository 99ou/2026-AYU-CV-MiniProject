"""ISIC 2018 Task 1 고전 기법 (학습 없음).

method=otsu   (베이스라인, 계획서): 채널 선택 → 블랙햇 털 제거(inpaint) → 블러 → Otsu(반전)
                                    → 모폴로지(열림·닫힘) → 최대 연결 요소 → 구멍 메우기
method=kmeans (개선 실험): Lab 색 군집화 → 가운데에 모인 군집 = 병변 → 모폴로지 → 연결 요소
method=hybrid (개선안): 평소 Otsu, Otsu 결과가 테두리에 닿고 면적이 크면 K-means로 교체

tune 순서: otsu → kmeans → hybrid (hybrid는 앞의 두 결과 파일을 읽어 전환 기준만 고름)
  python classical_seg.py tune --data D --out results
  python classical_seg.py tune --data D --out results --method kmeans
  python classical_seg.py tune --data D --out results --method hybrid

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
    method="otsu",           # otsu(베이스라인) | kmeans(개선: 색 군집화)
    k=3,                     # kmeans 군집 수
    color="lab",             # kmeans 색 특징: lab(L,a,b) | ab(색만, 밝기 무시)
    # hybrid 전용. 팀 공통 평가(evaluation/benchmark.py)는 DEFAULT에 없는 키를 거부하므로 여기 선언해 둠
    switch_area=0.0,         # Otsu 결과가 테두리에 닿고 이 면적 비율보다 크면 K-means로 교체
    otsu=None,               # hybrid의 Otsu 쪽 파라미터 (dict)
    kmeans=None,             # hybrid의 K-means 쪽 파라미터 (dict)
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


def kmeans_mask(bgr, p):
    """색 군집화로 병변 후보를 찾습니다 (학습 없음, 사진 한 장의 픽셀만 사용).

    1) Lab 색공간으로 바꿔 픽셀을 색이 비슷한 k개 그룹으로 나눔
    2) 각 그룹이 사진 가운데에 얼마나 모여 있는지 계산
       - 피부: 사진 전체에 퍼져 있음
       - 스티커·어두운 테두리: 가장자리에 몰려 있음
       - 병변: 가운데에 몰려 있음  → '가운데 집중도'가 가장 높은 그룹 = 병변
    """
    if p["blur"] > 1:
        bgr = cv2.GaussianBlur(bgr, (p["blur"], p["blur"]), 0)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    feats = lab[:, :, 1:] if p["color"] == "ab" else lab
    h, w = lab.shape[:2]
    small = cv2.resize(feats, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    X = small.reshape(-1, feats.shape[2])
    cv2.setRNGSeed(42)                                   # 재현성: 같은 입력 → 같은 결과
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(X, p["k"], None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # 전체 해상도 픽셀을 가장 가까운 중심에 배정
    F = feats.reshape(-1, feats.shape[2])
    labels = np.argmin(((F[:, None, :] - centers[None]) ** 2).sum(-1), 1).reshape(h, w)
    # 가운데 집중도: 중심에서의 정규화 거리 평균이 작을수록 가운데에 모임
    yy, xx = np.mgrid[:h, :w]
    dist = np.hypot(xx - w / 2, yy - h / 2) / np.hypot(w / 2, h / 2)
    score = [dist[labels == i].mean() if (labels == i).any() else 9 for i in range(p["k"])]
    lesion = int(np.argmin(score))
    return np.where(labels == lesion, 255, 0).astype(np.uint8)


# 방법별로 실제 쓰는 파라미터 (저장할 때 이것만 남김)
KEYS = dict(
    otsu=["method", "channel", "hair_kernel", "hair_thresh", "blur", "morph_kernel",
          "fill_holes", "component"],
    kmeans=["method", "k", "color", "blur", "morph_kernel", "fill_holes", "component"],
)


def clean_params(p):
    """방법에 필요 없는 값(예: K-means의 channel)을 빼고 저장용 dict를 만듭니다."""
    if p.get("method") == "hybrid":
        return dict(method="hybrid", switch_area=p["switch_area"],
                    otsu=clean_params(p["otsu"]), kmeans=clean_params(p["kmeans"]))
    m = p.get("method", "otsu")
    return {k: p[k] for k in KEYS[m] if k in p} | {"method": m}


def load_params(path):
    """저장된 json을 읽어 빠진 값은 기본값으로 채웁니다."""
    q = json.loads(Path(path).read_text())
    if q.get("method") == "hybrid":
        return dict(method="hybrid", switch_area=q.get("switch_area", 0.0),
                    otsu={**DEFAULT, **q["otsu"]}, kmeans={**DEFAULT, **q["kmeans"]})
    return {**DEFAULT, **q}


def touches_border(m):
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return len(xs) > 0 and bool(xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1)


def segment(bgr, p, return_steps=False):
    steps = {}
    if p.get("method") == "hybrid":
        # 개선안: 평소엔 Otsu. Otsu 결과가 테두리에 닿고 일정 면적보다 크면
        # (스티커·어두운 테두리를 잡았을 가능성) K-means 결과로 교체
        # 빠진 값은 기본값으로 채워서 사용 (json을 load_params 없이 바로 넣어도 동작하게)
        m, steps = segment(bgr, {**DEFAULT, **p["otsu"]}, return_steps=True)
        steps["used"] = "otsu"
        if touches_border(m) and (m > 0).mean() > p["switch_area"]:
            m, steps = segment(bgr, {**DEFAULT, **p["kmeans"]}, return_steps=True)
            steps["used"] = "kmeans"
        return (m, steps) if return_steps else m
    if p.get("method") == "kmeans":
        m = kmeans_mask(bgr, p)
        steps["otsu"] = m.copy()          # 시각화 호환: '분할 직후' 칸에 군집 결과 표시
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"], p["morph_kernel"]))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        m = select_component(m, p["component"])
        if p["fill_holes"]:
            m = fill_holes(m)
        steps["final"] = m
        return (m, steps) if return_steps else m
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
    f = lambda x: round(float(x), 4)
    return dict(n=len(res),
                iou_mean=f(a("iou").mean()), iou_std=f(a("iou").std()),
                dice_mean=f(a("dice").mean()), dice_std=f(a("dice").std()),
                ms_mean=f(a("ms").mean()),
                fail_iou_lt_065=int((a("iou") < 0.65).sum()))


def write_results(res, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader(); w.writerows(res)


# ---------- CLI ----------
def tune(args):
    out = Path(args.out)
    if args.method == "hybrid":
        # Otsu·K-means는 각자 먼저 tune해 둔 최적값을 그대로 쓰고, 전환 기준만 val에서 고름
        need = [out / "best_params.json", out / "best_params_kmeans.json"]
        miss = [str(x) for x in need if not x.exists()]
        if miss:
            raise SystemExit("먼저 otsu, kmeans를 각각 tune 하세요. 없는 파일: " + ", ".join(miss))
        po, pk = load_params(need[0]), load_params(need[1])
        best, log = None, []
        for sa in [0.0, 0.1, 0.2, 0.3, 0.4]:
            p = dict(method="hybrid", switch_area=sa, otsu=po, kmeans=pk)
            s = summary(run(args.data, "val", p))
            log.append({"switch_area": sa, **s})
            if best is None or s["dice_mean"] > best[1]["dice_mean"]:
                best = (p, s)
            print(f"switch_area={sa} val Dice={s['dice_mean']:.4f} IoU={s['iou_mean']:.4f} fail={s['fail_iou_lt_065']}")
        (out / "best_params_hybrid.json").write_text(json.dumps(clean_params(best[0]), indent=2, ensure_ascii=False))
        write_results(log, out / "best_params_hybrid_grid.csv")
        print("best:", clean_params(best[0]), best[1])
        return
    if args.method == "kmeans":
        grid = dict(method=["kmeans"], k=[2, 3, 4], color=["lab", "ab"], blur=[5],
                    morph_kernel=[7, 11, 15], component=["largest", "center"], hair_kernel=[0])
    else:
        grid = dict(channel=["gray", "blue"], hair_kernel=[0, 9, 15], blur=[3, 5, 7],
                    morph_kernel=[3, 7, 11], component=["largest"] + (["center"] if args.improve else []))
    best, log = None, []
    for combo in itertools.product(*grid.values()):
        p = {**DEFAULT, **dict(zip(grid, combo))}
        s = summary(run(args.data, "val", p))
        log.append({**clean_params(p), **s})
        if best is None or s["dice_mean"] > best[1]["dice_mean"]:
            best = (p, s)
        print(f"{combo} val Dice={s['dice_mean']:.4f} IoU={s['iou_mean']:.4f}")
    out.mkdir(parents=True, exist_ok=True)
    name = ("best_params_kmeans.json" if args.method == "kmeans"
            else "best_params_improved.json" if args.improve else "best_params.json")
    (out / name).write_text(json.dumps(clean_params(best[0]), indent=2, ensure_ascii=False))
    write_results(log, out / name.replace(".json", "_grid.csv"))
    print("best:", clean_params(best[0]), best[1])


def evaluate(args):
    p = load_params(args.params) if args.params else DEFAULT
    out = Path(args.out)
    tag = Path(args.params).stem if args.params else "default"
    # 방법마다 다른 폴더에 저장 (베이스라인·하이브리드 예측이 서로 덮어쓰지 않게)
    res = run(args.data, args.split, p, out / f"pred_{args.split}_{tag}" if args.save_masks else None)
    write_results(res, out / f"{args.split}_{tag}_per_image.csv")
    s = summary(res)
    (out / f"{args.split}_{tag}_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune"); t.add_argument("--data", required=True)
    t.add_argument("--out", default="results/classical"); t.add_argument("--improve", action="store_true")
    t.add_argument("--method", default="otsu", choices=["otsu", "kmeans", "hybrid"])
    e = sub.add_parser("eval"); e.add_argument("--data", required=True)
    e.add_argument("--split", default="val", choices=["val", "test"])
    e.add_argument("--params"); e.add_argument("--out", default="results/classical")
    e.add_argument("--save-masks", action="store_true")
    a = ap.parse_args()
    tune(a) if a.cmd == "tune" else evaluate(a)
