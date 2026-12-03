"""같은 사진을 두 경로로 따라가는 전후 비교 그림 (test).

  before_after_steps_<id>.png : 위 줄 = ② 베이스라인 경로(실패), 아래 줄 = ④ 하이브리드 경로(성공)
  before_after_gallery.png    : 기존 코드는 놓치고 하이브리드는 잡은 test 사진 6장 요약

사용 예 (collect.py 먼저)
  python make_before_after.py --data C:\\data\\ISIC2018_preprocessed_256
"""
import textwrap

import cv2
import numpy as np

from common import parse_args, setup_matplotlib, load, unpack, draw, load_cache, GT_C, PR_C, TXT, TXT2
import classical_seg as cs

a = parse_args(__doc__)
plt = setup_matplotlib()
R = load_cache(a.work, "results.pkl")
IDX = {x["id"]: x for x in R["test"]}
PB = cs.load_params(a.params_dir / "best_params.json")
PK = cs.load_params(a.params_dir / "best_params_kmeans.json")
OUT = a.work / "before_after"; OUT.mkdir(exist_ok=True)


def kmeans_groups(bgr, p):
    """classical_seg.kmeans_mask와 같은 계산을 하면서 중간 결과(군집 번호, 중심 거리 점수)도 돌려줌."""
    b = cv2.GaussianBlur(bgr, (p["blur"], p["blur"]), 0) if p["blur"] > 1 else bgr
    lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    feats = lab[:, :, 1:] if p["color"] == "ab" else lab
    h, w = lab.shape[:2]
    small = cv2.resize(feats, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    cv2.setRNGSeed(42)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(small.reshape(-1, feats.shape[2]), p["k"], None, crit, 3, cv2.KMEANS_PP_CENTERS)
    F = feats.reshape(-1, feats.shape[2])
    labels = np.argmin(((F[:, None, :] - centers[None]) ** 2).sum(-1), 1).reshape(h, w)
    yy, xx = np.mgrid[:h, :w]
    dist = np.hypot(xx - w / 2, yy - h / 2) / np.hypot(w / 2, h / 2)
    score = [float(dist[labels == i].mean()) if (labels == i).any() else 9.0 for i in range(p["k"])]
    return labels, score, int(np.argmin(score))


def otsu_steps(bgr, p):
    ch = cs.to_channel(bgr, p["channel"])
    bl = cv2.GaussianBlur(ch, (p["blur"], p["blur"]), 0) if p["blur"] > 1 else ch
    t, ot = cv2.threshold(bl, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"],) * 2)
    mo = cv2.morphologyEx(cv2.morphologyEx(ot, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    return ch, int(t), ot, cs.fill_holes(cs.select_component(mo, p["component"]))


def show(ax, img, title, sub="", ok=None):
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        if ok is None:   # 흑백 마스크 칸은 흰 바탕과 구분되게 옅은 회색 테두리
            s.set_visible(img.ndim == 2); s.set_color("#c8c8c8"); s.set_linewidth(1)
        else:
            s.set_visible(True); s.set_color("#00a000" if ok else "#d62728"); s.set_linewidth(4)
    ax.set_title(title, fontsize=11, color=TXT, pad=4)
    if sub:
        ax.set_xlabel(sub, fontsize=9, color=TXT2)


def steps_figure(image_id, condition, why):
    bgr, gt = load(a.data, "test", image_id); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); rec = IDX[image_id]
    ch, t, ot, base = otsu_steps(bgr, PB)
    labels, score, les = kmeans_groups(bgr, PK)
    assert np.array_equal(base > 0, unpack(rec, "baseline") > 0), "베이스라인 재계산 불일치"
    # 군집을 각 군집의 평균색으로 칠한 그림 (색 3그룹이 보이게)
    poster = np.zeros_like(rgb)
    for k in range(PK["k"]):
        if (labels == k).any():
            poster[labels == k] = rgb[labels == k].mean(0)
    chosen = draw(poster, np.where(labels == les, 255, 0).astype(np.uint8), (255, 255, 255), 3)
    hyb = unpack(rec, "hybrid")
    border = base.copy(); border[2:-2, 2:-2] = 0
    touch = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB); touch[cv2.dilate(border, np.ones((7, 7), np.uint8)) > 0] = (255, 200, 0)

    fig, axs = plt.subplots(2, 5, figsize=(13, 6.6))
    show(axs[0, 0], rgb, "원본", condition)
    show(axs[0, 1], ch, "파랑 채널", "병변·방해물 모두 어둡게 보임")
    show(axs[0, 2], ot, f"Otsu (기준값 {t})", "어두운 곳 = 흰색")
    show(axs[0, 3], base, "가장 큰 덩어리", "더 큰 쪽을 병변으로 선택")
    show(axs[0, 4], draw(draw(rgb, gt, GT_C), base, PR_C), f"베이스라인 결과  IoU {rec['baseline']['iou']:.2f}", "실패: 병변을 놓침", ok=False)
    show(axs[1, 0], touch, "테두리에 닿았나?", "노란 부분 = 테두리와 닿은 곳 → 교체")
    show(axs[1, 1], poster, f"K-means 색 {PK['k']}그룹", "밝기 대신 색(Lab a·b)으로 나눔")
    show(axs[1, 2], chosen, "가운데에 모인 그룹", "중심 거리 " + " / ".join(f"{s:.2f}" for s in score))
    show(axs[1, 3], hyb, "정리 후 (모폴로지·덩어리)", "가운데 병변만 남음")
    show(axs[1, 4], draw(draw(rgb, gt, GT_C), hyb, PR_C), f"하이브리드 결과  IoU {rec['hybrid']['iou']:.2f}", "성공: 병변을 찾음", ok=True)
    fig.text(0.005, 0.73, "② 베이스라인\n(기존)", fontsize=12, color="#257de0", weight="bold", ha="left", va="center")
    fig.text(0.005, 0.30, "④ 하이브리드\n(개선)", fontsize=12, color="#f47230", weight="bold", ha="left", va="center")
    fig.subplots_adjust(left=0.09, wspace=0.06, hspace=0.42)
    fig.suptitle(f"같은 사진, 두 경로 ({image_id}, test)", x=0.01, ha="left", fontsize=14, color=TXT, y=1.0)
    fig.text(0.09, -0.03, "\n".join(textwrap.wrap(why, 120)), fontsize=10.5, color=TXT2, va="top")
    fig.savefig(OUT / f"before_after_steps_{image_id}.png"); plt.close(fig)


steps_figure("ISIC_0002438", "노란 원형 스티커",
             "노란색은 파랑 성분이 거의 없어 파랑 채널에서 병변보다 어둡고, 덩어리도 더 큼 → 베이스라인은 스티커를 고름. "
             "결과가 테두리에 닿아 하이브리드가 K-means로 바꾸고, 세 색 그룹 중 사진 가운데에 가장 모인 그룹(병변)을 고름.")
steps_figure("ISIC_0000449", "오른쪽 가장자리 그림자",
             "오른쪽 가장자리의 어두운 띠가 병변보다 넓어 베이스라인이 그쪽을 고름. 하이브리드는 테두리에 닿은 것을 보고 색 그룹으로 다시 찾아 가운데 병변을 고름.")
steps_figure("ISIC_0010351", "가장자리가 넓게 어두움",
             "가장자리 그림자 때문에 Otsu 기준값이 높아져 피부까지 '어두운 쪽'이 됨 → 베이스라인은 사진 거의 전체를 병변으로 예측. 하이브리드는 색으로 나눠 병변만 남김.")

# 요약 갤러리: 원본 | 베이스라인 | 하이브리드 를 2열 x 3줄
cases = [("ISIC_0002438", "노란 스티커"), ("ISIC_0008524", "주황 스티커"), ("ISIC_0002488", "하늘색 스티커 + 사진 전체 잡음"),
         ("ISIC_0010104", "가장자리 그림자"), ("ISIC_0010351", "가장자리 어두움 → 사진 전체 잡음"), ("ISIC_0013217", "보라색 마커·자 눈금")]
fig, axs = plt.subplots(3, 6, figsize=(14, 7.6))
for n, (i, cond) in enumerate(cases):
    r, c0 = n // 2, (n % 2) * 3
    bgr, gt = load(a.data, "test", i); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); rec = IDX[i]
    show(axs[r, c0], rgb, cond)
    show(axs[r, c0 + 1], draw(draw(rgb, gt, GT_C), unpack(rec, "baseline"), PR_C), f"베이스라인 {rec['baseline']['iou']:.2f}", ok=False)
    show(axs[r, c0 + 2], draw(draw(rgb, gt, GT_C), unpack(rec, "hybrid"), PR_C), f"하이브리드 {rec['hybrid']['iou']:.2f}", ok=True)
fig.subplots_adjust(wspace=0.05, hspace=0.25)
n_fixed = sum(1 for x in R["test"] if x["hybrid"]["iou"] - x["baseline"]["iou"] > 0.5)
fig.suptitle(f"기존 코드는 놓치고 하이브리드는 잡은 사례 (test, IoU가 0.5 넘게 오른 사진 {n_fixed}장 중 6장)",
             x=0.01, ha="left", fontsize=14, color=TXT, y=0.99)
fig.text(0.01, 0.01, "초록 = 정답 경계, 빨강 = 예측 경계, 숫자 = IoU.  빨간 테두리 = 실패, 초록 테두리 = 성공", fontsize=10, color=TXT2)
fig.savefig(OUT / "before_after_gallery.png"); plt.close(fig)
print("저장:", OUT)
