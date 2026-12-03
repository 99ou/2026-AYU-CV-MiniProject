"""PPT용 사례 그림 7장: 사진 위 경계선 + 각 행 아래 조건 설명 (collect.py 먼저).

  01 개선된 사례 / 02 나빠진 사례 / 03 남은 실패 (val)
  04 test 성공 3장 / 05 test 실패 3장 / 06·07 파이프라인 단계별 (성공 / 스티커 실패)

사례 사진과 설명은 그림을 직접 보고 고른 것입니다. 파라미터나 데이터가 바뀌면 설명도 다시 확인해야 합니다.

사용 예
  python make_cases.py --data C:\\data\\ISIC2018_preprocessed_256
"""
import textwrap

import numpy as np, cv2
from matplotlib.lines import Line2D

from common import parse_args, setup_matplotlib, load as _load, unpack, draw, load_cache, GT_C, PR_C, TXT, TXT2, NAME
import classical_seg as cs

a = parse_args(__doc__)
plt = setup_matplotlib()
OUT = a.work / "cases"; OUT.mkdir(exist_ok=True)
R = load_cache(a.work, "results.pkl")
IDX = {s: {x["id"]: x for x in R[s]} for s in R}
PB = cs.load_params(a.params_dir / "best_params.json")


def load(split, i):
    return _load(a.data, split, i)


def pred(split, i, m):
    return unpack(IDX[split][i], m)


def legend(fig):
    fig.legend(handles=[Line2D([], [], color="#00c800", lw=2.5, label="정답 경계 (초록)"),
                        Line2D([], [], color="#ff2828", lw=2.5, label="예측 경계 (빨강)")],
               loc="upper right", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(1.0, 1.0))


def case_figure(rows, methods, title, path, split="val"):
    """rows: [(image_id, 조건 제목, 설명)]. 열: 원본 | 정답 | methods..."""
    ncol = 2 + len(methods)
    H = 3.75 * len(rows) + 0.7
    fig = plt.figure(figsize=(2.3 * ncol, H))
    gs = fig.add_gridspec(len(rows) * 2, ncol, height_ratios=[2.3, 1.15] * len(rows), hspace=0.32, wspace=0.04,
                          top=1 - 0.75 / H, bottom=0.01)
    for r, (i, cond, desc) in enumerate(rows):
        bgr, gt = load(split, i); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cells = [(rgb, "원본"), (draw(rgb, gt, GT_C), "정답")]
        for m in methods:
            cells.append((draw(draw(rgb, gt, GT_C), pred(split, i, m), PR_C),
                          f"{NAME[m]}\nIoU {IDX[split][i][m]['iou']:.2f}"))
        for c, (img, t) in enumerate(cells):
            ax = fig.add_subplot(gs[2 * r, c]); ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            ax.set_title(t, fontsize=10, color=TXT, pad=3)
        tax = fig.add_subplot(gs[2 * r + 1, :]); tax.axis("off")
        tax.text(0.0, 1.0, f"조건: {cond}   ({i})", fontsize=11.5, color=TXT, weight="bold", va="top")
        tax.text(0.0, 0.66, "\n".join(textwrap.wrap(desc, 22 * ncol)), fontsize=10, color=TXT2, va="top", linespacing=1.45)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=TXT, y=1 - 0.12 / H)
    legend(fig)
    fig.savefig(path); plt.close(fig)


# 1) 개선된 사례 (val)
case_figure([
    ("ISIC_0008552", "빨간 원형 스티커",
     "② 베이스라인: 스티커가 병변보다 크고, 파랑 채널에서 병변보다 더 어두워 '가장 큰 어두운 덩어리' 규칙이 스티커를 고름. "
     "④ 하이브리드: 결과가 사진 테두리에 닿아 K-means(색+위치)로 바꿨고, 가운데에 모인 색 그룹인 병변을 고름."),
    ("ISIC_0009599", "주황 원형 스티커",
     "주황색은 파랑 성분이 거의 없어 파랑 채널에서 아주 어둡게 보임 → 베이스라인이 스티커를 병변으로 선택. 하이브리드는 가운데 병변을 정확히 잡음."),
    ("ISIC_0009504", "흰색 장비(플라스틱 판)가 찍힘",
     "매우 밝은 판 때문에 Otsu 기준값이 밝은 쪽으로 끌려가 피부까지 전부 '어두운 쪽'으로 분류됨 → 사진 거의 전체를 병변으로 예측. 하이브리드는 색으로 나눠 병변만 잡음."),
    ("ISIC_0011143", "가장자리 조명 그림자(비네팅) + 작은 병변",
     "오른쪽 가장자리가 어둡게 찍혀 작은 병변보다 넓은 어두운 영역이 생김 → 베이스라인이 그쪽을 고름. 하이브리드는 가운데 작은 병변을 고름."),
], ["baseline", "kmeans", "hybrid"],
    "개선된 사례 (val): 가장자리 물체를 병변으로 오인하던 문제를 하이브리드가 해결", OUT / "01_improved_cases.png")

# 2) 나빠진 사례 (val)
case_figure([
    ("ISIC_0015009", "병변이 사진을 거의 꽉 채움",
     "병변이 커서 베이스라인 결과가 원래 테두리에 닿음 → 하이브리드 규칙이 '스티커일 수 있다'고 보고 K-means로 바꿈. "
     "K-means는 '가운데에 모인 색 그룹'을 찾는데, 병변이 화면 전체라 가장자리 피부 조각을 고름 (0.80 → 0.02)."),
    ("ISIC_0014746", "크고 색이 고르지 않은 병변",
     "역시 테두리에 닿아 K-means로 교체됨. 병변 안의 진한 부분과 연한 부분이 서로 다른 색 그룹으로 나뉘어 진한 가운데만 잡음 (0.89 → 0.29)."),
], ["baseline", "kmeans", "hybrid"],
    "나빠진 사례 (val, 30장): 전환 규칙이 '스티커'와 '큰 병변'을 구분하지 못함", OUT / "02_worsened_cases.png")

# 3) 남은 실패 (val): 저대비
case_figure([
    ("ISIC_0013159", "연한 분홍 병변 + 진한 보라색 피부 마커",
     "병변이 피부와 색·밝기 차이가 거의 없음. 사진 안의 보라색 펜 표시가 훨씬 진해서, 밝기로 찾든(Otsu) 색으로 찾든(K-means) 마커를 병변으로 고름."),
    ("ISIC_0015947", "작고 연한 병변 + 보라색 마커 선",
     "병변 주변의 보라색 선이 더 진하고 뚜렷해 K-means가 마커를 고름. 베이스라인은 가장자리 어두운 영역을 고름."),
    ("ISIC_0013304", "연한 분홍 병변 + 보라색 마커 + 자 눈금",
     "병변 경계가 흐리고 피부와 차이가 작음. 사람이 정한 단서(어두움·색·위치·크기)로는 진한 마커와 병변을 구분할 수 없음 → 고전 기법의 한계."),
], ["baseline", "kmeans", "hybrid"],
    "남은 실패 (val): 병변과 피부의 차이가 작은 '저대비' 사진", OUT / "03_remaining_failures.png")

# 4) 테스트셋 성공 3 / 실패 3 (하이브리드 기준, 과제 요구 그림)
case_figure([
    ("ISIC_0015034", "진하고 경계가 뚜렷한 병변", "피부와 대비가 크고 병변이 가운데 한 덩어리 → 베이스라인 그대로 사용, IoU 0.98."),
    ("ISIC_0015260", "색이 고르지 않은 병변, 주변 기포", "병변 안 진한 부분과 연한 부분이 섞였지만 파랑 채널에서는 피부보다 확실히 어두워 전체를 잡음 (0.97)."),
    ("ISIC_0012445", "털과 자 눈금이 있음", "가는 털과 눈금은 모폴로지 열림과 '가장 큰 덩어리' 선택에서 걸러져 병변만 남음 (0.97)."),
], ["baseline", "hybrid"], "테스트셋 성공 사례 3장 (④ 하이브리드 기준 IoU 상위)", OUT / "04_test_success.png", split="test")

case_figure([
    ("ISIC_0014792", "하이브리드 전환이 잘못 동작한 경우",
     "베이스라인이 피부 전체를 병변으로 잡아 테두리에 닿음 → K-means로 바뀌었지만 오른쪽 가장자리 피부 조각을 고름. 병변이 진한데도 실패한 사례."),
    ("ISIC_0013835", "연한 분홍 병변 + 보라색 마커",
     "병변이 피부와 거의 같은 색. 진한 보라색 마커 표시를 병변으로 고름 (저대비)."),
    ("ISIC_0012464", "털이 매우 빽빽함",
     "굵고 어두운 털이 사진을 덮어 털 덩어리가 병변보다 크고 어두움 → 털을 병변으로 잡음 (털 제거는 평균 성능이 나빠 꺼 둔 상태)."),
], ["baseline", "hybrid"], "테스트셋 실패 사례 3장 (④ 하이브리드 기준, 서로 다른 원인)", OUT / "05_test_failure.png", split="test")


# 5) 파이프라인 단계 그림 (발표용): 성공 1장 + 스티커 1장
def pipeline(split, i, title, path, show_hybrid=False):
    bgr, gt = load(split, i); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); p = PB
    ch = cs.to_channel(bgr, p["channel"]); bl = cv2.GaussianBlur(ch, (p["blur"], p["blur"]), 0)
    t, ot = cv2.threshold(bl, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["morph_kernel"],) * 2)
    mo = cv2.morphologyEx(cv2.morphologyEx(ot, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    co = cs.fill_holes(cs.select_component(mo, p["component"]))
    steps = [(rgb, "① 원본", "256×256 컬러"), (ch, "② 파랑 채널", "병변이 가장 어둡게 보임"),
             (bl, f"③ 블러 {p['blur']}×{p['blur']}", "피부 결·잡티를 뭉갬"),
             (ot, f"④ Otsu (기준값 {int(t)})", "기준보다 어두우면 흰색"),
             (mo, f"⑤ 모폴로지 {p['morph_kernel']}", "작은 점 제거·틈 메움"),
             (co, "⑥ 가장 큰 덩어리", "+ 구멍 메우기"),
             (draw(draw(rgb, gt, GT_C), co, PR_C), f"⑦ 결과 IoU {IDX[split][i]['baseline']['iou']:.2f}", "초록 정답 / 빨강 예측")]
    if show_hybrid:
        steps.append((draw(draw(rgb, gt, GT_C), pred(split, i, "hybrid"), PR_C),
                      f"⑧ 하이브리드 IoU {IDX[split][i]['hybrid']['iou']:.2f}", "테두리에 닿아 K-means로 교체"))
    fig, axs = plt.subplots(1, len(steps), figsize=(2.25 * len(steps), 3.0))
    for ax, (img, t1, t2) in zip(axs, steps):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(t1, fontsize=11, color=TXT, pad=4); ax.set_xlabel(t2, fontsize=9, color=TXT2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TXT, y=1.04)
    fig.savefig(path); plt.close(fig)


pipeline("val", "ISIC_0010447", "베이스라인 파이프라인 단계별 (성공 사례, val)", OUT / "06_pipeline_success.png")
pipeline("val", "ISIC_0008552",
         "같은 파이프라인이 실패하는 순간: ④에서 병변과 스티커가 모두 흰색 → ⑥에서 더 큰 스티커를 선택", OUT / "07_pipeline_sticker.png",
         show_hybrid=True)
print(sorted(p.name for p in OUT.iterdir()))
