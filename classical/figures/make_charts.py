"""PPT용 그래프 8장 (collect.py가 만든 캐시를 읽음).

  01 버전별 val·test Dice / 02 채널 비교 / 03 파라미터 민감도 / 04 실패 원인 전후
  05 사진 종류별 Dice / 06 추가 시도(ablation) / 07 test IoU 분포 / 08 픽셀 혼동행렬(val)

사용 예
  python make_charts.py --data C:\\data\\ISIC2018_preprocessed_256
"""
import numpy as np, cv2
from matplotlib.colors import LinearSegmentedColormap

from common import parse_args, setup_matplotlib, load_cache, unpack, TXT, TXT2, COLOR as C, NAME
import visualize_failures as vf

a = parse_args(__doc__)
plt = setup_matplotlib()
D = a.data
OUT = a.work / "charts"; OUT.mkdir(exist_ok=True)
R = load_cache(a.work, "results.pkl")
GRID = load_cache(a.work, "grid.pkl")
CH = load_cache(a.work, "channel.pkl")
AB = load_cache(a.work, "ablation.pkl")
VAL_C, TEST_C = "#9dc8f7", "#1b64be"   # 같은 파랑의 밝은/진한 단계 = 같은 지표의 두 데이터셋


def arr(split, m, k="dice"):
    return np.array([x[m][k] for x in R[split]])


def bar_end_label(ax, rects, fmt="{:.3f}", dy=0.008):
    for r in rects:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + dy, fmt.format(r.get_height()),
                ha="center", va="bottom", fontsize=10, color=TXT)


# 1) 버전별 Dice (val / test)
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ms = ["default", "baseline", "kmeans", "hybrid"]
x = np.arange(len(ms)); w = 0.36
v = [arr("val", m).mean() for m in ms]; t = [arr("test", m).mean() for m in ms]
r1 = ax.bar(x - w/2 - 0.01, v, w, color=VAL_C, label="검증셋 (val 300장)")
r2 = ax.bar(x + w/2 + 0.01, t, w, color=TEST_C, label="테스트셋 (test 300장, 1회 평가)")
bar_end_label(ax, r1); bar_end_label(ax, r2)
ax.set_xticks(x, [NAME[m] for m in ms]); ax.set_ylim(0.5, 0.82); ax.set_ylabel("평균 Dice")
ax.set_title("고전 기법 버전별 성능  (②→④ 개선: test Dice +0.079)", loc="left", fontsize=14, color=TXT)
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
fig.savefig(OUT / "01_versions_dice.png"); plt.close(fig)

# 2) 채널 비교 (두 지표 → 두 패널, 축 하나씩)
ch = sorted(CH, key=lambda k: CH[k]["dice"])
contrast = [CH[k]["contrast"] for k in ch]; dice = [CH[k]["dice"] for k in ch]
cols = [C["baseline"] if k.startswith("B") else "#c9c9c9" for k in ch]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, vals, title, fmt in [(axs[0], contrast, "피부와 병변의 값 차이 (중앙값, 0~255)", "{:.1f}"),
                             (axs[1], dice, "val Dice (다른 설정은 베이스라인과 동일)", "{:.3f}")]:
    bars = ax.barh(ch, vals, color=cols, height=0.6)
    for b, val in zip(bars, vals):
        ax.text(b.get_width(), b.get_y() + b.get_height()/2, "  " + fmt.format(val), va="center", fontsize=10, color=TXT)
    ax.set_title(title, loc="left", fontsize=12, color=TXT); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.18)
fig.suptitle("어떤 채널에서 병변이 가장 잘 보이나?  →  파랑(B)", x=0.01, ha="left", fontsize=14, color=TXT)
fig.text(0.01, -0.04, "피부는 붉어서 R이 가장 큰 값 → V(=max(R,G,B))는 사실상 R과 같아 대비가 작음.  "
         "멜라닌은 짧은 파장(파랑)을 많이 흡수 → 파랑 채널에서 병변이 가장 어두움.", fontsize=10, color=TXT2)
fig.savefig(OUT / "02_channel_comparison.png"); plt.close(fig)

# 3) 파라미터 민감도 (val, 54조합의 파라미터 값별 평균 Dice)
fig, axs = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
names = dict(channel="채널", hair_kernel="털 제거 커널 (0=끔)", blur="블러 크기", morph_kernel="모폴로지 크기")
for ax, (k, title) in zip(axs, names.items()):
    vals = sorted({g[k] for g in GRID}, key=lambda z: (isinstance(z, str), z))
    means = [np.mean([g["dice"] for g in GRID if g[k] == vv]) for vv in vals]
    best = {"channel": "blue", "hair_kernel": 0, "blur": 7, "morph_kernel": 11}[k]
    bars = ax.bar([str(vv) for vv in vals], means, color=[C["baseline"] if vv == best else "#c9c9c9" for vv in vals], width=0.6)
    bar_end_label(ax, bars, dy=0.003)
    ax.set_title(title, fontsize=12, color=TXT); ax.set_ylim(0.6, 0.72); ax.grid(axis="x", visible=False)
axs[0].set_ylabel("평균 val Dice")
fig.suptitle("파라미터별 영향 (54조합 평균, 파랑 = 선택된 값)  →  채널만 크게 영향, 블러·모폴로지는 ±0.01",
             x=0.01, y=1.06, ha="left", fontsize=13, color=TXT)
fig.savefig(OUT / "03_param_sensitivity.png"); plt.close(fig)

# ---- 원인 분류 (val): visualize_failures와 같은 규칙 ----
def causes(split, m):
    out = {}
    for x in R[split]:
        if x[m]["iou"] >= 0.65:
            continue
        bgr = cv2.imread(str(D / split / "images" / f"{x['id']}.png"))
        gt = cv2.imread(str(D / split / "masks" / f"{x['id']}_segmentation.png"), 0)
        gt = np.where(gt > 127, 255, 0).astype(np.uint8)
        pred = unpack(x, m)
        out[x["id"]] = vf.auto_cause(vf.features(bgr, gt, pred), x[m]["iou"]).split("+")
    return out

cb, ch_ = causes("val", "baseline"), causes("val", "hybrid")
labels = [("color_marker", "색 스티커"), ("dark_border", "어두운 테두리·그림자"), ("low_contrast", "저대비"),
          ("under_seg", "과소 분할"), ("small_lesion", "작은 병변"), ("over_seg", "과대 분할"), ("other", "기타")]
nb = [sum(k in v for v in cb.values()) for k, _ in labels]; nh = [sum(k in v for v in ch_.values()) for k, _ in labels]
fig, ax = plt.subplots(figsize=(9, 4.6))
y = np.arange(len(labels)); h = 0.38
b1 = ax.barh(y - h/2 - 0.01, nb, h, color=C["baseline"], label=f"② 베이스라인 (실패 {len(cb)}장)")
b2 = ax.barh(y + h/2 + 0.01, nh, h, color=C["hybrid"], label=f"④ 하이브리드 (실패 {len(ch_)}장)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_width() + 0.4, b.get_y() + b.get_height()/2, str(int(b.get_width())), va="center", fontsize=10, color=TXT)
ax.set_yticks(y, [l for _, l in labels]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("실패 사진 수 (IoU < 0.65, 한 장에 원인이 겹치면 각각 셈)")
ax.set_title("실패 원인별 개수 (val): 스티커·테두리 실패가 크게 줄고, 저대비는 그대로", loc="left", fontsize=13, color=TXT)
ax.legend(frameon=False, loc="lower right")
fig.savefig(OUT / "04_failure_causes_before_after.png"); plt.close(fig)

# 5) 원인별 Dice: 베이스라인 vs K-means vs 하이브리드 (val, 원인은 베이스라인 기준)
groups = [("성공했던 사진", lambda i: i not in cb)] + \
         [(lab, (lambda k: (lambda i: i in cb and k in cb[i]))(k)) for k, lab in labels[:3]] + \
         [("작은 병변", lambda i: i in cb and "small_lesion" in cb[i])]
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(groups)); w = 0.26
for j, m in enumerate(["baseline", "kmeans", "hybrid"]):
    vals = []; ns = []
    for _, f in groups:
        sel = [xx[m]["dice"] for xx in R["val"] if f(xx["id"])]; vals.append(np.mean(sel)); ns.append(len(sel))
    bars = ax.bar(x + (j - 1) * (w + 0.02), vals, w, color=C[m], label=NAME[m])
    bar_end_label(ax, bars, fmt="{:.2f}", dy=0.01)
ax.set_xticks(x, [f"{g}\n({sum(1 for xx in R['val'] if f(xx['id']))}장)" for g, f in groups])
ax.set_ylim(0, 1.05); ax.set_ylabel("평균 Dice"); ax.grid(axis="x", visible=False)
ax.set_title("사진 종류별 성능 (val): K-means는 스티커·테두리에 강하고 잘 되던 사진에 약함 → 하이브리드로 둘의 장점",
             loc="left", fontsize=12, color=TXT)
ax.legend(frameon=False, ncol=3, loc="upper right")
fig.savefig(OUT / "05_dice_by_condition.png"); plt.close(fig)

# 6) 추가 시도 (ablation, val)
base_key = next(k for k in AB if k.startswith("base"))
PRETTY = {"morph15": "모폴로지 15", "morph21": "모폴로지 21", "clahe": "CLAHE (저대비 겨냥)",
          "thr_x1.05": "Otsu 기준값 ×1.05", "thr_x1.10": "Otsu 기준값 ×1.10", "grabcut": "GrabCut 경계 다듬기"}
ab = [(PRETTY.get(k.split(" ")[0], k), AB[k] - AB[base_key]) for k in AB if k != base_key]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
bars = ax.barh([a for a, _ in ab], [d for _, d in ab], color="#c9c9c9", height=0.55)
for b, (_, d) in zip(bars, ab):
    ax.text(d - 0.001, b.get_y() + b.get_height()/2, f"{d:+.3f}", va="center", ha="right", fontsize=10, color=TXT)
ax.axvline(0, color=C["hybrid"], lw=2); ax.text(0.001, -0.75, f"④ 하이브리드 (val Dice {AB[base_key]:.3f})", color=TXT, fontsize=10)
ax.set_xlim(-0.058, 0.012); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("하이브리드 대비 val Dice 변화")
ax.set_title("추가로 시도한 고전 기법: 하이브리드를 넘는 것은 없었음", loc="left", fontsize=13, color=TXT)
fig.savefig(OUT / "06_ablation.png"); plt.close(fig)

# 7) 이미지별 IoU 분포 (test): 작은 다중 그림, 같은 x축
fig, axs = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
bins = np.linspace(0, 1, 21)
for ax, m in zip(axs, ["baseline", "hybrid"]):
    iou = arr("test", m, "iou")
    ax.hist(iou, bins=bins, color=C[m], rwidth=0.9)
    ax.axvline(0.65, color="#666666", lw=1.2, ls="--")
    ax.set_title(f"{NAME[m]}   평균 IoU {iou.mean():.3f} ± {iou.std():.3f}   실패 {int((iou < 0.65).sum())}장   IoU<0.1: {int((iou < 0.1).sum())}장",
                 loc="left", fontsize=11, color=TXT)
    ax.set_ylim(0, 50)
    ax.set_ylabel("사진 수"); ax.grid(axis="x", visible=False)
axs[1].set_xlabel("이미지별 IoU (점선 0.65 = 실패 기준)")
fig.suptitle("테스트셋 이미지별 IoU 분포: IoU가 0 근처인 '완전 실패'가 52장 → 20장으로 줄어 결과가 안정적", x=0.01, y=1.02, ha="left", fontsize=13, color=TXT)
fig.tight_layout()
fig.savefig(OUT / "07_iou_distribution_test.png"); plt.close(fig)

# 8) 픽셀 혼동행렬 (val, 팀 딥러닝 그림과 같은 형식)
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
def conf(split, m):
    tp = fp = fn = tn = 0
    for x in R[split]:
        gt = cv2.imread(str(D / split / "masks" / f"{x['id']}_segmentation.png"), 0) > 127
        p = unpack(x, m) > 0
        tp += (p & gt).sum(); fp += (p & ~gt).sum(); fn += (~p & gt).sum(); tn += (~p & ~gt).sum()
    return np.array([[tn, fp], [fn, tp]])
fig, axs = plt.subplots(2, 2, figsize=(9, 8))
for row, m in enumerate(["baseline", "hybrid"]):
    M = conf("val", m); N = M / M.sum(1, keepdims=True)
    for col, (mat, fmt, ttl) in enumerate([(M, "{:,}", "pixel counts"), (N, "{:.2%}", "row normalized")]):
        ax = axs[row, col]; ax.imshow(N, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=13,
                        color="white" if N[i, j] > 0.6 else TXT)
        ax.set_xticks([0, 1], ["background", "lesion"]); ax.set_yticks([0, 1], ["background", "lesion"])
        ax.set_xlabel("Prediction"); ax.set_ylabel("Ground truth")
        ax.set_title(f"{NAME[m]} | {ttl}", fontsize=12, color=TXT)
        for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("Validation 300 images | pixel confusion matrices (고전 기법)", x=0.01, ha="left", fontsize=14, color=TXT)
fig.tight_layout()
fig.savefig(OUT / "08_confusion_matrix_val.png"); plt.close(fig)
print("saved", sorted(p.name for p in OUT.iterdir()))
print("val causes base", dict(zip([l for l, _ in labels], nb)), "hybrid", dict(zip([l for l, _ in labels], nh)))
