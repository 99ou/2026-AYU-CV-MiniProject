# =============================================================================
# U-Net 원래 모델(BCE) vs 개선 모델(BCE+Dice) 비교 그림 만들기
#
# 1) learning_curves.png  : 두 모델의 학습 곡선 (train/val 손실, val Dice)
# 2) confusion_matrix.png : val 300장 픽셀 혼동행렬 (픽셀 수 / 행 기준 비율)
#
# 필요한 것 (이미 있음, 재학습 필요 없음)
#   - runs/unet_bce/history.csv, runs/unet_bce_dice/history.csv
#   - evaluation/runs/unet_val_cpu/predictions, unet_bce_dice_val_cpu/predictions
#   - data_preprocessing/preprocessed_data/val 정답 마스크
#
# 실행 :  python plot_compare.py      → 결과는 U-Net/figures/ 에 저장
# =============================================================================
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data_preprocessing" / "preprocessed_data"
OUT = HERE / "figures"

# (그림에 쓸 이름, 학습 기록 폴더, benchmark 예측 폴더)
MODELS = [
    ("BCE", HERE / "runs" / "unet_bce",REPO / "evaluation" / "runs" / "unet_val_cpu" / "predictions"),
    ("BCE+Dice", HERE / "runs" / "unet_bce_dice",REPO / "evaluation" / "runs" / "unet_bce_dice_val_cpu" / "predictions"),
]


def read_history(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def to_binary(path):
    """마스크 그림을 0/1로 바꾼다. (0/1로 저장됐든 0/255로 저장됐든 모두 처리)"""
    a = np.array(Image.open(path).convert("L"))
    return a >= 128 if a.max() > 1 else a > 0


def plot_curves():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (name, run, _) in zip(axes[:2], MODELS):
        h = read_history(run / "history.csv")
        ax.plot(h["epoch"], h["train_loss"], label="train loss")
        ax.plot(h["epoch"], h["val_loss"], label="val loss")
        ax.set(title=f"U-Net | {name} loss", xlabel="epoch", ylabel="loss")
        ax.legend()

    ax = axes[2]
    for name, run, _ in MODELS:
        h = read_history(run / "history.csv")
        best = int(np.argmax(h["val_dice"]))
        line, = ax.plot(h["epoch"], h["val_dice"], label=f"{name} (best ep {int(h['epoch'][best])}: {h['val_dice'][best]:.4f})")
        ax.plot(h["epoch"][best], h["val_dice"][best], "o", color=line.get_color())
    ax.set(title="U-Net | validation Dice", xlabel="epoch", ylabel="val Dice")
    ax.legend()

    fig.suptitle("U-Net learning curves (loss values are not comparable between BCE and BCE+Dice)")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=150)
    plt.close(fig)


def confusion(pred_dir):
    """val 300장 전체 픽셀을 합친 혼동행렬 [[TN, FP], [FN, TP]]"""
    with open(DATA / "val.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cm = np.zeros((2, 2), dtype=np.int64)
    for r in rows:
        gt = to_binary(DATA / r["mask_path"])
        pred = to_binary(pred_dir / f"{r['image_id']}_pred.png")
        cm[0, 0] += np.sum(~gt & ~pred)
        cm[0, 1] += np.sum(~gt & pred)
        cm[1, 0] += np.sum(gt & ~pred)
        cm[1, 1] += np.sum(gt & pred)
    return cm, len(rows)


def draw(ax, mat, title, fmt):
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max())
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i, j] > mat.max() / 2 else "black"
            ax.text(j, i, fmt(mat[i, j]), ha="center", va="center", color=color, fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["background", "lesion"],yticklabels=["background", "lesion"], xlabel="Prediction", ylabel="Ground truth", title=title)


def plot_confusion():
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row, (name, run, pred_dir) in zip(axes, MODELS):
        cm, n = confusion(pred_dir)
        norm = cm / cm.sum(axis=1, keepdims=True) * 100
        # best.pt로 저장된 에폭 = val Dice가 처음으로 가장 높았던 에폭
        h = read_history(run / "history.csv")
        ep = int(h["epoch"][np.argmax(h["val_dice"])])
        draw(row[0], cm, f"U-Net {name} (epoch {ep}) | pixel counts", lambda v: f"{int(v):,}")
        draw(row[1], norm, f"U-Net {name} (epoch {ep}) | row normalized", lambda v: f"{v:.2f}%")
        print(f"{name}: lesion recall {norm[1, 1]:.2f}%, background correct {norm[0, 0]:.2f}%")
    fig.suptitle(f"U-Net validation ({n} images) pixel confusion matrices (not mean per-image scores)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plot_curves()
    plot_confusion()
    print(f"저장 완료: {OUT}")