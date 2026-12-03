# =============================================================================
# 같은 사진, 두 모델 : U-Net BCE(기존) vs BCE+Dice(개선) 예시 그림
#
# 개선으로 "실패 → 성공"이 된 val 사진 중에서, 기존 모델이 병변을 덜 칠했던
# 사진을 자동으로 골라 두 모델의 확률 지도와 결과를 나란히 보여준다.
#
# 필요한 것 (이미 있음, 재학습 필요 없음)
#   - runs/unet_bce/best.pt, runs/unet_bce_dice/best.pt
#   - evaluation/results/unet_improvement/paired_comparison.csv
#
# 실행 :  python plot_example.py                     → 자동으로 사진 선택
#         python plot_example.py ISIC_0015958        → 사진 직접 지정
# 결과 :  figures/example_<사진ID>.png
# =============================================================================
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data_preprocessing" / "preprocessed_data"
PAIRED = REPO / "evaluation" / "results" / "unet_improvement" / "paired_comparison.csv"
OUT = HERE / "figures"

MODELS = [("BCE (기존)", HERE / "runs" / "unet_bce" / "best.pt"),("BCE+Dice (개선)", HERE / "runs" / "unet_bce_dice" / "best.pt")]

# 한글 글꼴 (Windows: 맑은 고딕)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 전처리 담당 dataset.py와 같은 정규화
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(path):
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["epoch"]


def load_sample(image_id):
    with open(DATA / "val.csv", newline="", encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["image_id"] == image_id)
    image = np.asarray(Image.open(DATA / row["image_path"]).convert("RGB"))
    gt = np.asarray(Image.open(DATA / row["mask_path"]).convert("L")) > 0
    return image, gt


@torch.no_grad()
def predict(model, image):
    x = (image.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
    return torch.sigmoid(model(x))[0, 0].numpy()          # 픽셀별 병변 확률 (0~1)


def iou(pred, gt):
    union = (pred | gt).sum()
    return 1.0 if union == 0 else (pred & gt).sum() / union


def resolved_ids():
    """개선으로 실패 → 성공이 된 val 사진들 (IoU 향상이 큰 순서)"""
    with open(PAIRED, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["failed_before"] == "1" and r["failed_after"] == "0"]
    rows.sort(key=lambda r: -float(r["iou_delta"]))
    return [r["image_id"] for r in rows]


def pick_image(models):
    """해결된 사진 중 기존 모델이 병변을 '덜 칠한' 사진을 고른다."""
    for image_id in resolved_ids():
        image, gt = load_sample(image_id)
        pred = predict(models[0][1], image) > 0.5
        if pred.sum() < gt.sum():
            return image_id
    return resolved_ids()[0]


def main():
    models = [(name, *load_model(path)) for name, path in MODELS]   # (이름, 모델, 에폭)
    image_id = sys.argv[1] if len(sys.argv) > 1 else pick_image([(n, m) for n, m, _ in models])
    image, gt = load_sample(image_id)

    probs = [predict(model, image) for _, model, _ in models]
    scores = [iou(p > 0.5, gt) for p in probs]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for row, (name, model, epoch), prob, score in zip(axes, models, probs, scores):
        pred = prob > 0.5
        ratio = pred.sum() / max(gt.sum(), 1)

        row[0].imshow(image)
        row[0].contour(gt, levels=[0.5], colors="lime", linewidths=1.5)
        row[0].set_title("원본 + 정답 윤곽(초록)")

        im = row[1].imshow(prob, cmap="jet", vmin=0, vmax=1)
        row[1].set_title("확률 지도 (빨강 = 병변 확신)")
        fig.colorbar(im, ax=row[1], fraction=0.046, pad=0.02)

        row[2].imshow(pred, cmap="gray")
        row[2].set_title("예측 마스크 (확률 > 0.5)")

        row[3].imshow(image)
        row[3].contour(gt, levels=[0.5], colors="lime", linewidths=1.5)
        if pred.any():
            row[3].contour(pred, levels=[0.5], colors="red", linewidths=1.5)
        row[3].set_title(f"결과  IoU {score:.2f}  (면적비 {ratio:.2f})")

        color = "green" if score == max(scores) else "red"     # 더 잘한 쪽 = 초록 테두리
        for side in row[3].spines.values():
            side.set_edgecolor(color)
            side.set_linewidth(4)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"U-Net {name}\n(epoch {epoch})", fontsize=13)

    fig.suptitle(f"동일 사진 비교 ({image_id}, val)  |  초록 = 정답, 빨강 = 예측,  면적비 = 예측 넓이 / 정답 넓이",fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])          # 맨 위 제목 자리를 남겨 둔다
    OUT.mkdir(exist_ok=True)
    path = OUT / f"example_{image_id}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    print(f"사진: {image_id}  →  저장 완료: {path}")


if __name__ == "__main__":
    main()