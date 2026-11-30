# =============================================================================
# U-Net 학습 코드 - 개선 버전 (7팀 / ISIC 2018 Task 1 피부 병변 분할)
#
# 기존 train.py(BCE)와 모든 조건이 같고, 손실 함수만 BCE + Dice로 바꾼 버전이다.
#
# [개선 근거] 검증 세트에서 U-Net이 실패한(IoU < 0.65) 36장을 분석한 결과
#   - 과소 분할(예측이 정답보다 작음) 22장, 과대 분할(예측이 정답보다 큼) 14장
#   - 병변이 이미지의 5% 미만인 작은 병변에서 Dice가 더 낮음 (0.84 vs 0.90)
# [가설] BCE는 픽셀마다 손실을 평균하므로, 배경이 대부분인 이미지에서는
#   애매한 경계 픽셀을 배경으로 판단해도 손실이 작다 → 예측이 작아지는 과소 분할.
#   Dice 손실은 이미지마다 '예측과 정답이 겹친 비율'로 계산하므로,
#   병변을 덜 잡으면 손실이 바로 커지고 병변 크기와 상관없이 모든 이미지가 같은 비중을 갖는다.
#   → BCE + Dice를 쓰면 과소 분할과 작은 병변 실패가 줄어들 것이다.
#
# 모델   : segmentation_models_pytorch(smp)의 U-Net
#          인코더 = ImageNet으로 사전학습된 ResNet34
# 조건   : Adam lr 1e-4, 배치 16, 40 에폭, 시드 42
# 데이터 : 전처리 담당이 만든 data_preprocessing/preprocessed_data
#          train 900장(학습), val 300장(모델 선택), test 300장(여기서는 사용 안 함)
# 손실   : BCE 50% + Soft Dice 50%  (기존 train.py와 달라진 유일한 부분)
# 결과   : runs/unet_bce_dice/best.pt, history.csv, curves.png  (기존 runs/unet_bce는 건드리지 않음)
#
# 실행 :  python train_improved.py
# =============================================================================
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

# ---------- 경로 ----------
# 이 파일 위치: <저장소>/U-Net/train_improved.py  →  parents[1] = <저장소>
# 어느 폴더에서 실행하든 저장소 위치를 정확히 찾기 위해 파일 위치를 기준으로 계산한다.
REPO = Path(__file__).resolve().parents[1]

# 전처리 담당의 dataset.py를 복사하지 않고 그대로 불러오기 위해,
# 그 폴더를 파이썬이 모듈을 찾는 경로(sys.path) 맨 앞에 추가한다.
# → 데이터 분할·정규화·증강이 팀 전체에서 똑같이 유지된다.
sys.path.insert(0, str(REPO / "data_preprocessing" / "code"))
from dataset import ISICDataset

DATA = REPO / "data_preprocessing" / "preprocessed_data"   # 256x256 전처리 이미지와 마스크
RUNS = Path(__file__).resolve().parent / "runs"             # 학습 결과를 저장할 폴더

# ---------- 학습 조건 (계획서) ----------
# WORKERS: 데이터를 미리 읽어 두는 보조 프로세스 수. Windows에서 에러가 나면 0으로 바꾼다.
EPOCHS, BATCH, LR, SEED, WORKERS = 40, 16, 1e-4, 42, 2


# ---------- [개선] BCE + Dice 손실 ----------
class BCEDiceLoss(nn.Module):
    """BCE 50% + Soft Dice 50%.

    - BCE : 픽셀마다 정답(0/1)과 예측 확률을 비교한다 (기존 train.py의 손실).
    - Dice: 이미지마다 '예측과 정답이 겹친 비율'로 계산한다. 병변 크기와 상관없이
            모든 이미지가 같은 비중을 가지므로, 병변을 덜 잡거나 작은 병변을 놓치면 손실이 크게 커진다.
    - Soft: 0.5로 자르지 않고 확률을 그대로 써서 미분이 가능하게 만든 Dice.
    - 두 손실을 반반 섞는 이유: Dice만 쓰면 학습 초반이 불안정할 수 있어서,
      픽셀 단위로 안정적인 BCE와 함께 쓴다.
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()   # 기존과 같은 BCE

    def forward(self, logits, target):
        prob = torch.sigmoid(logits).flatten(1)   # (배치, 1, 256, 256) → (배치, 65536) 확률
        t = target.flatten(1)                     # 정답 마스크도 같은 모양으로 편다
        # 이미지별 Dice = 2*교집합 / (예측 합 + 정답 합). 분모가 0이 되지 않도록 양쪽에 +1
        dice = (2 * (prob * t).sum(1) + 1) / (prob.sum(1) + t.sum(1) + 1)
        return 0.5 * self.bce(logits, target) + 0.5 * (1 - dice).mean()


@torch.no_grad()   # 검증은 학습이 아니므로 기울기를 계산하지 않는다 (메모리·시간 절약)
def validate(model, loader, loss_fn, device):
    """검증셋(val 300장)의 평균 손실과 이미지별 Dice 평균을 돌려준다."""
    model.eval()   # 평가 모드: BatchNorm이 학습 중 모아 둔 통계를 고정해서 사용
    total_loss, dices = 0.0, []
    for batch in loader:
        x, y = batch["image"].to(device), batch["mask"].to(device)
        logits = model(x)                                   # (배치, 1, 256, 256) 점수
        total_loss += loss_fn(logits, y).item() * x.size(0) # 배치 평균 × 장수 → 나중에 전체 평균

        # 확률 0.5 초과를 병변(1)으로 이진화한 뒤 이미지마다 Dice를 계산한다.
        # (픽셀을 전부 합쳐서 계산하면 큰 병변이 점수를 지배하므로 이미지별로 계산)
        pred = (torch.sigmoid(logits) > 0.5).float().flatten(1)
        gt = y.flatten(1)
        denom = pred.sum(1) + gt.sum(1)
        dice = 2 * (pred * gt).sum(1) / denom.clamp(min=1)  # 0으로 나누기 방지
        dice[denom == 0] = 1.0                              # 예측·정답이 모두 비어 있으면 완벽히 맞춘 것
        dices.append(dice.cpu())
    dices = torch.cat(dices)                                # 300장의 Dice를 하나로 이어 붙임
    return total_loss / len(dices), dices.mean().item()


def plot_curves(rows, out_png):
    """학습 곡선: 왼쪽 = train/val 손실, 오른쪽 = val Dice."""
    import matplotlib
    matplotlib.use("Agg")              # 창을 띄우지 않고 파일로만 저장
    import matplotlib.pyplot as plt
    ep = [r[0] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, [r[1] for r in rows], label="train loss")
    ax[0].plot(ep, [r[2] for r in rows], label="val loss")
    ax[1].plot(ep, [r[3] for r in rows], label="val Dice")
    for a, title in zip(ax, ["Loss", "Validation Dice"]):
        a.set_xlabel("epoch"); a.set_title(title); a.legend(); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_png, dpi=100); plt.close(fig)


def main():
    # ---------- 결과 폴더 ----------
    out = RUNS / "unet_bce_dice"            # [개선] 기존 결과(unet_bce)와 다른 폴더에 저장
    if (out / "best.pt").exists():         # 기존 결과를 실수로 덮어쓰지 않도록 여기서 멈춘다
        sys.exit(f"{out} 에 이미 best.pt 가 있습니다. 폴더 이름을 바꾸거나 옮긴 뒤 다시 실행하세요.")
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 재현성: 모든 난수를 시드 42로 고정 ----------
    # (디코더 초기값, 셔플 순서 등이 매번 같아진다. GPU 연산 특성상 아주 작은 차이는 남을 수 있다)
    random.seed(SEED); np.random.seed(SEED)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| 저장 위치:", out)

    # ---------- 데이터 ----------
    # train: 뒤집기·90도 회전 증강 ON / val: 증강 OFF
    # test : 여기서는 절대 불러오지 않는다 (학습·모델 선택에 쓰면 안 됨, 최종 평가 때 한 번만)
    train_ds = ISICDataset(DATA, "train")
    val_ds = ISICDataset(DATA, "val")
    # DataLoader: 16장씩 묶어 배치로 만든다. 학습셋은 에폭마다 순서를 섞되, 섞는 방식은 시드로 고정.
    # persistent_workers=False: 보조 프로세스를 에폭마다 새로 만들어야 set_epoch(증강 변경)가 반영된다.
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED), num_workers=WORKERS, persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS)

    # ---------- 모델 / 손실 / 옵티마이저 ----------
    # U-Net: 인코더(ResNet34, ImageNet 사전학습)가 해상도를 줄이며 특징을 뽑고,
    #        디코더가 스킵 연결로 위치 정보를 받아 256x256 마스크로 복원한다.
    # classes=1: 병변/배경 이진 분할 → 출력 1채널(logit, sigmoid 전 점수)
    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(device)
    # [개선] 기존: nn.BCEWithLogitsLoss()  →  개선: BCE + Dice
    # (모델 출력은 기존과 같이 logit 그대로 두고, 손실 안에서 sigmoid를 적용한다)
    loss_fn = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)   # 기울기를 보고 가중치를 고치는 역할

    # ---------- 학습 ----------
    rows, best_dice = [], -1.0                 # rows: 에폭별 기록 → history.csv, curves.png
    for epoch in range(1, EPOCHS + 1):
        train_ds.set_epoch(epoch)              # 에폭 번호가 바뀌어야 증강도 매번 달라진다
        model.train()                          # 학습 모드 (BatchNorm이 현재 배치 통계 사용)
        running = 0.0
        for batch in train_loader:             # 900장 / 16장 = 57개 배치
            x, y = batch["image"].to(device), batch["mask"].to(device)
            optimizer.zero_grad()              # (1) 이전 배치의 기울기 지우기 (안 지우면 누적됨)
            loss = loss_fn(model(x), y)        # (2) 순전파로 예측 → (3) 정답과 비교해 손실 계산
            loss.backward()                    # (4) 역전파: 모든 가중치의 기울기 계산
            optimizer.step()                   # (5) 기울기 반대 방향으로 가중치 업데이트
            running += loss.item() * x.size(0)
        train_loss = running / len(train_ds)   # 이번 에폭의 학습 손실 평균

        # 에폭이 끝날 때마다 처음 보는 검증셋으로 실력을 잰다
        # (val loss는 손실이 바뀌어서 기존 BCE 값과 직접 비교할 수 없다. 비교는 val Dice로 한다)
        val_loss, val_dice = validate(model, val_loader, loss_fn, device)
        rows.append((epoch, train_loss, val_loss, val_dice))

        # 검증 Dice가 지금까지 최고면 모델을 저장한다.
        # 마지막 에폭이 아니라 최고 시점을 고르는 이유: 후반에 과적합으로 성능이 떨어질 수 있기 때문.
        # state_dict = 학습된 가중치 전체. evaluation/benchmark.py가 이 키를 읽는다.
        mark = ""
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"state_dict": model.state_dict(), "loss": "bce_dice",
                        "epoch": epoch, "val_dice": val_dice}, out / "best.pt")
            mark = "  ★ best"
        print(f"[{epoch:02d}/{EPOCHS}] train {train_loss:.4f} | val loss {val_loss:.4f}  Dice {val_dice:.4f}{mark}",flush=True)

    # ---------- 기록 저장 ----------
    # history.csv: 에폭별 train 손실, val 손실, val Dice  /  curves.png: 그 학습 곡선
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_dice"])
        w.writerows([(e, f"{a:.5f}", f"{b:.5f}", f"{c:.5f}") for e, a, b, c in rows])
    plot_curves(rows, out / "curves.png")
    print(f"완료 best val Dice = {best_dice:.4f}  → {out / 'best.pt'}")


# Windows는 DataLoader 보조 프로세스를 만들 때 이 파일을 처음부터 다시 실행한다.
# 이 조건이 없으면 보조 프로세스도 학습을 시작해 에러가 나므로, 직접 실행했을 때만 main()을 부른다.
if __name__ == "__main__":
    main()
