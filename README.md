# DeepLabv3+ 피부 병변 분할

ISIC 2018 Task 1 기준 모델 · 담당: 이천주 (`99ou`)

## 학습 코드 실행 방법

### 가상환경과 실행 환경

| 항목 | 실제 학습 환경 |
|---|---|
| 운영체제 / GPU | Windows 11 / NVIDIA GeForce GTX 1080 8GB |
| Python / 가상환경 | Python 3.12.10 / 저장소의 `.venv` |
| PyTorch / torchvision | `2.14.0+cu126` / `0.29.0+cu126` |
| CUDA / SMP | `12.6` / `segmentation-models-pytorch 0.6.0` |
| NumPy / Pillow / matplotlib | `2.3.5` / `13.0.0` / `3.11.2` |

PowerShell에서 실행합니다. 현재 PC에는 가상환경과 패키지가 준비되어 있습니다. 새 환경에서는 다음 순서로 설치하며, 기존 `.venv`가 있으면 그대로 사용합니다. 가상환경을 따로 활성화할 필요는 없습니다.

```powershell
Set-Location E:\CV_SLD
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    py -3.12 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r .\DeepLabV3Plus\requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

위 설치 조합은 GTX 1080에서 실제 학습에 사용한 환경입니다.

### 데이터와 학습 조건

기본 데이터 위치는 `E:\CV_SLD\datasets\ISIC2018_preprocessed_256`입니다. 팀의 고정 CSV와 256×256 이미지·마스크가 준비되어 있어야 합니다. 다른 위치의 데이터는 `--data`로 지정할 수 있습니다.

| 항목 | 기본 설정 |
|---|---|
| 모델 | SMP DeepLabV3Plus + ImageNet 사전학습 ResNet34 |
| 데이터 | 학습 900장 / 검증 300장; 테스트 300장은 학습·모델 선택에 사용하지 않음 |
| 전처리·증강 | RGB 256×256, ImageNet 정규화, 학습 데이터만 뒤집기·90도 회전 |
| 학습 | BCEWithLogitsLoss, Adam `1e-4`, 배치 16, 40에폭, 시드 42 |
| 정밀도·작업자 | FP32 / DataLoader 작업자 2 |
| 모델 선택 | 검증 이미지별 평균 Dice가 가장 높은 에폭 |

### 실행 순서

1. GPU와 모델 연결을 확인합니다. 이 명령은 학습 없이 평가 모드 순전파만 실행합니다.

   ```powershell
   .\.venv\Scripts\python.exe .\DeepLabV3Plus\train.py --check --device cuda
   ```

2. [학습 코드](DeepLabV3Plus/train.py)를 실행합니다. 아래 명령은 기존 기준 실험을 보존하기 위해 새 출력 폴더를 사용합니다.

   ```powershell
   .\.venv\Scripts\python.exe .\DeepLabV3Plus\train.py --device cuda --output .\DeepLabV3Plus\runs\deeplabv3plus_bce_run2
   ```

   첫 실행에서는 ImageNet 가중치를 다운로드할 수 있습니다. 출력 폴더가 이미 있으면 다른 `--output` 이름을 지정합니다. Windows DataLoader 오류가 나면 `--workers 0`을 추가할 수 있습니다.

3. 첫 에폭 완료 후 별도 PowerShell에서 기록을 확인합니다.

   ```powershell
   Get-Content E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce_run2\history.csv -Tail 5
   ```

지정한 출력 폴더에 `best.pt`, `history.csv`, `curves.png`, `summary.json`, `config.json`, `environment.json`이 저장됩니다. 학습을 중단하면 완료된 에폭의 기록과 최적 가중치는 남지만, 이어 학습하는 기능은 없습니다.

## 학습 결과

2026-11-27에 기준 실험 `deeplabv3plus_bce`의 **40에폭 학습을 완료**했습니다. 아래 결과는 기존 기준 실험의 기록이며, 위 재실행 예시의 `deeplabv3plus_bce_run2`와 구분합니다.

| 항목 | 최적 체크포인트 | 마지막 에폭 |
|---|---:|---:|
| 에폭 | **33** | 40 |
| 학습 BCE | 0.05284 | 0.05620 |
| 검증 BCE | 0.14568 | 0.15356 |
| 검증 Dice 평균 | **0.88174** | 0.87503 |
| 검증 IoU 평균 | **0.81159** | 0.80431 |
| 실패 수: IoU < 0.65 | **38 / 300** | 43 / 300 |

단일 시드 42 실험의 검증 300장에 대한 이미지별 평균입니다. 테스트 성능과 추론 시간은 아직 별도 평가하지 않았습니다. 전체 및 학습 가능 파라미터 수는 각각 **22,437,457개**입니다.

![DeepLabv3+ 40에폭 학습 곡선: 왼쪽은 학습·검증 BCE, 오른쪽은 검증 Dice·IoU](DeepLabV3Plus/experiments/baseline/curves.png)

기록: [history.csv](DeepLabV3Plus/experiments/baseline/history.csv) · [summary.json](DeepLabV3Plus/experiments/baseline/summary.json)

### 학습 가중치

- 기준 실험의 가중치: `DeepLabV3Plus/runs/deeplabv3plus_bce/best.pt` (약 **85.76 MiB**).
- 검증 Dice가 가장 높은 **33에폭**의 전체 학습 `state_dict`와 에폭·검증 지표를 포함합니다.
- 파일은 로컬에 보관하며 Git에는 포함하지 않습니다. 필요한 팀원에게 별도로 전달합니다.
- 추론에 사용할 수 있으며, 옵티마이저 상태가 없어 중단된 학습을 그대로 재개하는 용도는 아닙니다.
