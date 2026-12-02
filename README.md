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

각자 저장소를 받은 폴더에서 PowerShell을 엽니다. 이 폴더에는 `README.md`와 `DeepLabV3Plus`가 있어야 하며, 프로젝트 폴더의 이름이나 드라이브는 자유롭게 정할 수 있습니다. 아래 명령은 현재 위치를 기준으로 경로를 만들므로 공백이 있는 폴더에서도 사용할 수 있습니다.

아래 설정부터 학습 실행까지는 같은 PowerShell 창에서 순서대로 진행합니다. 해당 PC에서 만든 `.venv`가 있으면 재사용하고, 다른 PC의 `.venv`를 복사하지 않고 각 PC에서 생성합니다. 별도의 가상환경 활성화는 필요하지 않습니다.

```powershell
$projectRoot = (Get-Location).Path
$trainScript = Join-Path $projectRoot 'DeepLabV3Plus\train.py'
if (-not (Test-Path -LiteralPath $trainScript)) {
    throw 'README.md와 DeepLabV3Plus가 있는 저장소 최상위 폴더에서 실행하세요.'
}
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    py -3.12 -m venv (Join-Path $projectRoot '.venv')
}
& "$pythonExe" -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
& "$pythonExe" -m pip install -r (Join-Path $projectRoot 'DeepLabV3Plus\requirements.txt')
& "$pythonExe" -m pip check
```

위 설치 조합은 GTX 1080에서 실제 학습에 사용한 환경입니다.

### 데이터와 학습 조건

데이터는 [ISIC 2018 Task 1 공식 학습 이미지와 정답 마스크](https://challenge.isic-archive.com/data/#2018)를 사용합니다. 다운로드 후 [팀 공통 분할·전처리 안내](data_preprocessing/README.txt)에 따라 고정 CSV와 다음 구조를 준비합니다. 전처리 폴더의 이름과 저장 위치는 자유롭게 지정합니다.

```text
<전처리 폴더>/
├── manifest.csv
├── train.csv
├── val.csv
├── test.csv
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

팀의 고정 CSV와 256×256 이미지·마스크가 들어 있는 전처리 폴더를 준비합니다. 다음 명령의 입력창에 각자 사용하는 폴더의 전체 경로를 입력합니다. 공백이 포함되어 있어도 따옴표를 덧붙일 필요는 없습니다.

```powershell
$dataRoot = Read-Host '팀 전처리 데이터 폴더의 전체 경로를 입력하세요'
```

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
   & "$pythonExe" "$trainScript" --check --device cuda
   ```

2. [학습 코드](DeepLabV3Plus/train.py)를 실행합니다. 아래 명령은 기존 기준 실험을 보존하기 위해 새 출력 폴더를 사용합니다.

   ```powershell
   $runOutput = Join-Path $projectRoot 'DeepLabV3Plus\runs\deeplabv3plus_bce_run2'
   & "$pythonExe" "$trainScript" --device cuda --data "$dataRoot" --output "$runOutput"
   ```

   첫 실행에서는 ImageNet 가중치를 다운로드할 수 있습니다. 출력 폴더가 이미 있으면 다른 `--output` 이름을 지정합니다. Windows DataLoader 오류가 나면 `--workers 0`을 추가할 수 있습니다.

3. 첫 에폭 완료 후 저장소 최상위 폴더에서 새 PowerShell을 열어 기록을 확인합니다. 새 창에는 앞의 변수가 없으므로 현재 위치 기준의 경로를 사용합니다. 출력 폴더 이름을 바꿨다면 아래 `deeplabv3plus_bce_run2`도 같은 이름으로 바꿉니다.

   ```powershell
   Get-Content -LiteralPath (Join-Path (Get-Location).Path 'DeepLabV3Plus\runs\deeplabv3plus_bce_run2\history.csv') -Tail 5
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

![DeepLabv3+ 40에폭 학습 곡선: 왼쪽은 학습·검증 손실, 오른쪽은 검증 Dice](DeepLabV3Plus/experiments/baseline/curves.png)

기록: [history.csv](DeepLabV3Plus/experiments/baseline/history.csv) · [summary.json](DeepLabV3Plus/experiments/baseline/summary.json)

### Confusion matrix

33에폭 가중치로 검증 300장(256×256)을 추론하고 `sigmoid >= 0.5`로 이진화한 **픽셀 단위** 혼동 행렬이며, 테스트 결과는 아닙니다. 행은 정답, 열은 예측(배경 0 / 병변 1)이고, 왼쪽은 픽셀 수, 오른쪽은 각 정답 클래스 안에서의 비율입니다.

![검증 세트의 픽셀 단위 혼동 행렬: 왼쪽은 픽셀 수, 오른쪽은 정답 클래스별 비율](DeepLabV3Plus/experiments/baseline/confusion_matrix.png)

기록: [confusion_matrix.json](DeepLabV3Plus/experiments/baseline/confusion_matrix.json)

### 개선 적용 전 실패 분석 — 검증 세트

2026-12-02에 기존 최적 **33에폭 가중치**로 검증 300장을 다시 추론했습니다. `sigmoid >= 0.5`, 실패 기준 `IoU < 0.65`를 유지했으며, 평균 Dice·IoU·실패 수와 픽셀 혼동행렬이 기존 기록과 정확히 일치했습니다. 아래는 **개선 전 기준 모델**의 결과입니다. 세 방법의 비교·처리 시간 측정·테스트 평가는 최종 비교 단계에서 진행하며, 이번 작업에서는 개선이나 재학습을 적용하지 않았습니다.

| 검증 집단 | 이미지 수 | IoU 평균 ± 표준편차 | Dice 평균 ± 표준편차 | 실패 수 / 실패율 |
|---|---:|---:|---:|---:|
| 전체 | 300 | 0.81159 ± 0.17521 | 0.88174 ± 0.15047 | 38 / 12.67% |
| 작은 병변: 정답 면적 < 5% | 58 | 0.74195 ± 0.24793 | 0.81890 ± 0.23498 | 13 / 22.41% |
| 그 외: 정답 면적 ≥ 5% | 242 | 0.82828 ± 0.14793 | 0.89680 ± 0.11689 | 25 / 10.33% |

표준편차는 이미지별 점수의 모집단 기준입니다. 5%는 이번 분석을 위한 크기 기준이며 공식·임상 기준은 아닙니다. 작은 병변 집단에서 실패율이 높지만, 전체 실패 38장 중 25장은 5% 이상인 집단에 있어 작은 크기만으로 모든 실패를 설명할 수 없습니다.

![검증 300장의 정답 병변 면적 비율과 IoU](DeepLabV3Plus/experiments/baseline_failure_analysis/figures/lesion_size_vs_iou.png)

실패 38장 중 **예측 면적이 정답보다 작은 경우는 17장, 큰 경우는 21장**입니다. 이는 면적의 크기 관계이며, 예측이 작아도 배경을 잘못 포함할 수 있으므로 FP(잘못 포함한 배경)와 FN(놓친 병변)을 함께 분석했습니다. 원본·정답·예측을 확인한 결과, 작은 영역 전체 누락, 정답 주변부 누락, 정답 외의 넓은 영역 포함이 모두 나타났습니다.

<details>
<summary>대표 실패 사례 3장 보기: 원본 / 정답 / 예측 / 픽셀 오류</summary>

**ISIC_0013456 — 작은 영역 전체 누락.** 정답이 이미지의 0.45%(294픽셀)인데 예측은 비어 있습니다. IoU·Dice 모두 0입니다.

![작은 정답 영역을 전부 놓친 사례](DeepLabV3Plus/experiments/baseline_failure_analysis/figures/failure_ISIC_0013456.png)

**ISIC_0015947 — 정답 주변부 누락.** 중심부만 예측하여 정답의 17.31%를 포함했습니다. FP는 0, FN은 3,898픽셀입니다. 옅은 주변 경계와의 관련성은 추가 검증이 필요한 해석입니다.

![중심부만 잡고 주변 정답을 놓친 사례](DeepLabV3Plus/experiments/baseline_failure_analysis/figures/failure_ISIC_0015947.png)

**ISIC_0016034 — 정답 외의 추가 영역 포함.** 대상 영역은 거의 찾았지만 왼쪽에 큰 추가 영역이 있습니다(FP 10,417, FN 14픽셀). 가장 큰 덩어리만 남기는 후처리가 이 사례를 해결한다고 가정할 수 없습니다.

![대상 외에 큰 추가 영역을 포함한 사례](DeepLabV3Plus/experiments/baseline_failure_analysis/figures/failure_ISIC_0016034.png)

오류 그림: 초록 = 맞춘 병변(TP), 보라 = 잘못 포함한 배경(FP), 주황 = 놓친 병변(FN), 검정 = 맞춘 배경(TN). 이 예시는 전체 실패 원인의 비율을 대표하지 않습니다.

</details>

대표 6장의 원본 이미지·마스크를 다시 전처리해 현재 입력과 픽셀 단위로 일치함을 확인했습니다. 다만 제공된 정답과 모델이 선택한 범위가 크게 다른 사례도 있어, 실패를 모두 하나의 원인으로 단정하지 않았습니다. 털·표식·저대비가 원인이라는 주장이나 특정 개선 방법의 효과는 아직 검증하지 않았습니다.

[실패 분석 상세 및 대표 6장·전체 실패 38장](DeepLabV3Plus/experiments/baseline_failure_analysis/analysis.md) · [이미지별 수치](DeepLabV3Plus/experiments/baseline_failure_analysis/per_image.csv) · [실패 38장 목록](DeepLabV3Plus/experiments/baseline_failure_analysis/failures.csv) · [분석 설정·요약](DeepLabV3Plus/experiments/baseline_failure_analysis/summary.json)

### 학습 가중치

- 기준 실험의 가중치: `DeepLabV3Plus/runs/deeplabv3plus_bce/best.pt` (약 **85.76 MiB**).
- 검증 Dice가 가장 높은 **33에폭**의 전체 학습 `state_dict`와 에폭·검증 지표를 포함합니다.
- 파일은 로컬에 보관하며 Git에는 포함하지 않습니다. 필요한 팀원에게 별도로 전달합니다.
- 추론에 사용할 수 있으며, 옵티마이저 상태가 없어 중단된 학습을 그대로 재개하는 용도는 아닙니다.
