# DeepLabv3+ 피부 병변 분할

ISIC 2018 Task 1 기준 모델 및 BCE+Dice 개선 실험 · 담당: 이천주 (`99ou`)

전처리·모델·학습·평가 코드의 역할과 데이터 흐름은 [코드 파이프라인](Pipeline.md)에 정리했습니다.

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
| 학습 | 기준: BCE / 개선: `0.5×BCE + 0.5×Soft Dice`, Adam `1e-4`, 배치 16, 40에폭, 시드 42 |
| 정밀도·작업자 | FP32 / DataLoader 작업자 2 |
| 모델 선택 | 검증 이미지별 평균 Dice가 가장 높은 에폭 |

### 기준 모델 재실행 순서 (필요한 경우)

기존 기준 가중치가 있으면 재학습하지 않고 아래 **개선 모델 실행 순서**로 진행합니다.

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

### 개선 모델 실행 순서 — BCE+Dice

[U-Net 개선 코드](https://github.com/99ou/2026-AYU-CV-MiniProject/blob/e491c3d67dac3de57671c487555cca855661640e/U-Net/train_improved.py)와 동일하게 **BCE 50% + 이미지별 foreground Soft Dice 50%**를 사용합니다. Soft Dice는 분자·분모에 각각 `1`을 더한 뒤 이미지별 손실을 평균합니다. SMP의 다른 Dice 구현이나 배치 전체를 합친 Dice로 대체하지 않습니다.

**가설:** 기준 DeepLabv3+는 작은 병변(<5%)에서 실패율이 22.41%로, 그 외 집단의 10.33%보다 높았습니다. 영역 겹침을 직접 반영하는 Dice 손실을 더하면 작은 병변의 누락과 과소 분할이 줄어들 수 있습니다. 다만 실패 38장에는 과소 면적 17장과 과대 면적 21장이 모두 있어, 작은 병변 점수뿐 아니라 과대 분할 증가와 새로 생기는 실패도 함께 확인합니다. 아래 실제 결과에서 작은 병변의 향상과 다른 집단의 악화를 함께 확인합니다.

모델 구조, 고정 CSV, 입력·증강, ImageNet 초기화, Adam, 학습률, 배치, 에폭, 시드 및 최적 모델 선택 기준은 기준 실험과 같습니다. **기존 BCE 가중치에서 이어 학습하지 않고**, U-Net처럼 ImageNet 인코더와 새 디코더에서 40에폭을 학습합니다. 두 실행 파일은 같은 학습 루프를 사용하며 손실 함수와 저장 폴더만 분리합니다.

기준·개선 실험은 이미 완료했습니다. 아래는 기존 결과를 보존하는 재실행 예시입니다. 위 가상환경·데이터 설정에서 정의한 `$projectRoot`, `$pythonExe`, `$dataRoot`를 같은 PowerShell 창에서 사용합니다.

1. 개선 실행 파일과 **새 출력 폴더**를 지정하고 GPU 연결을 확인합니다.

   ```powershell
   $improvedScript = Join-Path $projectRoot 'DeepLabV3Plus\train_improved.py'
   $improvedRun = Join-Path $projectRoot 'DeepLabV3Plus\runs\deeplabv3plus_bce_dice_run2'
   & "$pythonExe" "$improvedScript" --check --device cuda
   ```

2. 개선 모델을 학습합니다.

   ```powershell
   & "$pythonExe" "$improvedScript" --device cuda --data "$dataRoot" --output "$improvedRun" --epochs 40 --batch-size 16 --lr 0.0001 --seed 42 --workers 2
   ```

   이미 존재하는 출력 폴더에는 쓰지 않고 중단합니다. 재실험은 새 이름을 지정합니다. 학습 중 손실 값은 `BCE_DICE`로 표시되며, BCE만 사용한 기준 실험의 손실 값과 직접 우열을 비교하지 않습니다. 비교 지표는 동일한 정의의 Dice·IoU와 실패 수입니다.

3. 학습이 끝나면 완료 여부와 최적 에폭을 확인합니다.

   ```powershell
   Get-Content -LiteralPath (Join-Path $improvedRun 'summary.json')
   Get-Content -LiteralPath (Join-Path $improvedRun 'history.csv') -Tail 5
   ```

   `complete: true`, `completed_epochs: 40`, `loss: "bce_dice"`를 확인합니다. `best.pt`는 마지막 에폭이 아니라 검증 Dice가 가장 높은 에폭입니다. 저장 파일 구성은 기준 실험과 같으며, 체크포인트·설정에 손실 종류와 배합을 기록합니다.

### 개선 학습 완료 후 검증 비교

다음은 **학습 완료 후** 실행합니다. 기존 개선 전 분석과 동일한 검증 300장, `sigmoid >= 0.5`, 실패 `IoU < 0.65`, 작은 병변 정답 면적 `<5%`를 사용합니다.

```powershell
$analysisOutput = "${improvedRun}_analysis"
$comparisonOutput = "${improvedRun}_comparison"
& "$pythonExe" (Join-Path $projectRoot 'DeepLabV3Plus\analyze_failures.py') --data "$dataRoot" --checkpoint (Join-Path $improvedRun 'best.pt') --device cuda --output "$analysisOutput"
& "$pythonExe" (Join-Path $projectRoot 'DeepLabV3Plus\compare_validation.py') --before (Join-Path $projectRoot 'DeepLabV3Plus\experiments\baseline_failure_analysis') --after "$analysisOutput" --output "$comparisonOutput"
```

`comparison.md`·`comparison.json`·`paired_comparison.csv`에 전체/작은 병변 Dice·IoU, 실패 수·비율, 해결된 실패·새 실패, 과소·과대 면적 실패, 예측/정답 면적 비율 중앙값 및 최적 에폭을 정리합니다. 데이터·이미지 ID·정답 면적·평가 설정이 다르면 비교를 중단합니다. 기준 실험을 새로 학습했다면 그 가중치로도 `analyze_failures.py`를 실행하고 `--before`를 해당 분석 폴더로 바꿉니다.

이 항목들은 [U-Net 개선 전후 결과표](https://github.com/99ou/2026-AYU-CV-MiniProject/blob/e491c3d67dac3de57671c487555cca855661640e/U-Net/README.md#결과-검증-세트-300장-evaluationcompare_improvementpy)와 대응합니다. U-Net 학습 코드의 이진화는 `> 0.5`이고 팀 공통 평가는 `>= 0.5`입니다. DeepLabv3+는 기존 기준 실험과 공통 평가의 `>= 0.5`를 유지합니다. 최종 모델 간 비교에는 **각 체크포인트를 공통 평가 코드로 다시 평가한 결과**를 사용합니다.

고전 기법·U-Net·DeepLabv3+의 최종 비교와 CPU 처리 시간 측정은 [공통 평가 코드](evaluation/README.md)를 사용합니다. 개선 체크포인트도 기존 `SMPPredictor`에서 그대로 읽을 수 있습니다. 같은 이미지에서 고전 기법의 실패를 기본·개선 딥러닝 모델이 해결했는지 확인하며, 테스트 300장은 개선 방법을 확정한 뒤 최종 평가에만 사용합니다.

## 학습 결과

기준 BCE는 2026-11-27, 개선 BCE+Dice는 2026-12-02에 각각 **40에폭 학습을 완료**했습니다. 검증 Dice로 선택한 **기준 33에폭 / 개선 36에폭** 가중치를 동일한 검증 300장에서 평가했습니다. 개선 재평가의 Dice·IoU·실패 수는 체크포인트 기록과 정확히 일치합니다.

고정 CSV·데이터 해시, 학습 설정과 모델 구조가 일치합니다. `sigmoid >= 0.5`, 실패 `IoU < 0.65`, 이미지별 점수의 동일 가중 평균, 표준편차 `ddof=0`을 사용합니다. 두 모델의 전체/학습 가능 파라미터 수는 각각 **22,437,457개**입니다. 테스트 성능·처리 시간은 아직 평가하지 않았습니다.

| 항목 | 개선 전 (BCE) | 개선 후 (BCE+Dice) |
|---|---:|---:|
| Dice | 0.8817 | **0.8878 (+0.0061)** |
| IoU | 0.8116 | **0.8176 (+0.0060)** |
| 실패 수 | 38 | 36 (해결 9, 새로 생김 7) |
| 과소 분할 실패: 예측 면적 < 정답 | 17 | 18 |
| 과대 분할 실패: 예측 면적 > 정답 | 21 | 18 |
| 예측 크기 / 정답 크기 (중앙값, 전체 300장) | 1.04383 | 0.98557 |
| 작은 병변(<5%, 58장) Dice | 0.8189 | **0.8616** |
| best 에폭 | 33 | 36 |

Dice의 표준편차는 0.15047→0.13247, IoU는 0.17521→0.16482이며, 실패율은 12.67%→12.00%입니다. 표의 변화량은 반올림 전 수치로 계산했습니다.

**기존 실패 9장 해결, 새 실패 7장, 계속 실패 29장**입니다. 전체 300장 중 175장의 점수가 상승하고 125장은 하락했습니다. 개선 마지막 40에폭의 실패는 34장이지만 Dice는 0.88257로 최적 36에폭보다 낮으므로, 위 표에는 **36에폭의 실패 36장**을 사용했습니다.

[전후 비교표](DeepLabV3Plus/experiments/improvement_comparison/comparison.md) · [전체 300장 전후 수치](DeepLabV3Plus/experiments/improvement_comparison/paired_comparison.csv) · [개선 학습 기록](DeepLabV3Plus/experiments/improved/history.csv) · [개선 완료 기록](DeepLabV3Plus/experiments/improved/summary.json)

### 학습 곡선

왼쪽부터 **BCE 학습·검증 손실 / BCE+Dice 학습·검증 손실 / 두 모델의 검증 Dice**입니다. 점과 범례에 각 실험의 최적 에폭·Dice를 표시했습니다. BCE와 BCE+Dice의 손실은 정의가 달라 값의 크기로 직접 우열을 비교하지 않습니다.

![DeepLabv3+ BCE·BCE+Dice 손실과 검증 Dice](DeepLabV3Plus/experiments/improvement_comparison/figures/learning_curves.png)

### Confusion matrix

픽셀 단위로 보면 **FP 561,998→389,307 감소, FN 394,257→579,645 증가**입니다. 배경을 병변으로 잘못 포함하는 오류는 줄었지만, 일부 넓은 정답 영역의 누락이 커졌습니다. 두 행렬은 같은 300장·19,660,800픽셀을 사용하며 행은 정답, 열은 예측입니다.

![개선 전후 픽셀 혼동행렬: 수와 정답 클래스별 비율](DeepLabV3Plus/experiments/improvement_comparison/figures/confusion_matrix.png)

전체 픽셀을 합친 Dice는 0.89402→0.88818로 하락했습니다. 이는 **이미지별 동일 가중 평균 Dice가 상승한 것과 집계 방식이 다르며**, 주 결과표의 Dice와 혼용하지 않습니다. [픽셀 오류 요약](DeepLabV3Plus/experiments/improvement_comparison/pixel_error_summary.json)

### 동일 이미지의 개선 전후 예시

U-Net 담당자가 공개한 [동일 이미지 예시](https://github.com/99ou/2026-AYU-CV-MiniProject/blob/e491c3d67dac3de57671c487555cca855661640e/figures/example_ISIC_0015958.png)와 같은 검증 이미지 **`ISIC_0015958`**을 사용했습니다. 위 행은 BCE 33에폭, 아래 행은 BCE+Dice 36에폭이며, 열은 **원본·정답 윤곽 / 병변 확률 지도 / 이진 예측 / 정답·예측 윤곽 중첩** 순서입니다. 초록은 정답, 빨강은 예측이고, 확률 지도는 두 행 모두 0–1 범위를 사용합니다.

![ISIC_0015958의 DeepLabv3+ 개선 전후 확률 지도와 분할 결과](DeepLabV3Plus/experiments/improvement_comparison/figures/example_ISIC_0015958.png)

DeepLabv3+의 IoU는 **0.7406→0.7980**, 예측/정답 면적 비율은 **0.761→0.848**입니다. 이 이미지는 전후 모두 IoU ≥0.65인 **성공→성공** 사례입니다. U-Net 그림에 표시된 IoU 약 0.45→0.83의 실패 해결 사례와 구분하며, 이 한 장으로 모델 전체 성능을 판단하지 않습니다.

기존 최적 가중치로 이 검증 이미지의 확률 지도만 다시 계산했고, 이진 예측은 기존 분석 마스크와 일치하는지 확인했습니다. [예시 수치·출처](DeepLabV3Plus/experiments/improvement_comparison/example_ISIC_0015958.json) · [그림 생성 코드](DeepLabV3Plus/plot_model_example.py)

### 실패 분석과 가설 검토

| 검증 집단 | 수 | Dice 전→후 | IoU 전→후 | 실패 전→후 | 해결 / 새 실패 |
|---|---:|---|---|---|---|
| 작은 병변: 정답 면적 <5% | 58 | 0.81890→**0.86164** | 0.74195→**0.78617** | 13→10 | 3 / 0 |
| 그 외: 정답 면적 ≥5% | 242 | 0.89680→0.89411 | 0.82828→0.82507 | 25→26 | 6 / 7 |

**작은 병변 성능 향상 가설은 관찰 결과로 뒷받침되지만, 전반적인 과소 분할 감소는 확인되지 않았습니다.** 작은 병변의 Dice는 +0.04275 상승한 반면 나머지 집단은 −0.00269 하락했습니다. 작은 집단의 향상이 나머지 집단의 하락을 상쇄하여 전체 평균이 상승했습니다. 작은 병변은 잘못 포함한 배경(FP)과 놓친 병변(FN)이 모두 줄었으므로, 효과를 누락 감소 하나로만 설명하지 않습니다.

아래 그림은 **원본 / 정답 / BCE / BCE+Dice / 전후 픽셀 오류** 순서입니다. 초록은 TP, 보라는 FP, 주황은 FN, 검정은 TN입니다. 실패는 IoU <0.65이며, 선정된 사례가 전체 오류 유형의 비율을 대표하지는 않습니다.

**해결된 실패 3장:** 전체 누락했던 작은 병변을 찾거나 정답 외의 추가 영역이 줄었습니다. `ISIC_0013456`은 IoU 0→0.8055, `ISIC_0013680`은 0.1753→0.6696, `ISIC_0000165`는 0.4541→0.9181입니다.

![해결된 실패 3장의 원본·정답·개선 전후 비교](DeepLabV3Plus/experiments/improvement_comparison/figures/resolved_cases.png)

**새로 생긴 실패 3장:** 예측 범위가 줄며 정답 누락이 증가했습니다. `ISIC_0015062`는 IoU 0.9756→0.2472, `ISIC_0012432`는 0.8608→0.2216, `ISIC_0014982`는 0.8366→0.5982입니다. 첫 사례의 FN은 341→47,272픽셀로 늘었습니다.

![새 실패 3장의 원본·정답·개선 전후 비교](DeepLabV3Plus/experiments/improvement_comparison/figures/new_failures.png)

<details>
<summary>지속 실패 3장 및 기존 대표 6장 추적</summary>

`ISIC_0012837`은 넓은 정답에 비해 작은 중심부만 예측하는 현상이 유지됐고, `ISIC_0015251`과 `ISIC_0011338`은 정답 외의 넓은 영역을 계속 포함했습니다.

![지속 실패 3장의 원본·정답·개선 전후 비교](DeepLabV3Plus/experiments/improvement_comparison/figures/persistent_failures.png)

개선 전에 선정한 대표 6장은 모두 IoU가 상승했지만 **1장만 해결되고 5장은 계속 실패**했습니다. 전체 누락 사례의 해결과 나머지 사례의 부분 향상을 구분합니다.

![기존 대표 6장의 동일 이미지 추적](DeepLabV3Plus/experiments/improvement_comparison/figures/prior_cases.png)

</details>

[실패 분석 상세·선정 규칙·기존 6장 추적표](DeepLabV3Plus/experiments/improvement_comparison/analysis.md) · [집단별 수치](DeepLabV3Plus/experiments/improvement_comparison/group_comparison.csv) · [개선 후 실패 36장 목록](DeepLabV3Plus/experiments/improved_failure_analysis/failures.csv) · [개선 전 분석](DeepLabV3Plus/experiments/baseline_failure_analysis/analysis.md)

### U-Net 개선 결과와 나란히 비교

DeepLabv3+는 저장된 가중치로 직접 검증한 값이고, U-Net은 [담당자 공개 결과](https://github.com/99ou/2026-AYU-CV-MiniProject/blob/e491c3d67dac3de57671c487555cca855661640e/U-Net/README.md)를 인용한 값입니다. 두 모델 모두 BCE에서 동일한 50:50 BCE+Dice로 변경했습니다.

| 모델 | Dice 전→후 (변화) | IoU 전→후 (변화) | 실패 전→후 | 해결 / 새 실패 |
|---|---|---|---|---|
| DeepLabv3+ — 직접 평가 | 0.8817→0.8878 (**+0.0061**) | 0.8116→0.8176 (**+0.0060**) | 38→36 | 9 / 7 |
| U-Net — 담당자 공개 기록 | 0.8864→0.8889 (+0.0025) | 0.8161→0.8184 (+0.0023) | 36→34 | 13 / 11 |

| 오류·크기 지표 | DeepLab 전 | DeepLab 후 | U-Net 전 | U-Net 후 |
|---|---:|---:|---:|---:|
| 작은 병변(<5%, 58장) Dice | 0.81890 | **0.86164** | 0.839 | 0.850 |
| 실패 중 예측 면적 < 정답 | 17 | 18 | 22 | 15 |
| 실패 중 예측 면적 > 정답 | 21 | 18 | 14 | 19 |
| 최적 에폭 | 33 | 36 | 40 | 24 |

DeepLabv3+의 기록된 평균 향상 폭은 더 컸지만, 개선 후 전체 Dice·IoU는 U-Net 공개 값보다 약간 낮습니다. U-Net은 과소 면적 실패가 줄고 과대 면적 실패가 늘었으며, DeepLab은 반대 방향의 변화가 나타났습니다. **같은 개선 기법이 두 모델의 오류를 같은 방식으로 바꾸지는 않았습니다.**

U-Net 개선 가중치와 이미지별 평가 자료를 확보해 재평가한 비교는 아닙니다. U-Net 학습의 `>0.5`와 공통 평가의 `>=0.5` 차이, 실제 실행 환경·데이터 바이트의 일치 여부도 최종 공통 평가에서 확인해야 합니다. U-Net의 면적 비율 중앙값 0.966→1.009는 집계 대상이 명시되지 않아 위 비교표에서 제외하고 참고 파일에만 남겼습니다. 단일 시드 결과이므로 통계적 우열이나 일반적인 성능 향상을 단정하지 않습니다.

[모델별 학습 곡선 나란히 보기](DeepLabV3Plus/experiments/improvement_comparison/figures/model_learning_comparison.png) · [모델별 결과 CSV](DeepLabV3Plus/experiments/improvement_comparison/model_comparison.csv) · [U-Net 수치 출처·정밀도·한계](DeepLabV3Plus/experiments/improvement_comparison/unet_reference/reference.json)

### 학습 가중치와 재현 정보

| 구분 | 로컬 가중치 | 최적 에폭 |
|---|---|---:|
| 기준 BCE | `DeepLabV3Plus/runs/deeplabv3plus_bce/best.pt` | 33 |
| 개선 BCE+Dice | `DeepLabV3Plus/runs/deeplabv3plus_bce_dice/best.pt` | 36 |

두 가중치는 모두 존재하며 각각 약 **85.76 MiB**입니다. 전체 `state_dict`와 에폭·손실·검증 지표를 포함하며, 옵티마이저 상태가 없어 중단된 학습을 그대로 재개하는 용도는 아닙니다. Git에는 포함하지 않고 필요한 팀원에게 별도로 전달합니다. 기준 실험의 가중치·출력·코드·실패 분석은 `DeepLabV3Plus/backups/`에도 보존했습니다.

GPU·Python·주요 패키지 버전은 두 실험에서 같고 단일 시드 42이며 비결정적 CUDA 연산의 변동을 완전히 배제하지 않았습니다. 가중치 SHA-256, 고정 CSV·데이터 해시, 실제 학습 조건·환경과 출처는 [재현 기록](DeepLabV3Plus/experiments/improvement_comparison/provenance.json)에 저장했습니다. [기준 학습 기록](DeepLabV3Plus/experiments/baseline/history.csv) · [개선 학습 곡선](DeepLabV3Plus/experiments/improved/curves.png)
