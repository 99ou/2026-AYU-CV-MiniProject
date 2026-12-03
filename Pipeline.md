# DeepLabv3+ 코드 파이프라인

이미지와 정답 마스크가 학습 입력으로 변환되고, 모델의 예측이 검증 지표와 분석 그림으로 정리되는 흐름을 설명한다. 파일 링크는 이 브랜치의 실제 코드로 연결된다.

## 1. 전체 흐름

```mermaid
flowchart TD
    A["원본 이미지 · 정답 마스크"] --> B["prepare_split.py<br/>이미지 연결 · 고정 분할"]
    B --> C["preprocess.py<br/>256×256 PNG · CSV 생성"]
    C --> V["verify_preprocessing.py<br/>저장된 데이터 검증"]
    V --> D["dataset.py<br/>증강 · 정규화 · 배치 입력"]
    D --> E["train.py<br/>BCE 학습"]
    D --> F["train_improved.py<br/>BCE+Dice 학습"]
    E --> G["기준 best.pt · history.csv"]
    F --> H["개선 best.pt · history.csv"]
    G --> I["analyze_failures.py<br/>기준 검증 추론 · 이미지별 분석"]
    H --> J["analyze_failures.py<br/>개선 검증 추론 · 이미지별 분석"]
    I --> K["compare_validation.py<br/>같은 이미지의 전후 수치 비교"]
    J --> K
    K --> L["plot_improvement_cases.py<br/>저장된 마스크로 실패 사례 그림 생성"]
    L --> M["summarize_improvement.py<br/>표 · 학습 곡선 · 혼동행렬 정리"]
    G --> M
    H --> M
    G --> N["plot_model_example.py<br/>선택 이미지의 확률 지도 · 윤곽 비교"]
    H --> N
    K --> N
```

위 순서는 개별 스크립트의 입력·출력 의존 관계다. 학습이 끝난 뒤 분석과 그림 생성은 별도로 실행한다. `plot_improvement_cases.py`는 새 `figures` 폴더를 만드는 코드이므로, 같은 비교 폴더를 구성할 때는 `summarize_improvement.py`보다 먼저 실행한다.

## 2. 원본 데이터에서 전처리 파일까지

| 코드 | 입력 | 처리 | 출력 |
|---|---|---|---|
| [prepare_split.py](data_preprocessing/code/prepare_split.py) | 원본 JPG 이미지와 PNG 정답 마스크 | 이미지 ID로 쌍을 연결하고 정렬·셔플한 뒤, 저장된 고정 분할과 일치하는지 확인한다. | 분할별 원본 파일, `manifest.csv`, `train.csv`, `val.csv`, `test.csv` |
| [preprocess.py](data_preprocessing/code/preprocess.py) | 분할된 원본 파일과 CSV | 이미지·정답 크기와 마스크 값을 검사하고 256×256으로 변환한다. | 전처리 PNG, 갱신된 CSV, `preprocessing_report.json` |
| [verify_preprocessing.py](data_preprocessing/code/verify_preprocessing.py) | 원본과 전처리 파일·CSV | 원본을 다시 변환해 저장된 픽셀과 비교하고, 분할·파일 누락·중복·마스크 값을 검증한다. | 검증 JSON 보고서 |
| [common.py](data_preprocessing/code/common.py) | 각 단계의 CSV·파일 경로 | 필수 열, 중복 ID, 분할 개수, 이미지와 마스크의 이름 연결 및 데이터 내부 경로를 검사한다. | 공통 검증 함수 |

`prepare_split.py`는 2,594개의 이미지·정답 쌍을 확인한 뒤 시드 42로 1,500개를 선택하고 학습 900개·검증 300개·테스트 300개로 나눈다. 생성한 순서와 이미지 해시를 저장소의 [고정 분할](data_preprocessing/splits/manifest.csv)과 대조한다.

`preprocess.py`의 변환은 다음과 같다.

- 이미지: RGB로 변환하고 **bilinear 보간**으로 256×256에 직접 맞춘다.
- 정답: 단일 채널로 읽고 **nearest 보간**으로 256×256에 맞춰 배경 0·병변 255를 유지한다.
- 이미지와 정답을 PNG로 저장하고, CSV에는 해당 파일의 상대 경로를 기록한다.

이 단계는 패딩 없이 크기를 바꾼다. 정규화와 학습 증강은 저장 PNG를 변경하지 않고, 다음 데이터 로딩 단계에서 적용한다.

## 3. 데이터 로더가 모델 입력을 만드는 과정

[dataset.py](data_preprocessing/code/dataset.py)의 `ISICDataset`이 전처리 폴더의 CSV를 읽는다. `__getitem__()`은 한 이미지와 정답을 다음 순서로 처리한다.

1. CSV의 `image_path`, `mask_path`로 이미지·정답을 읽고 크기와 마스크 값을 확인한다.
2. 학습 데이터에는 수평 뒤집기, 수직 뒤집기, 0·90·180·270도 회전을 적용한다. 이미지와 정답에 **같은 기하 변환**을 적용해 위치 대응을 유지한다.
3. RGB를 `float32`로 바꾸고 255로 나눈 다음 ImageNet 평균·표준편차로 정규화한다.
4. 이미지 축을 HWC에서 CHW로 바꾸고, 정답은 0/1의 단일 채널 배열로 만든다.
5. `image`, `mask`, `image_id`를 반환한다. PyTorch `DataLoader`가 여러 항목을 텐서 배치로 묶는다.

증강 난수는 시드·에폭·이미지 인덱스로 결정된다. 학습 루프의 `set_epoch()` 호출로 에폭마다 변환이 달라지며, 검증 데이터에는 증강을 적용하지 않는다. 정답 마스크에는 RGB 정규화를 적용하지 않는다.

| 데이터 | 로더가 읽은 형태 | DataLoader의 배치 형태 |
|---|---|---|
| RGB 이미지 | `256×256×3`, 0–255 | `B×3×256×256`, 정규화된 실수 |
| 정답 마스크 | `256×256`, 0 또는 255 | `B×1×256×256`, 0 또는 1 |

`B`는 한 번에 처리하는 이미지 수다. RGB만 모델에 입력하고, 정답 마스크는 손실·평가 지표 계산에 사용한다. 학습 DataLoader는 순서를 섞고, 검증 DataLoader는 순서를 유지한다.

## 4. DeepLabv3+ 내부에서 분할 결과를 만드는 과정

[model.py](DeepLabV3Plus/model.py)의 `build_model()`이 `segmentation_models_pytorch.DeepLabV3Plus`를 생성한다. 모델 설정은 저장소 코드가 지정하고, 인코더·ASPP·디코더 연산은 해당 라이브러리에서 수행한다.

```text
정규화 RGB                         B×3×256×256
  │
  └─ ResNet34 인코더
       ├─ 저수준 특징             B×64×64×64
       │    └─ 1×1 합성곱         B×48×64×64
       │
       └─ 고수준 특징             B×512×16×16
            └─ ASPP · 특징 처리   B×256×16×16
                 └─ 4배 보간     B×256×64×64
                       │
            저수준 특징과 채널 결합
                       ↓          B×304×64×64
            디코더 합성곱으로 융합 B×256×64×64
                       ↓
            1×1 분할 헤드         B×1×64×64
                       ↓
            4배 보간 → logits     B×1×256×256
```

- **ResNet34 인코더:** 이미지에서 단계별 특징을 추출한다. 낮은 단계의 특징은 위치·경계 정보를, 높은 단계의 특징은 넓은 영역의 문맥을 제공한다. 출력 stride는 16이다.
- **ASPP:** 1×1 합성곱, dilation 12·24·36의 separable 합성곱, 전역 평균 풀링을 병렬로 적용해 서로 다른 범위의 특징을 결합한다.
- **디코더:** 고수준 특징을 bilinear 보간으로 확대하고 저수준 특징과 결합해 분할 경계를 복원한다.
- **분할 헤드:** 특징 채널을 병변용 1채널로 줄이고 bilinear 보간으로 입력 크기까지 확대한다.

`activation=None`이므로 모델은 **logits**, 즉 sigmoid 적용 전 실수 점수를 반환한다. 손실 함수에는 logits를 전달하고, 예측 마스크를 만들 때 sigmoid와 임계값을 적용한다.

## 5. 기준·개선 모델의 학습

### 진입점과 손실 함수

| 진입점 | 공통 호출 | 손실 | 기본 결과 폴더 |
|---|---|---|---|
| [train.py](DeepLabV3Plus/train.py) | `entrypoint()` → `main()` | BCE | `DeepLabV3Plus/runs/deeplabv3plus_bce/` |
| [train_improved.py](DeepLabV3Plus/train_improved.py) | `entrypoint(loss_name="bce_dice")` → 같은 `main()` | BCE 50% + Soft Dice 50% | `DeepLabV3Plus/runs/deeplabv3plus_bce_dice/` |

두 실행은 ImageNet 사전학습 ResNet34 인코더와 새 디코더에서 각각 학습을 시작한다. 개선 실행은 기준 `best.pt`를 불러와 이어 학습하지 않는다. 인코더를 포함한 전체 모델 파라미터를 Adam으로 갱신한다.

[losses.py](DeepLabV3Plus/losses.py)의 `build_loss()`가 손실 함수를 선택한다. BCE는 `BCEWithLogitsLoss`를 사용하며, 개선 손실은 `BCEDiceLoss.forward()`에서 다음과 같이 계산한다.

```text
p = sigmoid(logits)
y = 0/1 정답 마스크

이미지별 Soft Dice = (2 × Σ(p × y) + 1) / (Σp + Σy + 1)
개선 손실 = 0.5 × BCEWithLogitsLoss(logits, y)
          + 0.5 × 이미지별 (1 − Soft Dice)의 평균
```

Soft Dice는 임계값으로 자르기 전 확률을 사용하므로 경사 계산이 가능하다. 아래 검증 단계의 이진 마스크 Dice와는 계산 대상이 다르다.

### 한 번의 학습 실행

1. [run_utils.py](DeepLabV3Plus/run_utils.py)가 학습 설정·출력 폴더를 검사하고, 입력 CSV를 [고정 전처리 CSV](data_preprocessing/processed_manifests/manifest.csv)와 대조한다.
2. 학습·검증 데이터셋과 DataLoader를 만든다.
3. `build_model()` → `build_loss()` → Adam 순서로 모델·손실·최적화기를 준비한다.
4. 각 에폭에서 `set_epoch()`와 `model.train()`을 호출한다.
5. 각 학습 배치에 대해 **기울기 초기화 → 모델 순전파 → 손실 계산 → 역전파 → 파라미터 갱신**을 수행한다.
6. 한 에폭이 끝나면 `validate()`로 검증하고 기록·최적 가중치를 갱신한다.
7. 정해진 에폭까지 반복하고 완료 여부를 저장한다.

### 검증과 최적 가중치 선택

`train.py`의 `validate()`는 `model.eval()`과 `torch.inference_mode()`에서 동작한다. 검증 중에는 가중치를 갱신하지 않는다.

```text
검증 RGB → 모델 logits → sigmoid → 확률 ≥ 0.5 → 이진 예측
                                                   │
                           정답 마스크와 이미지별 IoU·Dice 계산
                                                   │
                           이미지별 점수를 동일 가중 평균
                                                   │
                           val_dice가 기존 최고보다 높으면 best.pt 저장
```

[evaluation/core.py](evaluation/core.py)의 `scores()`가 공통 지표를 계산한다.

- `IoU = 교집합 / 합집합`
- `Dice = 2 × 교집합 / (예측 면적 + 정답 면적)`
- 두 마스크가 모두 비어 있으면 두 점수를 1로 정의한다.
- `IoU < 0.65`이면 실패로 집계한다.

`best.pt`는 **검증 이미지별 평균 Dice가 더 높아졌을 때만** 저장한다. 동률이면 먼저 선택된 에폭을 유지하며, 마지막 에폭과 최적 에폭은 다를 수 있다.

| 주요 학습 출력 | 내용과 다음 사용처 |
|---|---|
| `best.pt` | 모델 `state_dict`, 최적 에폭, 손실 종류·배합, 검증 지표. 후속 추론에서 읽는다. |
| `history.csv` | 에폭별 학습·검증 손실, 검증 Dice·IoU, 검증 실패 수, 에폭 소요 시간. 곡선 생성에 사용한다. |
| `curves.png` | 해당 실행의 손실·검증 Dice를 그린 1×2 그림. |
| `config.json` | 모델·손실·학습 설정과 CSV 해시, 파라미터 수. 실험 조건을 확인하는 데 사용한다. |
| `summary.json` | 계획·완료 에폭, 완료 여부, 최고 Dice와 에폭. 보고 단계에서 확인한다. |

## 6. 학습된 가중치로 검증 실패 분석

[analyze_failures.py](DeepLabV3Plus/analyze_failures.py)는 기준·개선 체크포인트를 각각 입력받아 같은 검증 데이터에 대해 실행한다.

1. 체크포인트의 모델 종류·에폭·손실 정보를 읽어 기준 또는 개선 실험을 구분한다.
2. `evaluation/core.py`의 `load_rows()`로 검증 CSV를 읽고, `data_hash()`로 실제 이미지·정답 내용을 기록한다.
3. [benchmark.py](evaluation/benchmark.py)의 `SMPPredictor`가 모델 구조를 복원하고 `state_dict`를 불러온다.
4. 이미지 한 장씩 정규화 → 모델 순전파 → sigmoid → `>=0.5` 이진화를 수행한다.
5. `describe()`가 IoU·Dice뿐 아니라 TP·FP·FN·TN, 정답·예측 면적, 면적 비율, 작은 병변 여부를 계산한다.
6. `aggregate()`로 전체·실패·크기별 집단을 집계한다. `main()`이 분석 파일을 쓰고, `save_figures()`가 실패 사례와 관련 그림을 저장한다.

작은 병변은 정답 면적이 이미지의 5% 미만인 경우다. 과소·과대 면적은 예측 면적과 정답 면적의 크기로 구분한다. 전체 혼동행렬은 `[[TN, FP], [FN, TP]]`이며, 행이 정답·열이 예측이다.

| 출력 | 역할 |
|---|---|
| `per_image.csv` | 검증 이미지별 점수·픽셀 오류·면적 정보를 저장한다. |
| `failures.csv` | 실패 이미지를 IoU가 낮은 순서로 정리한다. |
| `summary.json` | 집계 지표, 혼동행렬, 체크포인트·데이터 해시, 평가 기준을 기록한다. |
| `figures/` | 실패 모음, 대표 실패, 병변 크기와 IoU의 관계를 시각화한다. |
| 선택적 예측 출력 폴더 | `--predictions-output`을 지정하면 `<image_id>_pred.png`를 저장한다. 후속 사례 그림에서 재사용한다. |

## 7. 개선 전후 비교와 결과 그림 생성

### 이미지별 전후 비교

[compare_validation.py](DeepLabV3Plus/compare_validation.py)는 두 분석 폴더의 `summary.json`과 `per_image.csv`를 읽는다. 저장된 TP·FP·FN·TN으로 지표를 다시 확인하고, 데이터·이미지 ID·정답 정보·평가 기준이 같은지 검사한다.

같은 ID의 기준·개선 기록을 연결해 점수 변화와 실패 전환을 계산한다.

| 전환 값 | 의미 |
|---|---|
| `resolved` | 실패 → 성공 |
| `new` | 성공 → 실패 |
| `persistent` | 실패 → 실패 |
| `neither` | 성공 → 성공 |

결과는 `paired_comparison.csv`, `comparison.json`, `comparison.md`에 저장한다. 이 단계는 이미지나 모델을 다시 추론하지 않고 저장된 분석 수치를 비교한다.

### 그림·공유 결과를 만드는 코드

| 코드 | 읽는 자료 | 처리와 출력 |
|---|---|---|
| [plot_improvement_cases.py](DeepLabV3Plus/plot_improvement_cases.py) | 전후 분석, 비교 JSON, 원본·정답, 저장된 예측 마스크 | 캐시 마스크의 지표 일치를 확인하고 해결·신규·지속 실패 각각 3장과 기존 대표 사례를 그린다. 선정 ID·규칙·수치는 `case_selection.json/csv`에 기록한다. 모델을 실행하지 않는다. |
| [summarize_improvement.py](DeepLabV3Plus/summarize_improvement.py) | 완료된 학습 기록, 전후 분석·비교, 특정 커밋의 U-Net 공개 기록 | 결과표 CSV, 집단별 변화, 픽셀 오류 요약, 재현 기록을 생성한다. DeepLab 1×3 학습 곡선, 두 모델의 학습 곡선 비교, 2×2 혼동행렬을 그린다. 추론 없이 저장된 수치를 사용한다. |
| [plot_model_example.py](DeepLabV3Plus/plot_model_example.py) | 전후 `best.pt`, 선택한 검증 이미지·정답, 전후 비교 CSV·캐시 마스크 | 두 모델의 확률 지도를 다시 추론하고 이진 예측이 기존 마스크·지표와 일치하는지 확인한다. 원본·확률 지도·이진 예측·윤곽 중첩을 2×4로 그리며, 수치·해시를 JSON에 기록한다. |
| [plot_history.py](DeepLabV3Plus/plot_history.py) | 한 실험의 `history.csv` | 학습 기록을 검사하고 `train.py`의 `plot_curves()`로 1×2 곡선을 다시 그린다. 모델을 불러오지 않는다. |

`summarize_improvement.py`는 `runs`의 기준·개선 실험과 `experiments`의 분석 폴더를 코드에 지정된 경로에서 읽는다. U-Net 기록은 `UNET_COMMIT`의 Git 파일을 읽어 출처와 함께 저장한다. U-Net 재추론 결과를 만드는 단계는 아니다.

공유 결과는 [experiments/improvement_comparison](DeepLabV3Plus/experiments/improvement_comparison)에 모인다. `comparison.md`는 비교 코드가 생성하며, [analysis.md](DeepLabV3Plus/experiments/improvement_comparison/analysis.md)와 [README.md](README.md)의 해석 문장은 생성된 수치·그림을 바탕으로 별도로 정리한다.

혼동행렬은 모든 픽셀을 합산한 결과이고, 주 결과표의 Dice·IoU는 이미지별 점수의 평균이다. 두 집계 방식은 서로 다른 양을 계산한다.

## 8. 공통 평가 코드로 연결되는 흐름

`evaluation` 폴더는 고전 기법·U-Net·DeepLabv3+의 예측을 같은 형식으로 모아 평가하는 별도 경로다.

```text
각 방법의 모듈 또는 가중치
  → benchmark.py: 예측 마스크 · 처리 시간 · 파라미터 정보 저장
  → evaluate.py: 같은 이미지의 세 방법 점수와 결과 그림 집계
  → compare_improvement.py: 두 평가 결과에서 지정한 방법의 전후 차이 계산
```

| 코드 | 역할 |
|---|---|
| [benchmark.py](evaluation/benchmark.py) | `ClassicalPredictor`는 RGB를 BGR로 바꿔 고전 기법의 `segment()`에 전달한다. `SMPPredictor`는 U-Net 또는 DeepLabv3+ 가중치를 불러와 이진 마스크를 만든다. 준비된 RGB 한 장을 마스크로 변환하는 시간을 측정하고 `predictions/`, `timings.csv`, `run.json`을 저장한다. |
| [evaluate.py](evaluation/evaluate.py) | 설정 파일에 지정된 세 방법의 저장 마스크를 읽고, 같은 분할·이미지 ID·데이터인지 확인한다. `per_image.csv`, `comparison.csv`, `summary.json`, `report.md`와 사례 그림을 생성한다. 모델 추론은 이 단계에서 수행하지 않는다. |
| [figures.py](evaluation/figures.py) | 원본·정답·세 방법 예측을 5열로 배치한다. `evaluate.py`가 지정한 기준 방법의 점수로 성공·실패 사례를 선정해 호출한다. |
| [compare_improvement.py](evaluation/compare_improvement.py) | 두 공통 평가 폴더에서 지정한 방법의 같은 이미지들을 연결해 Dice·IoU 변화와 해결·새 실패를 계산한다. DeepLab 전용 `compare_validation.py`와 입력 보고서 형식이 다르다. |

처리 시간에는 각 방법의 입력 변환·추론·출력 변환이 포함되고, 공통 resize·파일 읽기·지표 계산은 제외된다. `evaluate.py`는 마스크와 측정 기록의 해시·측정 조건을 대조해 해당 예측에 대응하는 시간인지 확인한다.
