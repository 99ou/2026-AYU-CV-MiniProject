# 피부 병변 분할 공통 평가

7팀 수정 계획서의 기준에 맞춰 **고전 기법·U-Net·DeepLabv3+를 동일한 이미지 300장에서 비교**합니다. 이미지 분류 코드는 포함하지 않습니다. 기본 실행 세트는 검증(`val`)이며, 방법을 확정한 뒤에만 `test`로 최종 평가합니다.

## 생성되는 결과

| 파일 | 내용 |
|---|---|
| `comparison.csv` | 세 방법의 IoU·Dice 평균/표준편차, 실패 수·비율, CPU/GPU 시간, 파라미터 수 |
| `per_image.csv` | 이미지별 각 방법의 IoU·Dice·실패 여부와 수동 분류 태그 |
| `summary.json`, `report.md` | 평가 설정, 비교표, 부족한 항목 경고 |
| `figures/` | 원본 / 정답 / 고전 기법 / U-Net / DeepLabv3+ 순서의 성공·실패 비교 그림 |
| `annotation_template.csv` | 털·저대비·그림자·작은 병변을 사람이 기록하는 양식 |
| `failure_types.csv` | 각 유형의 이미지 수와 방법별 실패 수·비율 |

딥러닝 추론에서는 `benchmark.py`가 전처리된 RGB 사진에 ImageNet 정규화를 적용해 모델에 입력합니다. 정답 마스크는 예측이 끝난 뒤 점수 계산에 사용합니다. 원본·정답·예측을 함께 보여주는 결과 그림은 사람이 비교하기 위한 자료입니다.

## 1. 설치

Python 3.11 이상에서 이 폴더로 이동해 실행합니다.

```bash
python -m pip install -r requirements.txt
```

저장된 마스크의 점수 계산에는 NumPy와 Pillow만 필요합니다. 모델 실행·시간 측정까지 하려면:

```bash
python -m pip install -r requirements-inference.txt
```

PyTorch 버전은 검증한 CPU 환경 기준입니다. 조원들의 CUDA/Colab 환경은 그 환경에 맞는 PyTorch를 사용하고 버전을 기록하세요. OpenCV가 이미 설치돼 있다면 별도 변형을 중복 설치하지 마세요.

## 2. 이미 조원들의 예측 마스크가 있을 때

각 방법의 폴더에 300개의 PNG가 필요합니다. 파일명은 아래 세 형식 중 하나를 지원합니다.

- `ISIC_0000000.png`
- `ISIC_0000000_pred.png` — 현재 `classical` 브랜치의 저장 형식
- `ISIC_0000000_segmentation.png`

마스크는 **256×256 단일 채널**, 배경 0/병변 1 또는 배경 0/병변 255입니다. 누락·중복·추가 ID, 다른 해상도, 확률 영상, RGB 마스크는 오류로 처리하며 자동으로 보정하지 않습니다.

`config.masks_only.example.json`을 `config.json`으로 복사하고, 세 `predictions` 경로를 각자의 결과 폴더로 수정합니다. 상대 경로는 **config 파일의 위치 기준**입니다. `methods`의 순서가 비교 그림의 세 예측 열 순서입니다.

```bash
python evaluate.py --data /데이터/ISIC2018_preprocessed_256 --split val --config config.json --output results/val_v1
```

출력 폴더는 새 경로를 지정하세요. 이 방법은 점수와 그림을 생성하지만 **처리 시간과 파라미터 수는 미측정으로 남습니다.** 저장된 마스크만으로 실제 모델 실행 시간을 추정하지 않습니다.

## 3. 공정한 처리 시간 측정과 예측 생성

세 방법을 같은 컴퓨터에서 같은 옵션으로 측정합니다. 입력은 이미 전처리된 **256×256 RGB**이며, 배치 크기는 1입니다.

포함: 고전 기법의 색 변환·분할·후처리와 설정에 따라 실행되는 털 제거 / 딥러닝 정규화·텐서 변환·장치 전송·추론·sigmoid 및 0.5 이진화·CPU 결과 반환.

제외: 파일 읽기/저장, 모델 로딩, **공통 256×256 리사이즈**, 지표 계산. 이 범위를 모든 방법에 동일하게 적용하며 `run.json`에 명시합니다. 원본 크기부터 시작하는 총 시간을 요구받으면 세 방법 모두에 공통 리사이즈를 포함하도록 변경해야 합니다.

기본은 CPU 스레드 1, 준비 실행 10회, 이미지별 3회 측정 후 평균입니다. 이미지별 평균을 다시 평균해 최종 ms를 계산합니다. CUDA/MPS는 측정 전후 동기화합니다. 반복 추론 결과가 달라지면 오류로 처리합니다.

### 고전 기법

[고전 기법 브랜치](https://github.com/99ou/2026-AYU-CV-MiniProject/tree/classical/classical)의 `classical_seg.py`와 `params/`를 준비합니다. 공통 평가 코드가 RGB를 BGR로 변환하고 `segment(bgr, params)`를 호출합니다. 아래 예시는 해당 브랜치에서 검증셋으로 확정한 하이브리드 설정입니다.

```bash
python benchmark.py --data /데이터/ISIC2018_preprocessed_256 --split val --kind classical --classical-module /조원코드/classical/classical_seg.py --params /조원코드/classical/params/best_params_hybrid.json --device cpu --output runs/classical_val
```

개선 전 Otsu 설정은 `params/best_params.json`으로 실행하고 별도 출력 폴더를 지정합니다. `--params`를 생략하면 코드의 `DEFAULT` 설정을 사용합니다.

### U-Net과 DeepLabv3+

계획서의 **SMP, ResNet34 인코더, 단일 병변 출력**을 지원합니다. 학습된 `state_dict` 파일이나 `model_state_dict`/`state_dict` 키로 감싼 체크포인트를 받습니다. `module.` 접두사도 처리합니다. 아래 경로를 모델 담당자에게 받은 실제 가중치의 위치와 이름으로 바꿉니다.

```bash
python benchmark.py --data /데이터/ISIC2018_preprocessed_256 --split val --kind unet --checkpoint /가중치/unet_bce_best.pt --device cpu --output runs/unet_val_cpu
python benchmark.py --data /데이터/ISIC2018_preprocessed_256 --split val --kind deeplabv3plus --checkpoint /가중치/deeplab/best.pt --device cpu --output runs/deeplab_val_cpu
```

`encoder_weights=None`으로 구조만 만들고 **조원이 학습한 체크포인트 전체를 불러옵니다.** 학습 전 ImageNet 가중치를 새로 받아 덮어쓰지 않습니다. `eval()`과 `inference_mode()`를 사용하고, 출력 로짓에 sigmoid를 적용한 뒤 0.5 이상을 병변으로 판단합니다.

기본 파라미터 수는 모든 층을 학습했다는 계획서 조건을 따릅니다. 인코더를 고정해 학습했다면 `--frozen-encoder`를 붙입니다. 일부 층만 고정하는 등 다른 설정이었다면 별도 반영이 필요합니다. 전체 수와 학습 가능한 수를 둘 다 보고하며, 가중치 파일만으로 원래의 고정 설정을 알아낼 수는 없습니다.

CPU 실행이 모두 끝나면 `config.example.json`을 복사해 각 `predictions`와 `cpu_run` 경로를 맞추고 `evaluate.py`를 실행합니다. 시간 보고서의 데이터·예측 해시, 컴퓨터, 스레드·반복 조건을 검사하여 맞지 않는 시간을 섞지 않습니다.

### GPU 보조 측정

같은 가중치로 `--device cuda` 또는 Apple GPU라면 `--device mps`를 사용하고 **새 출력 폴더**로 실행합니다. config의 해당 모델에 `"gpu_run": "runs/unet_val_gpu/run.json"`처럼 추가합니다. GPU 시간은 CPU와 별도 열에 기록합니다. 고전 기법 CPU 시간과 GPU 시간을 같은 환경의 속도 비교로 해석하지 마세요. 기본 비교 점수는 config에서 지정한 CPU 예측 기준입니다.

## 4. 평가 기준

- IoU = 교집합 / 합집합, Dice = 2×교집합 / (예측 면적+정답 면적)
- 이미지마다 계산한 후 동일 가중치로 평균. 전체 픽셀을 한데 합치지 않습니다.
- 표준편차는 모집단 기준 `ddof=0`입니다.
- 예측·정답이 모두 비어 있으면 1, 한쪽만 비어 있으면 0입니다.
- 실패는 **IoU < 0.65**. 0.65와 같으면 실패로 세지 않습니다.
- 평균 IoU는 일반 IoU이며, 낮은 IoU를 0으로 바꾸는 ISIC 공식 Thresholded Jaccard와 구분합니다.
- 묶음의 `splits/val.csv`, `splits/test.csv`에 있는 확정 ID를 검사합니다. 임의로 재분할하지 마세요.

## 5. 성공·실패 그림과 원인 분석

`case_reference`의 방법을 기준으로 IoU가 높은 성공 3장과 낮은 실패 3장을 선정합니다. 예시 설정은 `classical`을 지정하며, 생략하면 첫 번째 방법을 기준으로 사용합니다. 같은 이미지에서 세 방법을 나란히 보여주므로 고전 기법 실패를 딥러닝이 해결하는지 볼 수 있습니다. 성공/실패는 기준 방법에 대한 분류이며, 같은 그림의 다른 모델은 결과가 다를 수 있습니다. 특정 유형이 3장 미만이면 존재하는 사례만 저장하고 경고합니다.

`annotation_template.csv`에서 다음 열을 작성하세요.

| 열 | 뜻 |
|---|---|
| `hair` | 털이 있는 조건 |
| `low_contrast` | 병변과 주변 피부의 대비가 낮은 조건 |
| `shadow` | 그림자 조건 |
| `small_lesion` | 팀이 정한 작은 병변 조건 |

있으면 `1`, 없으면 `0`, 판단하지 않았으면 빈칸입니다. 여러 조건을 동시에 표시할 수 있습니다. 작은 병변의 기준 등은 팀에서 정하고 보고서에 명시하세요. 이 분류는 관찰된 조건이며 실패 원인이 입증됐다는 뜻은 아닙니다.

```bash
python evaluate.py --data /데이터/ISIC2018_preprocessed_256 --split val --config config.json --annotations /작성한/annotations.csv --output results/val_annotated
```

태그가 1인 이미지들 중 실패한 수·비율을 집계합니다. 빈칸을 '없음'으로 취급하지 않으며 중복 태그 때문에 유형별 수의 합이 전체 이미지 수와 다를 수 있습니다. 정답 마스크만으로 털·저대비·그림자를 자동 판정하지 않습니다.

## 6. 개선 전후 비교

개선 전과 후의 세 방법 결과를 각각 새 폴더로 평가한 뒤 실행합니다.

```bash
python compare_improvement.py --before results/val_v1 --after results/val_v2 --method classical --output results/improvement
```

방법 이름이 바뀌었다면 `--after-method classical_improved`를 추가합니다. 동일 데이터·분할·지표 설정인지 확인한 뒤 이미지별 IoU/Dice 변화, 평균 전후 차이, 실패 수 변화, 해결된 실패와 새로 생긴 실패를 저장합니다. 개선이 없어도 음수나 0을 그대로 보고합니다. 통계적 유의성이나 인과관계를 자동 주장하지 않습니다.

## 7. 테스트 세트 사용

모델·파라미터·개선 방법 선택은 검증 세트에서 합니다. 모두 확정한 후 `benchmark.py`와 `evaluate.py`의 `--split test`를 사용하고 테스트 전용 config/결과 폴더를 만드세요. 테스트 결과를 보고 다시 튜닝하지 않습니다.

## 8. 코드 검증

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/integration_check.py --data /데이터/ISIC2018_preprocessed_256 --output demo_output
python tests/check_model_adapters.py --report model_adapter_check.json
```

통합 검사의 예측은 **검사 목적으로 만든 가짜 예측**입니다. 모든 결과에 `synthetic_validation` 또는 `SYNTHETIC DEMO`를 표시하며 실제 모델 성능으로 발표하면 안 됩니다. 연결 검사의 모델도 랜덤 초기화입니다. 실제 성능표는 조원의 학습된 가중치 또는 실제 예측을 넣어 새로 생성해야 합니다.

### 학습 가중치 연결 확인

2026년 11월 29일에 U-Net 기본 BCE 실험의 40에폭 가중치와 DeepLabv3+ 기본 실험의 33에폭 가중치를 불러와, CPU에서 검증셋 300장씩 예측하고 점수를 계산했습니다. 입력과 가중치를 연결한 실행 기록이며, 각 모델의 개선 실험 및 최종 테스트 결과는 해당 실험의 평가 보고서에서 확인합니다. [VALIDATION.json](VALIDATION.json)은 11월 24일에 수행한 초기 검사 기록입니다.

## 출처 및 공유

계획서의 기준에 맞춰 작성했으며, Codex를 구현과 테스트에 사용했습니다.
데이터·가중치·예측 마스크·원본을 포함한 비교 그림은 GitHub에 올리지 말고 코드와 문서만 공유하세요. `.gitignore`에 기본 제외 규칙을 포함했습니다.
