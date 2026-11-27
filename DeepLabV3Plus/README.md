# DeepLabv3+ 기준 모델

담당: 이천주 (`99ou`). ISIC 2018 Task 1 피부 병변 분할 프로젝트의 DeepLabv3+ 기준 실험입니다. 팀 공통 데이터 로더를 사용하며, 검증 결과를 바탕으로 개선 실험을 정하기 전의 BCE 기준 모델입니다.

## 실제 기준 실험 결과

2026-11-27에 담당자가 **40에폭 학습을 완료**했습니다. 고정 학습 900장으로 학습하고 검증 300장의 이미지별 평균 Dice로 체크포인트를 선택했습니다. **최적 체크포인트는 33에폭**이며, 마지막 40에폭과 구분합니다.

| 항목 | 최적 체크포인트: 33에폭 | 마지막 기록: 40에폭 |
|---|---:|---:|
| 학습 BCE | 0.05284 | 0.05620 |
| 검증 BCE | 0.14568 | 0.15356 |
| 검증 Dice 평균 | **0.88174** | 0.87503 |
| 검증 IoU 평균 | **0.81159** | 0.80431 |
| 실패 수: IoU < 0.65 | **38 / 300** | 43 / 300 |
| 실패율 | **12.67%** | 14.33% |

수치의 근거는 [40에폭 학습 기록](experiments/baseline/history.csv)과 [완료·최적 에폭 요약](experiments/baseline/summary.json)입니다. 33에폭의 검증 수치는 로컬 `best.pt`의 메타데이터와도 일치합니다. 표는 시드 42의 단일 실험에서 얻은 검증 평균이며, 테스트 성능이나 반복 실험 평균이 아닙니다. 이미지별 지표의 표준편차와 CPU/GPU 추론 시간은 아직 별도 측정하지 않았습니다.

### 학습 곡선

![DeepLabv3+ BCE 기준 모델의 40에폭 학습 곡선: 학습·검증 손실과 검증 Dice·IoU](experiments/baseline/curves.png)

왼쪽은 학습·검증 BCE, 오른쪽은 검증 Dice·IoU입니다. 40에폭까지 학습을 완료했지만 최고 검증 Dice를 기록한 시점은 33에폭이므로, 이후 예측과 공통 평가에는 해당 시점의 `best.pt`를 사용합니다.

### 실제 실행 환경

| 항목 | 기록된 환경 |
|---|---|
| 운영체제 / Python | Windows 11 / Python 3.12.10 |
| GPU | NVIDIA GeForce GTX 1080, VRAM 8GB |
| PyTorch / torchvision | 2.14.0+cu126 / 0.29.0+cu126 |
| CUDA 런타임 / SMP | 12.6 / segmentation-models-pytorch 0.6.0 |
| NumPy / Pillow / matplotlib | 2.3.5 / 13.0.0 / 3.11.2 |
| 정밀도 / DataLoader 작업자 | FP32 / 2 |
| 전체·학습 가능 파라미터 수 | 각각 **22,437,457개** |

환경과 설정은 학습 시 생성된 로컬 `runs/deeplabv3plus_bce/environment.json`, `config.json`에서 확인했습니다. 아래 모델·학습 조건이 실제 실행에 사용됐으며, 배치 16으로 40에폭을 완료했습니다. 원본 실험 기록과 가중치는 `runs/`에 보존하고, 공유용 로그·곡선·요약은 `experiments/baseline/`에 두었습니다.

## 학습 가중치: best.pt

| 항목 | 내용 |
|---|---|
| 파일 | `best.pt` |
| 저장소 기준 로컬 위치 | `DeepLabV3Plus/runs/deeplabv3plus_bce/best.pt` |
| 담당자 PC 위치 | `E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce\best.pt` |
| 선택 기준 | 검증 이미지별 평균 Dice 최대, **33에폭** |
| 연결된 성능 | 검증 Dice **0.88174**, IoU **0.81159**, 실패 **38/300** |
| 크기 | 89,930,965 bytes, 약 **85.76 MiB** |
| 가중치 내용 | 피부 병변 분할 학습을 마친 인코더·디코더 전체 `state_dict` |
| 추가 저장 항목 | `epoch`, `loss`, `architecture`, `encoder`, `val_loss`, `val_dice`, `val_iou`, `val_failure_count` |
| 공유 상태 | 로컬에 보관하며 Git 추적·업로드 대상에서 제외 |

파일 SHA256:

```text
c270168ad6860cbc12635fbba31ffb7b8fc3b5069f46158f22a44e94d88850c9
```

이 파일은 ImageNet 초기 가중치에서 시작해 본 프로젝트 데이터로 학습한 뒤 이번 기준 실험에서 선택한 모델입니다. 저장소를 clone하는 것만으로 가중치가 내려오지는 않으므로, 팀원은 담당자에게 별도로 전달받아 위의 저장소 기준 위치에 두거나 추론 명령의 `--checkpoint`에 실제 경로를 지정합니다. 다운로드용 공유 링크는 아직 등록하지 않았습니다.

공통 `evaluation/benchmark.py`가 이 체크포인트를 직접 읽습니다. 구조를 `encoder_weights=None`으로 만들고 저장된 `state_dict`를 엄격히 불러와 추론하므로, 평가할 때 ImageNet 초기 가중치를 다시 덮어쓰지 않습니다. 실제 사용 명령은 아래 **6. 학습 후 검증 예측과 시간 측정**에 있습니다.

`best.pt`에는 옵티마이저와 난수 상태가 없으므로 중단한 학습을 동일 상태에서 재개하는 파일은 아닙니다. 학습을 처음부터 다시 실행하는 경우에는 새로운 출력 폴더를 사용합니다.

## 모델과 학습 조건

| 항목 | 설정 |
|---|---|
| 모델 | `segmentation_models_pytorch.DeepLabV3Plus` |
| 인코더 | ImageNet 사전학습 ResNet34 |
| 입력 / 출력 | ImageNet 정규화한 RGB 256×256 / 1채널 로짓 |
| 학습 범위 | 인코더를 포함한 모든 파라미터 |
| 손실 | `BCEWithLogitsLoss`, 모델 출력에 별도 sigmoid를 적용하지 않고 손실 계산 |
| 최적화 | Adam, 학습률 `1e-4` |
| 배치 / 에폭 / 시드 | 16 / 40 / 42 |
| 정밀도 | FP32, AMP 사용 안 함 |
| 데이터 | 고정 train 900 / val 300; test는 학습·모델 선택에서 사용하지 않음 |
| 증강 | 공통 로더의 수평·수직 뒤집기, 90도 단위 회전; 학습 데이터만 적용 |
| 에폭별 증강 | U-Net과 같이 `set_epoch(1)`부터 `set_epoch(40)`까지 사용 |
| 모델 선택 | 검증 데이터의 이미지별 Dice 평균이 최고인 체크포인트 |
| 이진화 | 공통 평가와 같은 `sigmoid >= 0.5` |

공통 `data_preprocessing/code/dataset.py`를 직접 불러옵니다. 저장된 PNG에 정규화나 증강을 중복 적용하지 않습니다. 검증 IoU·Dice는 이미지별 점수의 평균이며 실패는 IoU < 0.65입니다. U-Net의 기존 학습 로그는 `> 0.5`를 사용하므로, 최종 모델 간 비교에는 동일한 공통 평가 경로를 사용하세요.

## 1. PowerShell에서 작업 폴더로 이동

아래 명령은 앞 단계에서 만든 Python 3.12 가상환경을 사용합니다. 별도의 활성화 명령은 필요하지 않습니다.

```powershell
Set-Location E:\CV_SLD
.\.venv\Scripts\python.exe --version
```

공통 전처리 데이터는 다음 경로에 준비되어 있어야 합니다.

```text
E:\CV_SLD\datasets\ISIC2018_preprocessed_256
```

이 폴더의 `manifest.csv`, `train.csv`, `val.csv`, `test.csv`와 각 split의 `images/`, `masks/`를 그대로 사용합니다. 공식 검증·테스트 원본 폴더를 이 경로 대신 지정하지 않습니다.

## 2. GTX 1080용 패키지 설치

이 PC의 GTX 1080은 Pascal GPU입니다. PyTorch 2.15부터 공식 CUDA 12.6 wheel 배포가 중단되어 Pascal용 사전 빌드를 지원하지 않습니다. 따라서 **PyTorch 2.14.0 + torchvision 0.29.0의 CUDA 12.6 빌드**를 먼저 설치합니다. 공식 인덱스의 Windows Python 3.12 wheel 존재와 SMP 0.6.0의 패키지 요구 조건을 확인한 조합입니다. GPU에서 실제 연산되는지는 다음 단계에서 확인합니다.

각 명령이 성공한 뒤 다음 명령을 실행하세요.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r .\DeepLabV3Plus\requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

`data_preprocessing/requirements-training.txt`에는 다른 환경에서 확인한 PyTorch 2.15.0이 지정되어 있으므로, 이 GPU 환경에는 위의 전용 requirements를 사용합니다. U-Net 담당자의 실제 실행 환경과 버전이 다를 수 있으므로 실험 보고서에 환경 차이를 기록하고, 최종 추론 시간 비교는 같은 PC·같은 환경에서 수행합니다.

## 3. 학습 전 연결 확인

```powershell
.\.venv\Scripts\python.exe .\DeepLabV3Plus\train.py --check --device cuda
```

이 명령은 랜덤 초기화 모델을 평가 모드로 실행해 입력 2개의 순전파를 확인합니다. ImageNet 가중치를 다운로드하지 않으며 옵티마이저 갱신, 학습 결과 폴더 생성, 체크포인트 저장을 하지 않습니다. 이것은 모델 연결 검사이고 실제 성능 검증은 아닙니다.

이 검사는 **배치 16의 역전파와 옵티마이저 상태를 포함한 전체 학습 메모리 사용량까지 보장하지 않습니다.** GPU 실행 오류가 발생하면 오류를 해결한 후 학습을 시작하세요. CUDA 검사 실패를 무시하고 CPU로 자동 전환하지 않습니다.

## 4. 40에폭 기준 학습 실행

```powershell
.\.venv\Scripts\python.exe .\DeepLabV3Plus\train.py --device cuda
```

기본 설정을 명시해서 실행하려면 아래와 같습니다. 위 명령과 아래 명령 중 하나만 사용하세요. 현재 담당자 PC에는 이 기본 출력 경로의 학습이 이미 완료되어 있으므로, 다시 학습할 때는 아래 재실행 예시처럼 새로운 `--output`을 지정합니다.

```powershell
.\.venv\Scripts\python.exe .\DeepLabV3Plus\train.py --data E:\CV_SLD\datasets\ISIC2018_preprocessed_256 --output E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce --epochs 40 --batch-size 16 --lr 0.0001 --seed 42 --workers 2 --device cuda
```

처음 실제 학습을 실행할 때 ImageNet 사전학습 가중치를 다운로드할 수 있으므로 인터넷 연결이 필요합니다. 데이터 분할과 공통 전처리를 다시 생성하지 않습니다.

Windows에서 DataLoader 작업자 오류가 발생하면 `--workers 0`을 지정할 수 있습니다. 학습 조건을 유지하기 위해 메모리 부족 시 배치를 자동으로 줄이지 않습니다. 배치 크기를 변경하는 실험은 기준 실험과 구분하고 변경 이유와 설정을 기록하세요.

기존 출력이 있는 경로에는 새 학습 결과를 덮어쓰지 않습니다. 중단된 실험은 저장된 최고 가중치와 완료된 에폭의 로그를 확인할 수 있지만, **옵티마이저 상태를 이어 학습하는 resume 기능은 없습니다.** 처음부터 다시 실행할 때는 새 출력 경로를 지정합니다.

```powershell
.\.venv\Scripts\python.exe .\DeepLabV3Plus\train.py --device cuda --output E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce_retry
```

## 5. 학습 결과 확인

기본 출력 폴더는 `E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce`입니다.

| 파일 | 내용 |
|---|---|
| `best.pt` | 검증 Dice가 최고인 모델의 `state_dict`, 에폭, 검증 Dice; 공통 추론 코드와 호환 |
| `history.csv` | 매 에폭의 `train_loss`, `val_loss`, `val_dice`, `val_iou`, `val_failure_count`, `epoch_seconds` |
| `config.json` | 데이터 위치와 모델·학습 설정 |
| `environment.json` | 실행 환경과 패키지 버전 |
| `curves.png` | 매 에폭 갱신되는 학습 곡선 |
| `summary.json` | 완료 에폭 수, 전체 완료 여부, 최고 검증 Dice와 해당 에폭 |

```powershell
Get-Content .\DeepLabV3Plus\runs\deeplabv3plus_bce\history.csv -Tail 5
```

검증 점수는 모델 선택용이며 테스트 성능으로 표현하지 않습니다. `runs/`는 Git에서 제외되어 있으므로 가중치·예측을 팀원에게 전달할 때 별도 공유 경로를 사용하세요. 이번 기준 실험의 `history.csv`, `curves.png`, `summary.json`은 [experiments/baseline](experiments/baseline/)에 공유용으로 정리했습니다. CSV는 수치와 행 순서를 그대로 유지하면서 줄바꿈만 LF로 통일했고, 곡선·요약은 원본과 동일합니다. `runs/`의 원본 파일은 변경하지 않았습니다.

## 6. 학습 후 검증 예측과 시간 측정

실제 학습으로 `best.pt`가 생성된 뒤 실행하는 명령입니다. 같은 가중치로 CPU와 GPU를 별도 측정합니다. 두 출력 폴더는 새 경로여야 합니다.

```powershell
.\.venv\Scripts\python.exe .\evaluation\benchmark.py --data E:\CV_SLD\datasets\ISIC2018_preprocessed_256 --split val --kind deeplabv3plus --checkpoint E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce\best.pt --device cpu --output E:\CV_SLD\DeepLabV3Plus\runs\val_cpu
.\.venv\Scripts\python.exe .\evaluation\benchmark.py --data E:\CV_SLD\datasets\ISIC2018_preprocessed_256 --split val --kind deeplabv3plus --checkpoint E:\CV_SLD\DeepLabV3Plus\runs\deeplabv3plus_bce\best.pt --device cuda --output E:\CV_SLD\DeepLabV3Plus\runs\val_cuda
```

각 폴더에 `predictions/`, `timings.csv`, `run.json`이 생성됩니다. 공통 `evaluation/evaluate.py`는 세 방법의 예측을 모두 요구하므로, U-Net·고전 기법 결과와 함께 정주하 님의 평가 절차로 비교합니다. 실패 사례를 분석해 개선 방법을 확정한 후 최종 테스트 평가를 별도로 진행합니다.

## 근거와 구현 기록

구현 확인(2026-11-27): Windows/Python 3.12.10, PyTorch 2.14.0+cu126,
torchvision 0.29.0+cu126, SMP 0.6.0, NumPy 2.3.5, Pillow 13.0.0,
matplotlib 3.11.2 환경에서 패키지 의존성 검사와 아래 5개 자동 검사가 통과했습니다.

- 불균등한 마지막 검증 배치를 포함한 BCE 집계, Dice/IoU/실패 수, 0.5 경계값 처리
- 학습 배치 1 방지
- 기존 결과 및 데이터 폴더 보호
- 자체적으로 일관되어도 팀의 고정 목록과 다른 CSV 거절
- 학습 없이 저장한 랜덤 모델 체크포인트와 공통 추론 코드의 예측 일치

구현 당시 GTX 1080에서 `--check --device cuda`도 통과했습니다. 출력은 `(2, 1, 256, 256)`,
파라미터 수는 22,437,457입니다. 이 연결 검사는 역전파·옵티마이저 갱신 없이 수행했습니다.
이후 담당자가 별도로 실제 학습을 실행해 배치 16으로 40에폭을 완료했으며, 그 결과는 이 문서 상단의 실제 기준 실험 결과에 기록했습니다.

자동 검사를 다시 실행하려면 다음 명령을 사용합니다. 임시 랜덤 체크포인트만 사용하며 학습하지 않습니다.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\DeepLabV3Plus\tests -p "test_*.py" -v
```

- [SMP DeepLabV3+ 공식 문서](https://smp.readthedocs.io/en/v0.6.0/models.html#deeplabv3)
- [PyTorch 2.15의 CUDA 12.6/Pascal 배포 지원 종료 공지와 2.14 설치 방법](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
- [SMP 0.6.0 패키지 정보](https://pypi.org/project/segmentation-models-pytorch/0.6.0/)
- 생성형 AI 사용: Codex를 기준 학습 코드 구현·검토, 연결 검사, 실행 안내 및 실험 결과 문서화에 사용했습니다. 실제 40에폭 학습은 담당자가 직접 실행했으며, 기록된 로그·요약·체크포인트 메타데이터를 확인해 결과를 작성했습니다.
