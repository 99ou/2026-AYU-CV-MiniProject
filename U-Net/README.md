# U-Net (담당: 김민규)

ISIC 2018 Task 1 피부 병변 분할을 위한 U-Net 학습 코드입니다.

## 사용 방법

1. 전처리 코드로 만든 데이터가 `data_preprocessing/preprocessed_data`에 있어야 합니다.
2. 필요한 패키지를 설치합니다.
   ```bash
   pip install -r data_preprocessing/requirements-training.txt
   pip install matplotlib
   ```
   GPU를 쓰려면 PyTorch를 CUDA 버전으로 설치합니다.
3. 학습을 실행합니다.
   ```bash
   cd U-Net
   python train.py
   ```
4. 결과는 `runs/unet_bce/`에 저장됩니다.
   - `best.pt`: 검증 Dice가 가장 높은 에폭의 모델
   - `history.csv`, `curves.png`: 에폭별 손실·검증 Dice와 학습 곡선

결과 폴더에 이미 `best.pt`가 있으면 덮어쓰지 않고 멈춥니다.
Windows에서 DataLoader 에러가 나면 `train.py`의 `WORKERS`를 0으로 바꾸세요.

## 학습 방법

| 항목 | 내용 |
|---|---|
| 모델 | segmentation_models_pytorch의 U-Net, 인코더는 ImageNet 사전학습 ResNet34 |
| 입력 / 출력 | 256×256 RGB (ImageNet 정규화) / 1채널 병변 마스크 |
| 데이터 | train 900장으로 학습, val 300장으로 모델 선택, test 300장은 사용하지 않음 |
| 증강 | 학습 데이터만 뒤집기·90° 회전, 에폭마다 다르게 적용 |
| 손실 | BCE (`BCEWithLogitsLoss`) |
| 학습 조건 | Adam, 학습률 1e-4, 배치 16, 40 에폭, 시드 42 |
| 모델 선택 | 매 에폭 검증 데이터의 이미지별 Dice 평균을 계산하고, 가장 높은 에폭을 `best.pt`로 저장 |