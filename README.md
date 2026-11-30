# 2026-S2-CV-MiniProject
2026년 2학기 안양대학교 컴퓨터비전 미니 프로젝트

## 피부 병변 분할 데이터 준비

[data_preprocessing/README.txt](data_preprocessing/README.txt)에 설치, 데이터 다운로드 후 분할·전처리 재현, 모델 담당자의 로더 사용법을 정리했습니다.

- 데이터: ISIC 2018 Task 1 공식 학습 이미지와 정답 마스크 2,594쌍
- 선정: 시드 42로 1,500쌍, 학습 900 / 검증 300 / 테스트 300
- 전처리: RGB 256×256 PNG, 마스크 최근접 보간
- 학습 로더: ImageNet 정규화, 학습 세트에만 이미지·마스크 동기화 증강
- 원본 이미지, 정답 마스크, 모델 가중치는 저장소에 포함하지 않습니다.

### 시작하기

```bash
cd data_preprocessing
python -m pip install -r requirements.txt
python code/prepare_split.py --images /공식학습이미지폴더 --masks /공식학습마스크폴더 --output /새폴더/ISIC2018_split_seed42
python code/preprocess.py --source /새폴더/ISIC2018_split_seed42 --output /새폴더/ISIC2018_preprocessed_256
```

경로는 각자의 실제 위치로 바꿉니다. 출력 폴더는 아직 존재하지 않는 위치를 지정합니다. 검증한 패키지 버전은 requirements 파일을 참고하세요.

검사 결과는 `data_preprocessing/*check*.json`, `data_audit.json` 및 `검토결과.txt`에 있습니다. 모델 연결 검사는 랜덤 초기화 모델의 CPU 배치 2 한 스텝이며 전체 학습이나 성능 평가 결과가 아닙니다.

## 공통 평가

[evaluation/README.md](evaluation/README.md)에 모델별 예측 준비와 실행 방법을 정리했습니다.

- `evaluate.py`: 동일한 300장에 대한 IoU·Dice 평균/표준편차, 실패 수, 성공·실패 비교 그림
- `benchmark.py`: 같은 CPU에서 추론 시간 측정, 모델 파라미터 수 기록 및 예측 저장
- `compare_improvement.py`: 같은 이미지에서 개선 전후 성능과 실패 수 비교
- `config.masks_only.example.json`: 저장된 예측 마스크만으로 평가할 때 사용
- `config.example.json`: 공통 측정 코드의 시간·파라미터 수까지 함께 비교할 때 사용

```bash
cd evaluation
python -m pip install -r requirements.txt
# 설정 예시를 config.json으로 복사한 뒤 세 방법의 예측 폴더 경로를 수정하세요.
python evaluate.py --data /데이터/ISIC2018_preprocessed_256 --split val --config config.json --output results/val_v1
```

학습과 개선 중에는 검증 세트 `val`을 사용하고, 모델과 파라미터를 확정한 후에만 `test`로 최종 평가합니다. 저장된 마스크만으로 실행하면 시간과 파라미터 수는 미측정으로 남습니다. 정확한 시간 비교는 세 방법을 같은 컴퓨터에서 실행해야 합니다.

현재 학습된 딥러닝 가중치는 포함하지 않았습니다. 계획서의 SMP + ResNet34 구조를 지원하며, 실제 모델 구조가 달라졌으면 연결 코드를 맞춰야 합니다. `evaluation/VALIDATION.json`은 코드 검사 기록이며 실제 세 방법의 최종 성능표가 아닙니다.
