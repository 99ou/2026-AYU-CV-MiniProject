# 2026-S2-CV-MiniProject
2026년 2학기 안양대학교 컴퓨터비전 미니 프로젝트

## 피부 병변 분할 데이터 준비

[data_preprocessing/README.txt](data_preprocessing/README.txt)에 설치, 분할·전처리 재현, 공통 로더 사용법과 증강·통계 보고서 생성 방법을 정리했습니다.

- 데이터: ISIC 2018 Task 1 공식 학습 이미지와 정답 마스크 2,594쌍
- 선정: 시드 42로 1,500쌍, 학습 900 / 검증 300 / 테스트 300
- 전처리: 사진은 쌍선형 보간, 정답 마스크는 최근접 이웃 보간으로 256×256 PNG 저장
- 공통 로더: 딥러닝 입력에 ImageNet 정규화 적용. 학습 세트에서는 사진과 마스크에 같은 좌우·상하 뒤집기와 90° 단위 회전 적용
- 원본 이미지, 정답 마스크, 모델 가중치는 저장소에 포함하지 않습니다.

### 시작하기

저장소 최상위 폴더에서 시작합니다.

```bash
cd data_preprocessing
python -m pip install -r requirements.txt
python code/prepare_split.py --images /공식학습이미지폴더 --masks /공식학습마스크폴더 --output /새폴더/ISIC2018_split_seed42
python code/preprocess.py --source /새폴더/ISIC2018_split_seed42 --output /새폴더/ISIC2018_preprocessed_256
```

경로는 각자의 실제 위치로 바꿉니다. 출력 폴더는 아직 존재하지 않는 위치를 지정합니다. 검증한 패키지 버전은 requirements 파일을 참고하세요.

전처리 데이터가 준비되어 있으면 `data_preprocessing` 폴더에서 다음 명령으로 증강 그림과 통계만 생성할 수 있습니다.

```bash
python code/report_preprocessing.py --data /데이터/ISIC2018_preprocessed_256 --output /새폴더/ISIC2018_preprocessing_report --seed 42 --epochs 40
```

출력 폴더에는 요약(`report.md`), 분할별 통계(`split_statistics.csv`), 에폭별 증강 선택 횟수(`augmentation_by_epoch.csv`), 이미지·마스크의 단계별 증강 그림(`augmentation_example.png`)이 생성됩니다. 증강 횟수는 로더의 선택을 재현한 집계입니다.

전처리 검사 기록은 `data_preprocessing`의 `data_audit.json`, `*check*.json`, `검토결과.txt`에 있습니다.

## 공통 평가

[evaluation/README.md](evaluation/README.md)에 모델별 예측 준비와 실행 방법을 정리했습니다.

- `evaluate.py`: 동일한 300장에 대한 IoU·Dice 평균/표준편차, 실패 수, 성공·실패 비교 그림
- `benchmark.py`: 같은 CPU에서 추론 시간 측정, 모델 파라미터 수 기록 및 예측 저장
- `compare_improvement.py`: 같은 이미지에서 개선 전후 성능과 실패 수 비교
- `config.masks_only.example.json`: 저장된 예측 마스크만으로 평가할 때 사용
- `config.example.json`: 공통 측정 코드의 시간·파라미터 수까지 함께 비교할 때 사용

저장소 최상위 폴더에서 다음 명령을 실행합니다.

```bash
cd evaluation
python -m pip install -r requirements.txt
# config.masks_only.example.json을 config.json으로 복사하고 세 방법의 예측 경로를 설정하세요.
python evaluate.py --data /데이터/ISIC2018_preprocessed_256 --split val --config config.json --output results/val_v1
```

학습과 개선 중에는 검증 세트 `val`을 사용하고, 모델과 파라미터를 확정한 후에만 `test`로 최종 평가합니다. 저장된 마스크만으로 실행하면 시간과 파라미터 수는 미측정으로 남습니다. 정확한 시간 비교는 세 방법을 같은 컴퓨터에서 실행해야 합니다.

공통 평가 코드는 SMP와 ResNet34를 사용하는 U-Net·DeepLabv3+를 지원합니다. 조원이 별도로 전달한 두 모델의 기본 학습 가중치로 2026년 11월 29일에 검증 이미지 300장씩 실행을 확인했습니다. 검증 범위는 공통 평가 README에 기록했습니다.
