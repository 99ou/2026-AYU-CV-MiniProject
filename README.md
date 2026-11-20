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

공통 IoU·Dice 평가 코드는 아직 포함하지 않았습니다. 각 방법의 구현이 준비된 뒤 추가할 예정입니다.
