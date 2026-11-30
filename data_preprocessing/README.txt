ISIC 2018 팀 공통 데이터 코드 공유본

기존 900/300/300 분할과 전처리 픽셀 결과를 유지하면서 재현·오류 검사를 강화한 코드입니다.
이 폴더에는 이미지와 정답 마스크가 없습니다. 기존 ISIC2018_preprocessed_256 데이터가 있으면 그대로 사용하세요. 없다면 아래 재현 명령으로 생성하세요.
기존 데이터 폴더의 code 대신 이 공유본의 code를 사용하세요. 기존 데이터 재전처리는 필요하지 않습니다.

1. 구성
code/prepare_split.py: 공식 학습 데이터에서 시드 42 분할 재현
code/preprocess.py: 원본 분할을 256x256 PNG로 변환
code/report_preprocessing.py: 실제 분할 통계와 학습 증강 단계 그림·횟수 생성
code/dataset.py: 딥러닝 공통 로더
code/common.py: 목록·경로 검사
code/verify_preprocessing.py: 원본 대비 전처리 결과 전체 검사
code/check_training.py: 두 모델의 입력·손실 계산·갱신 연결 검사
splits/: 원본 분할 목록. 이미지 1500개 ID와 이미지 SHA256 포함
processed_manifests/: 기존 256x256 데이터의 목록
requirements.txt: 전처리에 필요한 패키지의 검증 버전
requirements-training.txt: PyTorch 연결 검증 환경의 패키지 버전
.gitignore: 이미지, 정답, 압축파일, 가중치, 캐시 제외

2. 데이터 원칙
ISIC2018_Task1-2_Training_Input의 2,594장과 ISIC2018_Task1_Training_GroundTruth만 사용합니다.
이미지 ID 정렬 → Python random.Random(42).shuffle → 앞 1500개 선정.
앞 900개 train, 다음 300개 val, 마지막 300개 test입니다.
공식 검증/테스트 데이터 및 2016 데이터는 사용하지 않습니다.
이미지 단위 분할입니다. 동일 픽셀 중복은 검사하지만 환자 단위 독립성·유사 이미지 부재까지 보장하지 않습니다.

3. 설치
Python 3.11 이상을 사용하세요. 별도의 가상환경에서 실행을 권장합니다.
전처리만: python -m pip install -r requirements.txt
딥러닝 연결: python -m pip install -r requirements-training.txt
requirements-training.txt는 검증한 CPU 환경 버전입니다. Colab/CUDA 기존 환경은 해당 환경에 맞는 PyTorch를 사용하고 버전을 기록하세요.

4. 새 컴퓨터에서 데이터 재현
공유본 폴더에서 실행하세요. 아래 경로는 각자 실제 폴더로 바꿉니다.

python code/prepare_split.py --images /공식학습이미지폴더 --masks /공식학습마스크폴더 --output /새폴더/ISIC2018_split_seed42
python code/preprocess.py --source /새폴더/ISIC2018_split_seed42 --output /새폴더/ISIC2018_preprocessed_256

출력 폴더는 아직 존재하지 않는 경로를 지정하세요. 실패하면 임시 출력은 정리되고 원본은 보존됩니다.
팀원 모두 같은 splits/manifest.csv를 사용하세요. 함수/정렬 순서가 다르면 같은 시드도 다른 결과를 냅니다.

5. 저장된 전처리
이미지: RGB uint8 0~255, 256x256 PNG, Pillow bilinear.
마스크: L uint8 배경 0 / 병변 255, 256x256 PNG, 최근접 보간.
직접 정사각형으로 resize하여 원본 비율은 달라질 수 있습니다. 이미지와 마스크에 같은 좌표 변환을 적용했습니다.
파일 자체에는 ImageNet 정규화·증강·털 제거를 적용하지 않습니다.
고전 기법은 PNG를 읽고 classical 브랜치에서 확정한 설정으로 분할합니다.
공통 평가에서 Otsu와 하이브리드 설정을 사용하는 방법은 evaluation/README.md를 참고하세요.
OpenCV로 읽으면 BGR이므로 RGB 처리 코드와 혼동하지 마세요.

6. 딥러닝 공통 로더
로더 출력 image는 float32 (3,256,256), mask는 float32 (1,256,256), image_id는 문자열입니다.
이미지에만 ImageNet 정규화가 적용됩니다. RGB/255 → (x-mean)/std.
mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]. 추가 정규화를 중복 적용하지 마세요.
마스크는 0/1로 변환하며 정규화하지 않습니다.
train만 수평/수직 뒤집기 각각 0.5, 0/90/180/270도 균등 회전합니다. 이미지와 마스크를 함께 변환합니다.
이 증강 확률은 공통 코드의 구체화한 설정이므로 두 모델 담당자가 동일하게 사용하세요.
매 epoch train_ds.set_epoch(epoch)를 호출하고 persistent_workers=False를 사용합니다.
seed/epoch/index가 같으면 같은 변환을 적용합니다. 이는 전체 GPU 학습의 완전한 결정성까지 보장하지 않습니다.

아래 예시는 Python 파일에서 main 함수와 if __name__ == '__main__' 보호 아래 실행하세요.
Colab 노트북에서는 num_workers=0을 유지하면 됩니다.

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path('/저장소/data_preprocessing/code')))
from dataset import ISICDataset

root = Path('/데이터/ISIC2018_preprocessed_256')
train_ds = ISICDataset(root, 'train', seed=42)
val_ds = ISICDataset(root, 'val')
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0,
                         persistent_workers=False, generator=torch.Generator().manual_seed(42))
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

# model은 각 담당자가 만든 모델입니다. 예: smp.Unet 또는 smp.DeepLabV3Plus
# encoder_name='resnet34', encoder_weights='imagenet', classes=1, activation=None
# 원래 계획의 BCE 손실을 로짓에 안정적으로 적용하는 BCEWithLogitsLoss를 사용합니다.
criterion = torch.nn.BCEWithLogitsLoss()
for epoch in range(1, 41):
    train_ds.set_epoch(epoch)
    model.train()
    for batch in train_loader:
        image = batch['image'].to(device)
        target = batch['mask'].to(device)
        optimizer.zero_grad()
        logits = model(image)              # 사진만 모델에 입력
        loss = criterion(logits, target)   # 정답은 손실 계산에 사용
        loss.backward()
        optimizer.step()
    # 검증 시 model.eval(), torch.inference_mode() 사용
    # logits.sigmoid() >= 0.5로 예측 마스크 생성
    # 검증 성능으로 체크포인트를 선택; test를 모델 선택에 사용하지 않습니다.

7. 정답을 겹친 그림의 의미
원본 위에 정답을 겹친 preview는 정렬 확인을 위한 사람이 보는 그림입니다.
학습 입력은 CSV images 경로의 피부 사진뿐이며, 겹친 그림을 모델에 넣지 않습니다.
공유본은 미리보기 그림을 포함하지 않고, .gitignore에서 PNG도 제외합니다.

8. 검사
python code/verify_preprocessing.py --raw /원본분할폴더 --processed /전처리폴더 --official-images /공식학습이미지폴더 --report data_audit.json
python code/check_training.py --data /전처리폴더 --report training_check.json
두 번째 검사는 train/val 연결만 검사하며 모델 성능 실험이 아닙니다.
랜덤 초기화 모델의 CPU 배치 2 한 스텝으로 실행합니다. 사전학습 가중치 다운로드, GPU 배치 16 메모리, 40에폭 완주, 성능은 별도 확인해야 합니다.
세 방법의 IoU/Dice, CPU 처리 시간, 모델 파라미터 수 비교는 저장소의 evaluation/README.md를 참고하세요.
공통 처리 시간은 준비된 256×256 이미지에서 마스크를 만들 때까지 측정합니다. 공통 크기 변환과 파일 입출력은 측정 범위에서 제외합니다.

9. 전처리 통계와 증강 과정 출력
기존 전처리 데이터에서도 이 단계만 실행할 수 있습니다. 위 설치 항목의 requirements.txt만 필요합니다.
공유본 폴더에서 아래 경로를 실제 위치로 바꿔 실행하세요. 출력은 새 폴더를 지정합니다.

python code/report_preprocessing.py --data /전처리폴더 --output /새폴더/ISIC2018_preprocessing_report --seed 42 --epochs 40

report.md: 보고용 요약과 증강 그림
split_statistics.csv: 분할별 쌍 수, 원본·변환 해상도, 병변·배경 픽셀 비율
augmentation_by_epoch.csv: 학습 에폭별 좌우·상하 뒤집기와 각 회전각 선택 횟수
augmentation_example.png: 동일한 학습 이미지와 마스크의 좌우 뒤집기 → 상하 뒤집기 → 회전 과정

횟수는 공통 로더와 같은 변환 선택을 시드 42, 1~40에폭으로 재현한 통계입니다.
36,000회는 학습 900장을 40에폭 동안 조회할 때의 횟수입니다. 한 번 조회할 때 여러 변환이 함께 적용될 수 있습니다.
실제 학습에 사용한 시드·에폭 수가 다르면 옵션에 반영하세요.
보고서에 포함된 이미지(augmentation_example.png)는 로컬에서 확인하세요.

10. 출처와 공유
데이터: https://challenge.isic-archive.com/data/ 의 2018 Task 1
정규화: https://smp.readthedocs.io/en/v0.5.0/quickstart.html
사용 전 데이터 라이선스와 인용 요청을 확인하고 보고서에 반영하세요.
생성형 AI 사용 기록: Codex를 데이터 분할·전처리·공통 로더·검증 코드 작성 및 점검에 사용했습니다.
이미지/마스크는 GitHub에 업로드하지 않습니다. 이 폴더의 코드와 CSV를 공유하세요.
