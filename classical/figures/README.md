# 고전 기법 발표용 그림

이 폴더에는 **그래프 이미지**(`charts/`)와 **발표용 그림을 만드는 코드**가 있습니다.
그림 속 숫자는 모두 `classical_seg.py`와 `params/`의 확정 파라미터로 코드가 직접 계산한 값입니다.

> **데이터 사진이 들어간 그림은 저장소에 올리지 않습니다.** 사례 그림(`cases/`)과 전후 비교(`before_after/`)는
> ISIC 2018 원본 사진 위에 경계선을 그린 것이라 데이터 공유에 해당합니다. 아래에 어떤 그림이었는지만 기록하고,
> 필요하면 각자 데이터로 코드를 실행해 만듭니다 (결과는 `classical/results/figures/`에 저장되며 `.gitignore`로 제외됨).
> `charts/`의 그래프는 막대·선·숫자만 있고 사진이 없어 올려 두었습니다.

## 그림 목록

### charts/ (그래프)
| 파일 | 무엇을 보여주나 | 데이터 |
|---|---|---|
| `01_versions_dice.png` | 네 버전(기본값·베이스라인·K-means·하이브리드)의 평균 Dice, val과 test 나란히 | val·test |
| `02_channel_comparison.png` | 채널별 피부-병변 값 차이와 Dice: 파랑(B) 채널을 고른 근거 | val |
| `03_param_sensitivity.png` | 파라미터별 평균 Dice(54조합): 채널만 크게 영향, 블러·모폴로지는 ±0.01 | val |
| `04_failure_causes_before_after.png` | 실패(IoU<0.65) 원인별 개수, 베이스라인 vs 하이브리드 | val |
| `05_dice_by_condition.png` | 사진 종류별 Dice: K-means는 스티커·테두리에 강하고 잘 되던 사진에 약함 | val |
| `06_ablation.png` | 하이브리드 이후 추가 시도(모폴로지·CLAHE·기준값·GrabCut) 효과: 모두 하락 | val |
| `07_iou_distribution_test.png` | 이미지별 IoU 분포: IoU<0.1인 완전 실패 52 → 20장 | test |
| `08_confusion_matrix_val.png` | 픽셀 혼동행렬 (팀 딥러닝 그림과 같은 형식) | val |

### cases/ (저장소에 없음: `make_cases.py`로 생성. 사진 위 경계선 + 조건 설명, 초록 = 정답, 빨강 = 예측)
| 파일 | 무엇을 보여주나 |
|---|---|
| `06_pipeline_success.png` | 베이스라인 파이프라인 단계별 (원본 → 파랑 채널 → 블러 → Otsu → 모폴로지 → 가장 큰 덩어리 → 결과). val `ISIC_0010447` |
| `07_pipeline_sticker.png` | 같은 파이프라인이 스티커에서 실패하는 순간과 하이브리드 결과. val `ISIC_0008552` |
| `01_improved_cases.png` | 하이브리드로 해결된 사례 4장: 빨간 스티커 `ISIC_0008552`, 주황 스티커 `ISIC_0009599`, 흰 장비 `ISIC_0009504`, 가장자리 그림자 `ISIC_0011143` (val) |
| `02_worsened_cases.png` | 하이브리드로 오히려 나빠진 사례 2장 (병변이 커서 테두리에 닿음): `ISIC_0015009`, `ISIC_0014746` (val) |
| `03_remaining_failures.png` | 남은 실패 3장 (저대비 + 보라색 피부 마커): `ISIC_0013159`, `ISIC_0015947`, `ISIC_0013304` (val) |
| `04_test_success.png` | test 성공 3장 (하이브리드 기준 IoU 상위): `ISIC_0015034`, `ISIC_0015260`, `ISIC_0012445` |
| `05_test_failure.png` | test 실패 3장: 전환 오작동 `ISIC_0014792`, 저대비 `ISIC_0013835`, 빽빽한 털 `ISIC_0012464` |

### before_after/ (저장소에 없음: `make_before_after.py`로 생성. 같은 사진 전후 비교, test)
| 파일 | 무엇을 보여주나 |
|---|---|
| `before_after_steps_ISIC_0002438.png` | 노란 스티커: 위 줄 베이스라인 경로(실패), 아래 줄 하이브리드 경로(성공)를 단계별로 |
| `before_after_steps_ISIC_0000449.png` | 오른쪽 가장자리 그림자 |
| `before_after_steps_ISIC_0010351.png` | 가장자리가 넓게 어두워 사진 거의 전체를 잡던 경우 |
| `before_after_gallery.png` | 기존 코드는 놓치고 하이브리드는 잡은 test 사진 6장 요약 (IoU가 0.5 넘게 오른 30장 중): `ISIC_0002438`, `ISIC_0008524`, `ISIC_0002488`, `ISIC_0010104`, `ISIC_0010351`, `ISIC_0013217` |

## 다시 만들기

```bash
cd classical/figures
pip install matplotlib            # 그림에만 필요 (분할 코드는 opencv-python, numpy만 사용)

python collect.py --data /데이터/ISIC2018_preprocessed_256              # 1) 숫자 계산·캐시 (약 5분, 한 번만)
python make_charts.py --data /데이터/ISIC2018_preprocessed_256          # 2) charts/
python make_cases.py --data /데이터/ISIC2018_preprocessed_256           # 3) cases/
python make_before_after.py --data /데이터/ISIC2018_preprocessed_256    # 4) before_after/
python make_annotation_draft.py --data /데이터/ISIC2018_preprocessed_256  # 5) 실패 조건 표시 초안 (선택)
```

| 코드 | 하는 일 |
|---|---|
| `common.py` | 경로 인자, 한글 폰트(맑은 고딕 → 애플고딕 → Noto Sans CJK → 나눔고딕), 이미지·마스크 읽기 |
| `collect.py` | val·test 600장에 네 버전을 돌려 IoU·Dice·예측 마스크, 파라미터 54조합, 채널 비교, 추가 시도 점수를 캐시로 저장 |
| `make_charts.py` | 그래프 8장 |
| `make_cases.py` | 조건 설명이 들어간 사례 그림 7장 |
| `make_before_after.py` | 같은 사진 단계별 전후 비교 3장 + 요약 갤러리 |
| `make_annotation_draft.py` | 팀 공통 평가 양식(hair, low_contrast, shadow, small_lesion)의 자동 후보 CSV와 확인용 시트 |

새로 만든 그림은 모두 `classical/results/figures/` 아래에 저장됩니다 (저장소에는 안 올라감).
`charts/`의 PNG는 그 결과를 복사해 둔 것입니다. 사진이 들어간 `cases/`, `before_after/`는 복사해 넣지 마세요.

## 주의
- 사례 그림의 사진과 설명은 결과를 직접 보고 고른 것입니다. 파라미터나 데이터가 바뀌면 설명이 맞는지 다시 확인하세요.
- `make_annotation_draft.py`의 값은 자동 후보입니다. 공통 평가에는 사람이 확인한 값을 넣어야 합니다.
- 테스트셋 그림은 확정된 방법으로 만든 결과를 보여주기 위한 것이며, 이를 보고 방법을 다시 고치지 않았습니다.
