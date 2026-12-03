# 고전 기법 (학습 없음)

피부경(dermoscopy) 사진에서 병변 영역을 **학습 없이 OpenCV만으로** 잘라내는 부분입니다.
U-Net, DeepLabv3+와 같은 테스트셋에서 비교하기 위한 기준점 역할을 합니다.

- 입력: `data_preprocessing/code/preprocess.py`가 만든 `ISIC2018_preprocessed_256` 폴더
  (256×256 RGB PNG, 마스크 0/255, `train.csv`·`val.csv`·`test.csv`)
- 고전 기법은 학습이 없으므로 **train 900장은 쓰지 않습니다.**
- **파라미터 선택과 실패 분석은 검증셋(val 300장)에서만** 합니다. 테스트셋(300장)은 마지막에 한 번만 평가합니다.
  테스트 결과를 보고 방법을 다시 바꾸면 딥러닝과의 비교가 공정하지 않기 때문입니다.

## 파일 구성

| 파일 | 하는 일 |
|---|---|
| `classical_seg.py` | 분할 본체. 세 가지 방법(`otsu` / `kmeans` / `hybrid`), 파라미터 탐색(`tune`), 평가(`eval`) |
| `visualize_failures.py` | 검증셋의 실패 사진을 그림으로 모으고, 원인 후보를 수치로 자동 분류 |
| `compare_methods.py` | 기본값·베이스라인·K-means·하이브리드를 같은 사진에 나란히 그려 비교 |
| `ablation.py` | 하이브리드 이후 추가 개선 시도(CLAHE, GrabCut 등)를 한 번에 비교해 표로 저장 |
| `requirements.txt` | 필요한 패키지 (`opencv-python`, `numpy`) |
| `figures/` | 발표용 그래프(PNG)와 그림을 만드는 코드. 데이터 사진이 들어간 사례 그림은 올리지 않고 코드로 생성. 설명은 `figures/README.md` |
| `params/` | 검증셋에서 확정한 파라미터 (`best_params.json` 베이스라인, `best_params_kmeans.json`, `best_params_hybrid.json` 최종). 팀 공통 평가에 그대로 넣어 씀 |

## 결과 요약 (검증셋 val 300장)

| 버전 | 방법 | val Dice | val IoU | 실패 (IoU<0.65) |
|---|---|---|---|---|
| ① 기본값 | Otsu, 처음 정한 파라미터 (회색조, 털 제거 켬) | 0.635 | 0.550 | 143 |
| ② **베이스라인** | Otsu, 검증셋에서 tune한 파라미터 | **0.723** | 0.642 | 109 |
| ③ K-means | Lab 색 군집화 + 가운데 군집 선택 | 0.667 | 0.567 | 156 |
| ④ **하이브리드 (최종)** | ②를 쓰다가, 결과가 테두리에 닿으면 ③으로 교체 | **0.762** | **0.674** | **104** |

- 개선 전·후 비교의 "전"은 ② 베이스라인입니다. 계획서의 방법(블랙햇 → 블러 → Otsu → 모폴로지 → 최대 연결 요소)을
  검증셋에서 맞춘 버전이기 때문입니다.
- 테스트셋(300장)에서도 개선이 유지됐습니다: Dice **0.693 → 0.771**, 실패 **119 → 104장**. 자세한 내용은 아래 [6].

## 전체 흐름

```
[1] 베이스라인        계획서 파이프라인 구현 → 검증셋에서 파라미터 54조합 탐색    Dice 0.635 → 0.723
        ▼
[2] 실패 분석          IoU 0.65 미만을 실패로 보고 그림과 수치로 원인 분류
        ▼             → "가장 큰 덩어리" 규칙이 색 스티커·어두운 테두리를 고름
[3] 개선              K-means(색+위치) 시도 → 단독은 손해 → Otsu와 합친 하이브리드  Dice 0.762
        ▼
[4] 추가 시도 (ablation)  CLAHE, GrabCut, 기준값·모폴로지 조정 → 하이브리드를 넘는 것 없음
        ▼
[5] 테스트셋 1회 평가    베이스라인 Dice 0.693 → 하이브리드 0.771 (실패 119 → 104장)
```

---

## [1] 베이스라인 (`method="otsu"`)

`segment()` 함수가 아래 순서로 처리합니다.

```
컬러 사진 (256×256)
 → ① 채널 하나 고르기 (밝기 영상 1장으로)
 → ② 블랙햇으로 털 찾기 → 인페인팅으로 지우기   (hair_kernel=0이면 생략)
 → ③ 가우시안 블러
 → ④ Otsu 임계값 (반전: 어두운 곳 = 흰색 = 병변 후보)
 → ⑤ 열림 → 닫힘 (모폴로지)
 → ⑥ 연결 요소 하나만 남기기
 → ⑦ 구멍 메우기
 → 병변 마스크 (0/255)
```

| 단계 | 하는 일 | 왜 필요한가 | 파라미터 |
|---|---|---|---|
| ① 채널 | 컬러(값 3개)를 값 1개짜리 영상으로 바꿈 | Otsu는 값 하나의 히스토그램에서 기준선을 긋는 방법이라 채널이 하나여야 함 | `channel`: gray / blue / lab_l |
| ② 털 제거 | 블랙햇(닫힘 − 원본)으로 "주변보다 어둡고 가는 것"을 뽑고 `cv2.inpaint`로 주변 색으로 채움 | 털도 어두워서 병변으로 잡힐 수 있음 | `hair_kernel`(0=생략), `hair_thresh` |
| ③ 블러 | 주변 픽셀 평균으로 흐리게 함 | 피부 결·잡티를 줄여 히스토그램을 깔끔하게. 대신 작은 병변·경계도 흐려지는 트레이드오프 | `blur` |
| ④ Otsu | 0~255 모든 기준값을 시험해 두 무리(병변/피부)가 가장 잘 갈리는(클래스 간 분산 최대) 값을 자동으로 고름 | 사진마다 밝기가 달라도 사람이 기준값을 정하지 않아도 됨 | 없음 (자동) |
| ⑤ 모폴로지 | 열림으로 작은 점 제거, 닫힘으로 작은 틈 메움 (타원 커널) | Otsu 결과에 점 잡음과 끊긴 경계가 남음 | `morph_kernel` |
| ⑥ 연결 요소 | 붙어 있는 흰 픽셀끼리 덩어리로 묶고 하나만 고름 (기본: 가장 큰 것) | "사진의 주인공인 병변이 가장 큰 어두운 물체"라는 가정 | `component`: largest / center |
| ⑦ 구멍 메우기 | 바깥에서 flood fill 해서 안쪽에 갇힌 빈 곳을 채움 | 병변 안의 밝은 부분 때문에 도넛 모양이 생김 | `fill_holes` |

### 파라미터 탐색 (`tune`)

검증셋 300장에 아래 2×3×3×3 = 54조합을 모두 돌려 평균 Dice가 가장 높은 조합을 `best_params.json`에 저장합니다.
조합별 점수는 `best_params_grid.csv`에 남습니다.

| 파라미터 | 후보 | 선택된 값 |
|---|---|---|
| `channel` | gray, blue | **blue** |
| `hair_kernel` | 0, 9, 15 | **0 (털 제거 끔)** |
| `blur` | 3, 5, 7 | 7 |
| `morph_kernel` | 3, 7, 11 | 11 |

**파랑 채널이 가장 큰 차이를 만들었습니다.** 블러·모폴로지 크기는 바꿔도 Dice가 ±0.01 정도만 변했습니다.
채널만 바꿔 비교한 결과입니다 (다른 파라미터는 베이스라인과 동일).

| 채널 | 피부−병변 값 차이 (중앙값) | val Dice |
|---|---|---|
| R (빨강) | 23.8 | 0.465 |
| V (HSV 밝기 = max(R,G,B)) | 25.1 | 0.482 |
| L (Lab 밝기) | 44.6 | 0.616 |
| gray (가중 평균) | 46.1 | 0.626 |
| G (초록) | 53.6 | 0.654 |
| **B (파랑)** | **60.0** | **0.723** |

- 피부는 붉어서 R이 가장 큰 값이고, 그래서 V(= 세 값 중 최댓값)가 사실상 R과 같아져 대비가 작습니다.
- 멜라닌은 파장이 짧은 빛(파랑)을 많이 흡수해서 파랑 채널에서 병변이 가장 어둡게 두드러집니다.

**털 제거를 끈 쪽이 평균적으로 더 좋았습니다.** 털이 없는 사진이 대부분이고, 블랙햇이 병변 안의 어두운 점이나 경계까지
털로 보고 지우는 경우가 있기 때문으로 보입니다. 털 제거(inpaint)가 빠지면서 처리 시간도 줄었습니다.

---

## [2] 실패 분석 (`visualize_failures.py`)

**실패 기준:** 이미지별 IoU < 0.65 (ISIC 2018 챌린지 공식 평가의 thresholded Jaccard 기준과 같은 값).

실패 사진마다 아래 수치를 자동으로 계산하고 원인 후보(`auto_cause`)를 붙입니다. 원인이 겹치면 `+`로 모두 적습니다.

| 수치 | 뜻 |
|---|---|
| `touches_border` | 예측이 사진 테두리에 닿았는지 |
| `pred_ratio` | 예측 면적 ÷ 정답 면적 (>1 과대, <1 과소 분할) |
| `wrong_sat` | 잘못 잡은 영역의 평균 채도 (높으면 색 스티커) |
| `contrast` | 병변 안/밖의 파랑 채널 값 차이 (작으면 저대비) |
| `lesion_ratio` | 정답 병변이 사진에서 차지하는 비율 |
| `dark_corner` | 네 모서리의 어두운 픽셀 비율 (참고) |
| `hair_ratio` | 병변 밖 블랙햇 응답 비율 (참고) |

| 원인 후보 | 판정 조건 |
|---|---|
| `color_marker` | 예측이 테두리에 닿고, 정답보다 1.3배 이상 크거나 거의 안 겹침(IoU<0.1), 그 영역 채도 > 90 |
| `dark_border` | 위와 같은데 채도가 낮음 (비네팅·그림자·검은 테두리·자 눈금 등) |
| `low_contrast` | `contrast` < 25 |
| `small_lesion` | `lesion_ratio` < 3% |
| `over_seg` / `under_seg` / `other` | 위에 해당 없을 때 면적 비율로 구분 |

- 기준값은 검증셋에서 성공·실패 사진의 분포를 비교해 정했습니다. 예: `contrast` 중앙값은 실패 36, 성공 77.
- 털(`hair_ratio`)은 피부 결까지 같이 잡혀 성공·실패 차이가 거의 없어 자동 판정에서 뺐습니다. 그림을 보고 사람이 판단합니다.

**베이스라인의 실패 109장 원인 (자동 분류, 중복 포함)**

| 원인 | 장수 |
|---|---|
| 저대비 `low_contrast` | 41 |
| 어두운 테두리 `dark_border` | 31 |
| 과소 분할 `under_seg` | 28 |
| 색 스티커 `color_marker` | 26 |
| 작은 병변 `small_lesion` | 17 |

**핵심 발견:** 가장 심하게 틀린 사진들은 Otsu 직후에는 가운데 병변이 제대로 잡혀 있는데, ⑥단계에서 **병변보다 큰 색 스티커나
어두운 테두리 덩어리를 골라** 틀렸습니다. 계획서에서 예상한 원인(털·저대비·그림자·작은 병변)에 없던 **색 스티커**가 실제로는 큰 비중이었습니다.

---

## [3] 개선

### 시도 1: 가운데 덩어리 고르기 (`component="center"`)
테두리에 닿는 덩어리를 후보에서 빼고, `면적 × (1 − 0.5 × 중심에서의 거리)`가 가장 큰 덩어리를 고릅니다.
→ val Dice 0.723 → 0.737. 오르긴 했지만, **원래 성공하던 큰 병변(테두리에 닿는 사진 22장)이 오히려 빠져서** 효과가 작았습니다.

### 시도 2: 밝기 대신 색으로 나누기 (`method="kmeans"`)
```
컬러 사진 → 블러 → Lab 변환 → 픽셀을 색이 비슷한 k개 그룹으로 군집화
 → 각 그룹의 "중심에서의 평균 거리" 계산 → 가장 가운데에 모인 그룹 = 병변
 → 모폴로지 → 연결 요소 → 구멍 메우기
```
- 피부는 사진 전체에 퍼져 있고, 스티커·테두리는 가장자리에 몰려 있고, 병변은 가운데에 몰려 있다는 가정입니다.
- 군집화는 **사진 한 장의 픽셀만으로** 그때그때 하므로 학습이 없습니다. `cv2.setRNGSeed(42)`로 결과를 고정합니다.
- 검증셋에서 36조합(k 2/3/4, 색 특징 lab/ab, 모폴로지 7/11/15, 연결 요소 largest/center)을 탐색했고,
  **k=3, 색만(ab), 모폴로지 7, largest**가 선택됐습니다.

K-means 단독은 평균 Dice 0.667로 베이스라인보다 낮았지만, 원인별로 보면 강점이 뚜렷했습니다.

| 사진 종류 | 장수 | 베이스라인 Dice | K-means Dice |
|---|---|---|---|
| 베이스라인이 성공한 사진 | 191 | **0.911** | 0.759 |
| 색 스티커 | 26 | 0.110 | **0.409** |
| 어두운 테두리 | 31 | 0.191 | **0.482** |
| 저대비 | 41 | 0.401 | **0.474** |
| 작은 병변 | 17 | 0.110 | **0.242** |

색으로 나누면 스티커·테두리에는 덜 속지만, 병변 안의 진한 부분과 연한 부분을 다른 그룹으로 갈라 **잘 되던 사진에서 손해**를 봤습니다.

### 최종: 하이브리드 (`method="hybrid"`)
두 방법이 잘하는 곳이 달라서 합쳤습니다.
1. 먼저 베이스라인(Otsu)으로 찾습니다.
2. 결과가 **사진 테두리에 닿고** 면적이 `switch_area`보다 크면, 그 사진만 K-means 결과로 바꿉니다.

Otsu·K-means는 각자 tune한 최적값을 그대로 쓰고, 하이브리드 tune은 전환 기준만 고릅니다.

| `switch_area` | val Dice | 실패 |
|---|---|---|
| **0 (테두리에 닿기만 하면 교체)** | **0.762** | **104** |
| 0.1 | 0.753 | 106 |
| 0.2 | 0.737 | 109 |
| 0.3 | 0.732 | 109 |

- 하이브리드 후 원인별 실패: **색 스티커 26 → 15장, 어두운 테두리 31 → 11장.** 저대비(약 40장)는 거의 그대로입니다.
- **나빠진 사진도 있습니다 (30장).** 병변이 커서 원래 테두리에 닿는 사진까지 K-means로 바뀌어, 병변의 일부만 잡게 됩니다.
  전환 규칙이 "스티커"와 "큰 병변"을 구분하지 못하는 것이 약점입니다. (`compare_methods.py`의 `worsened.png`)

---

## [4] 추가 시도 (`ablation.py`)

하이브리드를 기준으로 한 가지씩만 바꿔, 남은 실패(저대비·과소 분할·경계)를 겨냥한 고전 기법을 시험했습니다.

| 시도 | 노린 문제 | val Dice | 기준 대비 | 실패 |
|---|---|---|---|---|
| 하이브리드 (기준) | | 0.762 | — | 104 |
| 모폴로지 15 | 11이 후보 최댓값이었으므로 범위 확인 | 0.758 | −0.004 | 105 |
| 모폴로지 21 | 〃 | 0.747 | −0.015 | 114 |
| CLAHE (국소 대비 강화) | 저대비 | 0.715 | −0.047 | 126 |
| Otsu 기준값 ×1.05 | 과소 분할 | 0.759 | −0.003 | 101 |
| Otsu 기준값 ×1.10 | 〃 | 0.755 | −0.007 | 104 |
| GrabCut 경계 다듬기 | 경계 정확도 | 0.747 | −0.015 | 111 (장당 약 100ms) |

**하이브리드를 넘는 시도는 없었습니다.**
- CLAHE는 병변뿐 아니라 피부 결·털·그림자의 대비도 함께 키워 Otsu가 더 헷갈렸습니다.
- 기준값·모폴로지 조정은 사진마다 맞는 값이 달라, 일부는 좋아지고 일부는 나빠져 평균이 제자리였습니다.
- 남은 실패는 대부분 **병변과 피부의 색·밝기 차이 자체가 작은 사진**으로, 사람이 정한 규칙(어두움·색·위치·크기)만으로는
  구분할 정보가 부족합니다. 이것을 고전 기법의 한계로 보고, 같은 사진에서 딥러닝이 해결하는지 비교할 예정입니다.
- 검증셋으로 시도를 계속 늘리면 검증셋에만 맞는 과적합 위험이 있어 여기서 멈췄습니다.

---

## [5] 실행 방법

```bash
cd classical
pip install -r requirements.txt

# 1) 파라미터 탐색 (검증셋만 사용). 순서대로: otsu → kmeans → hybrid
python classical_seg.py tune --data /데이터/ISIC2018_preprocessed_256 --out results/classical
python classical_seg.py tune --data /데이터/ISIC2018_preprocessed_256 --out results/classical --method kmeans
python classical_seg.py tune --data /데이터/ISIC2018_preprocessed_256 --out results/classical --method hybrid
#    hybrid는 앞의 best_params.json, best_params_kmeans.json을 읽어 전환 기준만 고릅니다.
#    (선택) --improve 를 주면 Otsu 탐색에 component=center를 포함합니다.

# 2) 실패 분석 그림 (검증셋만 사용)
python visualize_failures.py --data /데이터/ISIC2018_preprocessed_256 \
    --params results/classical/best_params_hybrid.json --out results/failures_hybrid

# 3) 네 버전 비교 그림 (검증셋)
python compare_methods.py --data /데이터/ISIC2018_preprocessed_256 \
    --params-dir results/classical --out results/compare

# 4) 추가 개선 시도 표 (검증셋)
python ablation.py --data /데이터/ISIC2018_preprocessed_256 \
    --params results/classical/best_params_hybrid.json --out results/classical

# 5) (개인 확인용) 이 폴더의 eval로 점수 보기
python classical_seg.py eval --data /데이터/ISIC2018_preprocessed_256 --split val \
    --params params/best_params_hybrid.json --out results/classical
```

Windows에서는 줄 끝의 `\` 없이 한 줄로 쓰고, 경로는 `C:\data\ISIC2018_preprocessed_256`처럼 바꿉니다.

### 팀 공통 평가에 넣기 (`main` 브랜치의 `evaluation/`)

최종 비교표·처리 시간·비교 그림은 팀 공통 평가 코드로 만듭니다. `evaluation/benchmark.py`가 이 폴더의
`classical_seg.py`를 직접 불러 `segment()`를 실행하고, 같은 조건(CPU 스레드 1, 준비 실행 10회, 이미지별 3회 평균)으로
시간을 재면서 예측 마스크(`{image_id}_pred.png`)도 저장합니다. 그래서 고전 기법은 **코드와 `params/` 파일만 있으면**
누구의 컴퓨터에서든 같은 예측을 다시 만들 수 있습니다.

```bash
cd evaluation
# 베이스라인(개선 전)과 하이브리드(개선 후)를 각각 실행. 검증셋에서 먼저 확인하고, 확정 후 --split test로 1회
python benchmark.py --data /데이터/ISIC2018_preprocessed_256 --split val --kind classical \
    --classical-module ../classical/classical_seg.py --params ../classical/params/best_params.json \
    --device cpu --output runs/classical_baseline_val
python benchmark.py --data /데이터/ISIC2018_preprocessed_256 --split val --kind classical \
    --classical-module ../classical/classical_seg.py --params ../classical/params/best_params_hybrid.json \
    --device cpu --output runs/classical_hybrid_val
```

- 공통 평가는 `params` 파일에 `DEFAULT`에 없는 키가 있으면 오류를 냅니다. 그래서 하이브리드용 키(`switch_area`, `otsu`, `kmeans`)를
  `DEFAULT`에 선언해 두었습니다.
- 위 두 명령의 결과로 공통 `compare_improvement.py`를 돌리면 개선 전·후(이미지별 변화, 해결된 실패, 새로 생긴 실패)를 같은 기준으로 비교할 수 있습니다.
- 공통 평가의 지표 정의(이미지별 IoU·Dice 평균, 둘 다 비면 1, IoU<0.65 실패, 표준편차 ddof=0)는 이 폴더의 `iou_dice()`와 같습니다.

### 결과 파일 (`results/`, 저장소에는 올리지 않음)

| 파일 | 내용 |
|---|---|
| `best_params.json` / `_kmeans.json` / `_hybrid.json` | 검증셋에서 고른 파라미터 (그 방법에 쓰는 값만 저장) |
| `best_params*_grid.csv` | 조합별 검증 점수 전체 |
| `{split}_{태그}_per_image.csv` | 이미지별 IoU, Dice, 처리 시간(ms) |
| `{split}_{태그}_summary.json` | 평균·표준편차, 평균 처리 시간, IoU<0.65 개수 |
| `pred_{split}_{태그}/` | 예측 마스크 PNG (`--save-masks`일 때, 파일명 `{image_id}_pred.png`). 예: `pred_test_best_params_hybrid/` |
| `failures*/` | `failure_table.csv`(원인 후보, 사람이 채울 `manual_cause` 열), `failure_summary.json`, `panels/`, `sheet_XX.png` |
| `compare/` | `improved.png`, `worsened.png`, `still_fail.png`, `success.png`, `pipeline_*.png`, `compare_val.csv` |
| `ablation_val.csv` / `.md` | 추가 시도 결과표 |

### 평가와 처리 시간
- IoU = |P∩G| / |P∪G|, Dice = 2|P∩G| / (|P|+|G|). 256×256 해상도에서 계산합니다.
- 처리 시간은 사진을 읽은 뒤 `segment()`가 마스크를 낼 때까지만 잽니다 (파일 읽기 제외, CPU).
  PC마다 다르므로 딥러닝 모델과 같은 컴퓨터에서 다시 재서 비교합니다.

---

## [6] 테스트셋 결과 (1회 평가)

검증셋에서 확정한 `params/best_params.json`(개선 전)과 `params/best_params_hybrid.json`(개선 후)으로 테스트셋 300장을 **한 번만** 평가했습니다.
테스트 결과를 보고 다시 조정하지 않았습니다.

| 방법 | test Dice (평균 ± 표준편차) | test IoU (평균 ± 표준편차) | 실패 (IoU<0.65) | ms/장 |
|---|---|---|---|---|
| ② 베이스라인 (개선 전) | 0.693 ± 0.333 | 0.611 ± 0.323 | 119 / 300 | 1.8 |
| ④ 하이브리드 (개선 후) | **0.771 ± 0.241** | **0.677 ± 0.253** | **104 / 300** | 4.6 |
| 변화 | **+0.079** | **+0.066** | **−15장** | +2.9 |

검증셋과 비교하면:

| 방법 | val Dice | test Dice | 차이 |
|---|---|---|---|
| ② 베이스라인 | 0.723 | 0.693 | −0.030 |
| ④ 하이브리드 | 0.762 | 0.771 | +0.009 |

- **개선이 처음 보는 데이터에서도 유지됐습니다.** 개선 폭은 val(+0.039)보다 test(+0.079)에서 더 컸습니다.
  하이브리드의 test 점수가 val과 비슷해, 검증셋에만 맞춘 과적합은 아닌 것으로 보입니다.
- 베이스라인이 test에서 조금 낮은 것은 파라미터를 val에서 골랐기 때문에 생기는 일반적인 차이입니다.
- **표준편차가 0.333 → 0.241로 줄었습니다.** 스티커·테두리를 잡아 IoU가 0에 가깝게 나오던 사진이 줄어 결과가 더 안정적이 됐다는 뜻입니다.
- **val과 test 점수 차이는 우연 범위입니다.** 부트스트랩(300장을 다시 뽑기 1만 번) 95% 신뢰구간:

| | 베이스라인 Dice | 하이브리드 Dice | 개선 폭 (같은 사진끼리) |
|---|---|---|---|
| val | 0.723 [0.687, 0.759] | 0.762 [0.732, 0.792] | +0.039 [+0.014, +0.066] |
| test | 0.693 [0.654, 0.730] | 0.771 [0.743, 0.798] | +0.079 [+0.050, +0.109] |

  val과 test 구간이 겹치므로 0.723과 0.693의 차이는 어떤 300장이 뽑혔느냐에 따른 차이 범위이고,
  개선 폭은 두 데이터셋 모두 0보다 커서 우연이 아닙니다. 고전 기법은 무작위성이 없어(K-means도 시드 고정) 여러 번 평가해도 같은 숫자가 나옵니다.
  test에서 하이브리드로 좋아진 사진 53장, 나빠진 사진 28장, 거의 같은 사진 219장(Dice 차이 0.01 기준)입니다.
- 처리 시간은 K-means가 필요한 사진에서만 추가로 돌아 1.8ms → 4.6ms로 늘었지만, 여전히 장당 5ms 안쪽입니다.
  이 시간은 `classical_seg.py eval`로 팀원 PC에서 잰 값입니다. 딥러닝과 비교할 최종 시간은 팀 공통 `evaluation/benchmark.py`로
  같은 컴퓨터·같은 조건에서 다시 잽니다.

---

## 발표용 그림 (`figures/`)

`figures/charts/`에 그래프 8장이 있습니다. 조건 설명이 들어간 사례 그림 7장과 같은 사진 전후 비교 4장은
**ISIC 원본 사진이 들어가 있어 저장소에 올리지 않고**, 아래 코드로 각자 만듭니다 (`classical/results/figures/`에 저장).
어떤 사진으로 어떤 그림을 만들었는지는 `figures/README.md`에 기록해 두었습니다.

```bash
cd classical/figures
pip install matplotlib
python collect.py --data /데이터/ISIC2018_preprocessed_256         # 숫자 계산·캐시 (약 5분)
python make_charts.py --data /데이터/ISIC2018_preprocessed_256     # 그래프
python make_cases.py --data /데이터/ISIC2018_preprocessed_256      # 사례 그림
python make_before_after.py --data /데이터/ISIC2018_preprocessed_256   # 전후 비교
```

## 알아 둘 점
- **정답 마스크 품질:** ISIC 2018 Task 1을 사용한 선행 연구(arXiv:1807.06466)에서 정답 품질 문제로 제외한 4장 중
  2장이 우리 분할에 있습니다: `ISIC_0015251`(val), `ISIC_0015013`(test). 이 사진의 낮은 점수는 정답 문제일 수 있습니다.
- **병변 종류:** Task 1 데이터에는 진단명(흑색종, 모반 등)이 없어 병변 종류별 성능은 분석하지 않았습니다.
- OpenCV는 이미지를 BGR 순서로 읽습니다. 코드의 `blue` 채널은 `bgr[:, :, 0]`입니다.

## 다음에 할 일
- [ ] 팀 공통 평가(`evaluation/benchmark.py`)로 val에서 베이스라인·하이브리드 실행해 이 README 수치와 같은지 확인
- [x] 테스트셋 1회 평가 (베이스라인, 하이브리드) 후 [6] 표 채우기
- [ ] 공통 `annotation_template.csv`(털·저대비·그림자·작은 병변)를 그림을 보고 채우기. `failure_table.csv`의 자동 원인 후보를 참고
- [ ] U-Net, DeepLabv3+ 결과와 한 표로 합치고, 비교 그림(원본/정답/고전/U-Net/DeepLabv3+)에 고전 기법 예측 넣기

## 생성형 AI 사용 기록
Claude를 고전 기법 코드 작성, 실험 설계, 실패 분석 도구 작성, README 정리에 사용했습니다.
모든 수치는 위 실행 방법의 명령으로 직접 재현할 수 있습니다.
