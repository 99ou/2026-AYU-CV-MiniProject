"""그림 스크립트 공통: 경로 인자, 한글 폰트, 이미지·마스크 불러오기, 경계선 그리기."""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CLASSICAL = HERE.parent
sys.path.insert(0, str(CLASSICAL))

GT_C, PR_C = (0, 200, 0), (255, 40, 40)      # RGB: 정답 초록, 예측 빨강
TXT, TXT2 = "#191919", "#555555"
COLOR = dict(default="#b3b3b3", baseline="#257de0", kmeans="#00b894", hybrid="#f47230")
NAME = dict(default="① 기본값", baseline="② 베이스라인", kmeans="③ K-means", hybrid="④ 하이브리드")


def parse_args(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--data", required=True, help="ISIC2018_preprocessed_256 폴더")
    p.add_argument("--params-dir", default=str(CLASSICAL / "params"))
    p.add_argument("--work", default=str(CLASSICAL / "results" / "figures"), help="캐시와 그림을 저장할 폴더")
    a = p.parse_args()
    a.data, a.params_dir, a.work = Path(a.data), Path(a.params_dir), Path(a.work)
    a.work.mkdir(parents=True, exist_ok=True)
    return a


def setup_matplotlib():
    """한글 폰트: Windows 맑은 고딕 → macOS 애플고딕 → Noto Sans CJK → 나눔고딕 순서로 있는 것을 사용."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if any(k in f for k in ("malgun", "AppleGothic", "NotoSansCJK", "NanumGothic")):
            try:
                fm.fontManager.addfont(f)
            except Exception:
                pass
    names = {f.name for f in fm.fontManager.ttflist}
    font = next((n for n in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic") if n in names), None)
    if font is None:
        print("경고: 한글 폰트를 찾지 못해 글자가 네모로 보일 수 있습니다.")
    plt.rcParams.update({
        "font.family": font or "sans-serif", "font.size": 12, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TXT, "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })
    return plt


def load(data, split, image_id):
    """BGR 이미지와 0/255 정답 마스크."""
    bgr = cv2.imread(str(Path(data) / split / "images" / f"{image_id}.png"), cv2.IMREAD_COLOR)
    gt = cv2.imread(str(Path(data) / split / "masks" / f"{image_id}_segmentation.png"), cv2.IMREAD_GRAYSCALE)
    return bgr, np.where(gt > 127, 255, 0).astype(np.uint8)


def unpack(rec, method):
    return (np.unpackbits(rec[method]["mask"])[:256 * 256].reshape(256, 256) * 255).astype(np.uint8)


def draw(rgb, mask, color, width=2):
    out = rgb.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, width)
    return out


def load_cache(work, name):
    path = Path(work) / name
    if not path.exists():
        raise SystemExit(f"{path} 가 없습니다. 먼저 collect.py 를 실행하세요.")
    return pickle.load(open(path, "rb"))
