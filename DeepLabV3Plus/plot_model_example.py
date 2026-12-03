"""Plot one validation image from the two trained models; never train or use test data.

The paired report and cached binary predictions must match the supplied checkpoints.
Only the two foreground probability maps are recomputed. Use --output for a new
report directory, or --overwrite to intentionally regenerate the published figure.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
import torch

from analyze_failures import describe
from benchmark import MEAN, STD
from core import inside, load_rows, mask_file, read_csv
from model import build_model

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
COMPARISON = HERE / "experiments" / "improvement_comparison"
LAYOUT_COMMIT = "e491c3d67dac3de57671c487555cca855661640e"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def infer(checkpoint, expected, rgb, device):
    digest = sha(checkpoint)
    if digest != expected["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the paired validation report.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if any(state.get(key) != expected[key] for key in ("architecture", "epoch", "loss")):
        raise ValueError("Checkpoint architecture/epoch/loss metadata mismatch.")
    model = build_model(pretrained=False)
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(device).eval()
    x = np.ascontiguousarray(((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)[None].to(device))
        if tuple(logits.shape) != (1, 1, 256, 256):
            raise ValueError("Expected 1x1x256x256 model output.")
        probability = logits.sigmoid()[0, 0].cpu().numpy()
    if not np.isfinite(probability).all():
        raise ValueError("Non-finite model probability.")
    return probability


def verify(prediction, target, cached_path, paired, stage):
    if not np.array_equal(prediction, mask_file(cached_path)):
        raise ValueError(f"{stage}: prediction differs from the validated cached mask.")
    values = describe(prediction, target)
    if values["target_area"] != int(paired["target_area"]):
        raise ValueError("Ground-truth area differs from the paired report.")
    for key in ("iou", "dice", "failed", "pred_area", "tp", "fp", "fn"):
        if values[key] != float(paired[f"{key}_{stage}"]):
            raise ValueError(f"{stage}: {key} differs from the paired report.")
    return values


def draw(rgb, target, probabilities, reports, image_id, path):
    korean_font = next((name for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
                       if any(font.name == name for font in font_manager.fontManager.ttflist)), None)
    plt.rcParams["font.family"] = korean_font or "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    titles = (["원본 + 정답 윤곽(초록)", "병변 확률 지도 (모델 출력)", "예측 마스크 (확률 ≥ 0.5)"]
              if korean_font else ["Original + GT contour (green)", "Lesion probability (model output)",
                                   "Prediction mask (probability >= 0.5)"])
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for row, name, probability, report in zip(axes, ("BCE", "BCE+Dice"), probabilities, reports):
        prediction = probability >= .5
        row[0].imshow(rgb)
        if target.any() and not target.all():
            row[0].contour(target, levels=[.5], colors="lime", linewidths=1.5)
        row[0].set_title(titles[0])
        heatmap = row[1].imshow(probability, cmap="jet", vmin=0, vmax=1)
        row[1].set_title(titles[1])
        fig.colorbar(heatmap, ax=row[1], fraction=.046, pad=.02)
        row[2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
        row[2].set_title(titles[2])
        row[3].imshow(rgb)
        for mask, color in ((target, "lime"), (prediction, "red")):
            if mask.any() and not mask.all():
                row[3].contour(mask, levels=[.5], colors=color, linewidths=1.5)
        ratio = report["metrics"]["prediction_to_target_area"]
        ratio_text = "N/A" if ratio is None else f"{ratio:.2f}"
        score = report["metrics"]["iou"]
        row[3].set_title(f"IoU {score:.4f} | pred/GT {ratio_text}")
        for axis in row:
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(f"DeepLabv3+ {name}\n(epoch {report['checkpoint']['epoch']})", fontsize=13)
    title = (f"동일 사진 비교 ({image_id}, val) | 초록 = 정답, 빨강 = 예측, 면적비 = 예측 / 정답"
             if korean_font else f"Same validation image ({image_id}) | green = GT, red = prediction | ratio = pred/GT")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets" / "ISIC2018_preprocessed_256")
    parser.add_argument("--before", type=Path, default=HERE / "runs" / "deeplabv3plus_bce" / "best.pt")
    parser.add_argument("--after", type=Path, default=HERE / "runs" / "deeplabv3plus_bce_dice" / "best.pt")
    parser.add_argument("--before-predictions", type=Path)
    parser.add_argument("--after-predictions", type=Path)
    parser.add_argument("--paired", type=Path, default=COMPARISON / "paired_comparison.csv")
    parser.add_argument("--image-id", default="ISIC_0015958")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=COMPARISON)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu explicitly if appropriate.")
    figure = args.output / "figures" / f"example_{args.image_id}.png"
    metadata_path = args.output / f"example_{args.image_id}.json"
    if not args.overwrite and (figure.exists() or metadata_path.exists()):
        parser.error("Output already exists; choose another --output or specify --overwrite.")
    rows = load_rows(args.data, "val")
    row = next((r for r in rows if r["image_id"] == args.image_id), None)
    if row is None:
        parser.error("Image ID is not in the fixed validation set.")
    selected = [r for r in read_csv(args.paired) if r["image_id"] == args.image_id]
    if len(selected) != 1:
        parser.error("Expected exactly one matching image in the paired report.")
    paired = selected[0]
    comparison = read_json(args.paired.parent / "comparison.json")
    image_path, mask_path = [inside(args.data, row[k]) for k in ("image_path", "mask_path")]
    with Image.open(image_path) as image:
        if image.mode != "RGB" or image.size != (256, 256):
            parser.error("Use the prepared RGB 256x256 validation image.")
        rgb = np.asarray(image).copy()
    target = mask_file(mask_path)
    reports, probabilities = [], []
    for stage, checkpoint, cache in (("before", args.before, args.before_predictions),
                                      ("after", args.after, args.after_predictions)):
        expected = comparison[stage]["checkpoint"]
        probability = infer(checkpoint, expected, rgb, args.device)
        cache_path = (cache or checkpoint.parent / "validation_predictions_analysis") / f"{args.image_id}_pred.png"
        prediction = probability >= .5
        values = verify(prediction, target, cache_path, paired, stage)
        probabilities.append(probability)
        reports.append(dict(stage=stage, checkpoint=expected, metrics=values,
                            cached_mask_sha256=sha(cache_path),
                            predicted_binary_sha256=hashlib.sha256(prediction.tobytes()).hexdigest(),
                            probability_float32_sha256=hashlib.sha256(probability.tobytes()).hexdigest(),
                            cached_mask_exact_match=True, paired_metrics_exact_match=True))
    figure.parent.mkdir(parents=True, exist_ok=True)
    draw(rgb, target, probabilities, reports, args.image_id, figure)
    metadata = dict(purpose="matched_validation_example", image_id=args.image_id, split="val",
                    training_executed=False, test_evaluated=False, forward_passes=2, device=args.device,
                    threshold=.5, threshold_operator=">=", failure_iou_below=.65,
                    image_sha256=sha(image_path), target_mask_sha256=sha(mask_path),
                    paired_report_sha256=sha(args.paired), source_sha256=sha(Path(__file__)),
                    figure=f"figures/{figure.name}", figure_sha256=sha(figure),
                    layout_reference=f"https://github.com/99ou/2026-AYU-CV-MiniProject/blob/{LAYOUT_COMMIT}/plot_example.py",
                    selection="Same validation ID as the published U-Net example; not selected as a DeepLab failure.",
                    failure_transition=paired["failure_transition"], models=reports,
                    note="Sigmoid output is an uncalibrated model probability, not clinical confidence.")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {figure}; both masks and paired metrics match exactly.")


if __name__ == "__main__":
    main()
