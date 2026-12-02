"""Describe BCE or BCE+Dice DeepLabv3+ validation errors; never train or read test images."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evaluation"))
from core import binary, cohort_hash, data_hash, inside, load_rows, mask_file, scores, write_csv

SMALL_FRACTION = 0.05
FAILURE_IOU = 0.65


def experiment_metadata(loss):
    """Use checkpoint provenance, not a user-supplied label, to identify the run."""
    if loss == "bce":
        return "baseline", "baseline_validation_failure_analysis", False
    if loss == "bce_dice":
        return "BCE+Dice", "improved_validation_failure_analysis", True
    raise ValueError("Expected checkpoint loss 'bce' or 'bce_dice'.")


def describe(prediction, target):
    """Area direction is not a claim that one mask spatially contains the other."""
    pred, truth = binary(prediction), binary(target)
    result = scores(pred, truth)
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    tn = int(np.count_nonzero(~pred & ~truth))
    pa, ga = result["pred_area"], result["target_area"]
    if tp + fp + fn + tn != truth.size or pa - ga != fp - fn:
        raise RuntimeError("Pixel counts violate mask area identities.")
    result.update(tp=tp, fp=fp, fn=fn, tn=tn,
                  target_fraction=ga / truth.size,
                  prediction_to_target_area=pa / ga if ga else None,
                  fp_over_gt=fp / ga if ga else None, fn_over_gt=fn / ga if ga else None,
                  area_direction="under" if pa < ga else "over" if pa > ga else "equal",
                  precision=tp / pa if pa else None, recall=tp / ga if ga else None,
                  small_lesion=int(ga / truth.size < SMALL_FRACTION),
                  target_touches_border=int(any((truth[0].any(), truth[-1].any(),
                                                 truth[:, 0].any(), truth[:, -1].any()))))
    return result


def aggregate(records):
    if not records:
        return {"n": 0, "failure_count": 0, "failure_rate": None,
                "iou_mean": None, "iou_std": None, "dice_mean": None, "dice_std": None}
    result = {"n": len(records), "failure_count": sum(r["failed"] for r in records),
              "failure_rate": float(np.mean([r["failed"] for r in records]))}
    for key in ("iou", "dice"):
        values = [r[key] for r in records]
        result.update({key + "_mean": float(np.mean(values)), key + "_std": float(np.std(values))})
    return result


def select_cases(failures):
    selected = failures[:3]
    for predicate in (lambda r: r["area_direction"] == "under",
                      lambda r: r["area_direction"] == "over", lambda r: r["small_lesion"]):
        candidate = next((r for r in failures if predicate(r) and r not in selected), None)
        if candidate is not None:
            selected.append(candidate)
    for row in failures:
        if len(selected) >= 6:
            break
        if row not in selected:
            selected.append(row)
    return selected[:6]


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def mask_image(mask):
    return Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")


def error_image(pred, target):
    colors = np.zeros((*target.shape, 3), dtype=np.uint8)
    colors[pred & target] = (40, 160, 80)
    colors[pred & ~target] = (180, 60, 200)
    colors[~pred & target] = (245, 150, 35)
    return Image.fromarray(colors)


def case_panel(row, images, *, errors=False):
    rgb, truth, pred = images[row["image_id"]]
    width = 1024 if errors else 768
    canvas = Image.new("RGB", (width, 354 if errors else 320), "white")
    draw = ImageDraw.Draw(canvas)
    ratio = row["prediction_to_target_area"]
    ratio_text = "N/A" if ratio is None else f"{ratio:.3f}"
    draw.text((8, 5), f'{row["image_id"]} | IoU {row["iou"]:.3f} | Dice {row["dice"]:.3f}'
              f' | pred/GT {ratio_text}', font=font(16), fill="black")
    tiles = [("Original", Image.fromarray(rgb)), ("Ground truth", mask_image(truth)),
             ("DeepLabv3+ prediction", mask_image(pred))]
    if errors:
        tiles.append(("Pixel error map", error_image(pred, truth)))
    for index, (label, tile) in enumerate(tiles):
        draw.text((index * 256 + 8, 30), label, font=font(15), fill="black")
        canvas.paste(tile, (index * 256, 56))
    if errors:
        legend = [("TP: correct lesion", (40, 160, 80)), ("FP: extra lesion", (180, 60, 200)),
                  ("FN: missed lesion", (245, 150, 35)), ("TN: background", (0, 0, 0))]
        for i, (label, color) in enumerate(legend):
            x = i * 256 + 8
            draw.rectangle((x, 324, x + 14, 338), fill=color)
            draw.text((x + 21, 321), label, font=font(14), fill="black")
    return canvas


def save_figures(out, failures, records, images, *, experiment="baseline"):
    figures = out / "figures"
    figures.mkdir()
    sheets = []
    for start in range(0, len(failures), 10):
        page = failures[start:start + 10]
        canvas = Image.new("RGB", (1536, 48 + 320 * ((len(page) + 1) // 2)), "#ededed")
        ImageDraw.Draw(canvas).text((8, 10),
            f'VALIDATION failures {start + 1}-{start + len(page)} / {len(failures)} | IoU < 0.65 | ascending IoU',
            font=font(21), fill="black")
        for index, row in enumerate(page):
            canvas.paste(case_panel(row, images), ((index % 2) * 768, 48 + (index // 2) * 320))
        name = f"failure_contact_{start // 10 + 1:02d}.png"
        canvas.save(figures / name)
        sheets.append(f"figures/{name}")
    selected = select_cases(failures)
    for row in selected:
        case_panel(row, images, errors=True).save(figures / f'failure_{row["image_id"]}.png')
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for failed, color, label in ((0, "#2376ab", "IoU >= 0.65"), (1, "#ce493e", "IoU < 0.65")):
        subset = [r for r in records if r["failed"] == failed]
        ax.scatter([100 * r["target_fraction"] for r in subset], [r["iou"] for r in subset],
                   s=22, alpha=0.7, color=color, label=f"{label} (n={len(subset)})")
    ax.axhline(FAILURE_IOU, color="gray", linestyle="--", linewidth=1)
    ax.axvline(SMALL_FRACTION * 100, color="gray", linestyle=":", linewidth=1)
    ax.set(xlabel="Ground-truth lesion area (% of image)", ylabel="Per-image IoU", ylim=(-0.03, 1.03),
           title=f"DeepLabv3+ {experiment} | validation {len(records)} images")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(figures / "lesion_size_vs_iou.png", dpi=160)
    plt.close(fig)
    return sheets, [r["image_id"] for r in selected]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-output", type=Path)
    args = parser.parse_args(argv)
    data, out = args.data.resolve(), args.output.resolve()
    paths = [out] + ([args.predictions_output.resolve()] if args.predictions_output else [])
    for path in paths:
        if path.exists() or path == data or path.is_relative_to(data):
            parser.error("Outputs must be new directories outside the dataset.")
    if len(paths) == 2 and (paths[0].is_relative_to(paths[1]) or paths[1].is_relative_to(paths[0])):
        parser.error("Analysis and prediction outputs must be separate directories.")
    import torch
    from benchmark import SMPPredictor
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; choose --device cpu explicitly if appropriate.")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("architecture") != "deeplabv3plus" or not isinstance(state.get("epoch"), int):
        parser.error("Expected a DeepLabv3+ checkpoint with architecture and epoch metadata.")
    metadata = {k: state.get(k) for k in ("epoch", "loss", "val_dice", "val_iou", "val_failure_count")}
    experiment, purpose, improved = experiment_metadata(metadata["loss"])
    del state
    rows = load_rows(data, "val")
    digest = data_hash(data, rows)
    predictor = SMPPredictor("deeplabv3plus", args.checkpoint, args.device)
    records, images = [], {}
    for index, row in enumerate(rows, 1):
        with Image.open(inside(data, row["image_path"])) as im:
            rgb = np.asarray(im.convert("RGB")).copy()
        target = mask_file(inside(data, row["mask_path"]))
        pred = binary(predictor.predict(rgb))
        records.append({"image_id": row["image_id"], "split": "val", **describe(pred, target)})
        images[row["image_id"]] = (rgb, target, pred)
        if index % 100 == 0:
            print(f"Validation inference: {index}/{len(rows)}", flush=True)
    failures = sorted((r for r in records if r["failed"]), key=lambda r: (r["iou"], r["image_id"]))
    overall = aggregate(records)
    matrix = [[sum(r[k] for r in records) for k in ("tn", "fp")],
              [sum(r[k] for r in records) for k in ("fn", "tp")]]
    if sum(map(sum, matrix)) != 300 * 256 * 256:
        raise RuntimeError("Unexpected number of validation pixels.")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "per_image.csv", records)
    write_csv(out / "failures.csv", failures, fields=list(records[0]))
    if args.predictions_output:
        paths[1].mkdir(parents=True, exist_ok=False)
        for key, (_, _, pred) in images.items():
            Image.fromarray(pred.astype(np.uint8) * 255).save(paths[1] / f"{key}_pred.png")
    sheets, cases = save_figures(out, failures, records, images, experiment=experiment)
    measured = {"val_dice": overall["dice_mean"], "val_iou": overall["iou_mean"],
                "val_failure_count": overall["failure_count"]}
    report = {
        "purpose": purpose, "split": "val", "n": len(records),
        "checkpoint": {"filename": args.checkpoint.name, **metadata, **predictor.signature},
        "data_hash": digest, "cohort_hash": cohort_hash(rows),
        "protocol": {"image_size": [256, 256], "threshold": 0.5, "operator": ">=",
                     "failure_iou_below": FAILURE_IOU, "small_lesion_target_fraction_below": SMALL_FRACTION,
                     "device": args.device, "batch_size": 1, "std_ddof": 0,
                     "aggregation": "unweighted mean of per-image IoU/Dice",
                     "area_direction": "prediction area <, >, or = target area; not spatial containment",
                     "undefined_precision_recall_area_ratio": "null; empty CSV cell"},
        "overall": overall, "failure_subset": aggregate(failures),
        "failure_area_directions": {k: Counter(r["area_direction"] for r in failures)[k]
                                    for k in ("under", "over", "equal")},
        "size_groups": {"small_lt_5_percent": aggregate([r for r in records if r["small_lesion"]]),
                        "other_ge_5_percent": aggregate([r for r in records if not r["small_lesion"]])},
        "target_border_groups": {"touches": aggregate([r for r in records if r["target_touches_border"]]),
                                 "does_not_touch": aggregate([r for r in records if not r["target_touches_border"]])},
        "pixel_confusion_counts_gt_rows_prediction_columns": matrix,
        "difference_from_checkpoint_record": {k: measured[k] - metadata[k] for k in measured
                                              if metadata[k] is not None},
        "representative_cases": cases, "contact_sheets": sheets,
        "selection_rule": "Lowest 3 IoU failures, then lowest-IoU unused under-area, over-area and small-lesion failures; fill to six by IoU. Ties use image ID.",
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__},
        "source_sha256": {str(p.relative_to(REPO)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__).resolve(), REPO / "evaluation/core.py", REPO / "evaluation/benchmark.py")},
        "training_executed": False, "test_evaluated": False, "improvement_applied": improved,
        "interpretation_limits": ["Associations and observed error patterns do not establish causes.",
                                  "No automatic hair, contrast, shadow, or clinical labels were assigned.",
                                  "Selected examples are illustrative, not a prevalence estimate.",
                                  "CPU/GPU timing and other-method comparison are not measured here."]}
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                      encoding="utf-8", newline="\n")
    print(json.dumps({"overall": overall, "failure_area_directions": report["failure_area_directions"],
                      "size_groups": report["size_groups"], "representative_cases": cases}, indent=2), flush=True)


if __name__ == "__main__":
    main()
