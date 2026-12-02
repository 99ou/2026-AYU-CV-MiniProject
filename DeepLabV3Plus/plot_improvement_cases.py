"""Draw paired validation cases from verified saved masks; no model execution."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_failures import REPO, describe, error_image, font, mask_image
from compare_validation import load_analysis
from core import cohort_hash, data_hash, index_predictions, inside, load_rows, mask_file, write_csv


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel(key, image, target, before, after, a, b, epochs):
    canvas = Image.new("RGB", (1536, 344), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((9, 4), f"{key} | IoU {a['iou']:.4f} -> {b['iou']:.4f} "
              f"(delta {b['iou']-a['iou']:+.4f}) | GT area {100*a['target_fraction']:.2f}%",
              font=font(19), fill="#172332")
    labels = ("Original RGB", "Ground truth", f"BCE (epoch {epochs[0]})", f"BCE+Dice (epoch {epochs[1]})",
              "BCE pixel errors", "BCE+Dice pixel errors")
    tiles = (image, mask_image(target), mask_image(before), mask_image(after),
             error_image(before, target), error_image(after, target))
    for i, (label, tile) in enumerate(zip(labels, tiles)):
        draw.text((i*256+9, 33), label, font=font(17), fill="#172332")
        canvas.paste(tile, (i*256, 58))
    draw.text((2*256+9, 318), f"FP {a['fp']:,} | FN {a['fn']:,}", font=font(16), fill="#172332")
    draw.text((3*256+9, 318), f"FP {b['fp']:,} | FN {b['fn']:,}", font=font(16), fill="#172332")
    return canvas


def montage(path, title, keys, images, targets, predictions, before, after, epochs):
    canvas = Image.new("RGB", (1536, 80 + len(keys)*344), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), title, font=font(22), fill="#172332")
    for i, key in enumerate(keys):
        canvas.paste(panel(key, images[key], targets[key], predictions[0][key], predictions[1][key],
                           before[key], after[key], epochs), (0, 42+i*344))
    footer = 47 + len(keys)*344
    legend = (("TP: correct lesion", (40,160,80)), ("FP: extra lesion", (180,60,200)),
              ("FN: missed lesion", (245,150,35)), ("TN: background", (0,0,0)))
    for i, (label, color) in enumerate(legend):
        x = 10+i*300
        draw.rectangle((x, footer, x+16, footer+16), fill=color)
        draw.text((x+24, footer-2), label, font=font(17), fill="#172332")
    canvas.save(path, optimize=True)


def build(data, before_dir, after_dir, comparison_dir, before_predictions, after_predictions):
    a, ar, _ = load_analysis(before_dir, "bce")
    b, br, _ = load_analysis(after_dir, "bce_dice")
    comparison_dir = Path(comparison_dir)
    comparison = json.loads((comparison_dir / "comparison.json").read_text(encoding="utf-8"))
    if a["protocol"] != b["protocol"] or ar.keys() != br.keys():
        raise ValueError("Different analysis protocols or image IDs")
    for key in ("cohort_hash", "data_hash"):
        if a[key] != b[key] or a[key] != comparison[key]:
            raise ValueError(f"Different {key}")
    for label, directory in (("before", before_dir), ("after", after_dir)):
        for name in ("summary.json", "per_image.csv"):
            if sha256(Path(directory)/name) != comparison["source_files_sha256"][label][name]:
                raise ValueError(f"Comparison refers to a different {label} analysis")
    for name in ("evaluation/core.py", "evaluation/benchmark.py"):
        if a["source_sha256"][name] != b["source_sha256"][name] or sha256(REPO/name) != a["source_sha256"][name]:
            raise ValueError(f"Evaluator source changed: {name}")
    rows = load_rows(data, "val")
    if cohort_hash(rows) != a["cohort_hash"] or data_hash(data, rows) != a["data_hash"]:
        raise ValueError("Current prepared validation images differ from the analyzed data")
    indexed = [index_predictions(folder, ar.keys()) for folder in (before_predictions, after_predictions)]
    images, targets, predictions = {}, {}, [{}, {}]
    prediction_hashes = [{}, {}]
    for row in rows:
        key = row["image_id"]
        target = mask_file(inside(data, row["mask_path"]))
        targets[key] = target
        with Image.open(inside(data, row["image_path"])) as image:
            images[key] = image.convert("RGB").copy()
        for i, records in enumerate((ar, br)):
            prediction = mask_file(indexed[i][key])
            measured = describe(prediction, target)
            for name in ("tp", "fp", "fn", "tn", "target_area", "pred_area", "iou", "dice", "failed"):
                if measured[name] != records[key][name]:
                    raise ValueError(f"Cached mask disagrees with analysis: {key}, {name}")
            predictions[i][key] = prediction
            prediction_hashes[i][key] = sha256(indexed[i][key])
    resolved = sorted((k for k in ar if ar[k]["failed"] and not br[k]["failed"]),
                      key=lambda k: (-(br[k]["iou"]-ar[k]["iou"]), k))
    new = sorted((k for k in ar if not ar[k]["failed"] and br[k]["failed"]),
                 key=lambda k: (br[k]["iou"]-ar[k]["iou"], k))
    persistent = sorted((k for k in ar if ar[k]["failed"] and br[k]["failed"]),
                        key=lambda k: (br[k]["iou"], k))
    groups = {"resolved": resolved[:3], "new": new[:3], "persistent": persistent[:3],
              "prior_baseline_cases": a["representative_cases"]}
    if min(len(groups[k]) for k in ("resolved", "new", "persistent")) < 3:
        raise ValueError("This publication expects three available cases per transition group")
    figures = comparison_dir / "figures"
    if figures.exists() or (comparison_dir / "case_selection.json").exists():
        raise FileExistsError("Case figures already exist; choose a new comparison output")
    figures.mkdir()
    specs = {
        "resolved": ("resolved_cases.png", f"Resolved failures: {len(resolved)} total | top 3 IoU gains | failure: IoU < 0.65"),
        "new": ("new_failures.png", f"New failures: {len(new)} total | top 3 IoU drops | failure: IoU < 0.65"),
        "persistent": ("persistent_failures.png", f"Persistent failures: {len(persistent)} total | lowest 3 improved IoUs | failure: IoU < 0.65"),
        "prior_baseline_cases": ("prior_cases.png", "Follow-up: the same six cases selected in the original baseline failure analysis"),
    }
    selected = []
    for group, keys in groups.items():
        filename, title = specs[group]
        montage(figures/filename, title, keys, images, targets, predictions, ar, br,
                (a["checkpoint"]["epoch"], b["checkpoint"]["epoch"]))
        for key in keys:
            x, y = ar[key], br[key]
            row = {"group": group, "image_id": key, "figure": "figures/"+filename,
                   "target_area": x["target_area"], "target_fraction": x["target_fraction"]}
            for name in ("iou", "dice", "failed", "pred_area", "tp", "fp", "fn", "prediction_to_target_area"):
                row[name+"_before"], row[name+"_after"] = x[name], y[name]
            row["iou_delta"] = y["iou"]-x["iou"]
            selected.append(row)
    report = {
        "purpose": "verified_cached_prediction_case_figures", "split": "val", "n_verified": len(rows),
        "data_hash": a["data_hash"], "cohort_hash": a["cohort_hash"], "protocol": a["protocol"],
        "checkpoint_before": a["checkpoint"], "checkpoint_after": b["checkpoint"],
        "selection_rules": {"resolved": "Top 3 IoU increases among resolved failures; ID breaks ties",
                            "new": "Top 3 IoU decreases among new failures; ID breaks ties",
                            "persistent": "Lowest 3 improved IoUs among persistent failures; ID breaks ties",
                            "prior_baseline_cases": "Keep the original six baseline representative IDs and order"},
        "transition_totals": {"resolved": len(resolved), "new": len(new), "persistent": len(persistent)},
        "groups": groups, "cases": selected,
        "cached_prediction_file_sha256": {"before": prediction_hashes[0], "after": prediction_hashes[1]},
        "source_sha256": {"DeepLabV3Plus/plot_improvement_cases.py": sha256(Path(__file__)),
                          "DeepLabV3Plus/analyze_failures.py": sha256(REPO/"DeepLabV3Plus/analyze_failures.py"),
                          "comparison.json": sha256(comparison_dir/"comparison.json")},
        "note": "Selected cases illustrate observed mask errors, not failure-cause prevalence. No inference, training or test evaluation performed by this script.",
    }
    (comparison_dir/"case_selection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(comparison_dir/"case_selection.csv", selected)
    print(json.dumps({"groups": groups, "transition_totals": report["transition_totals"],
                      "total_figure_bytes": sum(p.stat().st_size for p in figures.glob("*.png"))}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO/"datasets/ISIC2018_preprocessed_256")
    parser.add_argument("--before", type=Path, default=REPO/"DeepLabV3Plus/experiments/baseline_failure_analysis")
    parser.add_argument("--after", type=Path, default=REPO/"DeepLabV3Plus/experiments/improved_failure_analysis")
    parser.add_argument("--comparison", type=Path, default=REPO/"DeepLabV3Plus/experiments/improvement_comparison")
    parser.add_argument("--before-predictions", type=Path, default=REPO/"DeepLabV3Plus/runs/deeplabv3plus_bce/validation_predictions_analysis")
    parser.add_argument("--after-predictions", type=Path, default=REPO/"DeepLabV3Plus/runs/deeplabv3plus_bce_dice/validation_predictions_analysis")
    args = parser.parse_args()
    build(args.data, args.before, args.after, args.comparison, args.before_predictions, args.after_predictions)


if __name__ == "__main__":
    main()
