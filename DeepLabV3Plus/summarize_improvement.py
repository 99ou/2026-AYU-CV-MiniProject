"""Publish measured validation results and a clearly attributed U-Net reference.

Reads completed runs/analyses only. Does not train, infer, or load test images.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import plot_curves

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EXPERIMENTS = HERE / "experiments"
UNET_COMMIT = "e491c3d67dac3de57671c487555cca855661640e"
UNET_URL = f"https://github.com/99ou/2026-AYU-CV-MiniProject/blob/{UNET_COMMIT}/U-Net"
UNET_LAYOUT_URL = f"https://github.com/99ou/2026-AYU-CV-MiniProject/blob/{UNET_COMMIT}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history(path):
    return [{key: float(row[key]) for key in ("epoch", "train_loss", "val_loss", "val_dice")}
            for row in read_csv(path)]


def learning_figure(histories, path, include_reference=False):
    """Use the U-Net three-panel layout and shared, unclipped model ranges."""
    names = ("DeepLabv3+", "U-Net (reported)") if include_reference else ("DeepLabv3+",)
    fig, axes = plt.subplots(len(names), 3, figsize=(16, 4.5 * len(names)), squeeze=False)
    colors = ("#1f77b4", "#ff7f0e")
    for row, architecture in enumerate(names):
        for column, loss in enumerate(("BCE", "BCE+Dice")):
            rows = histories[row][column]
            epochs = [r["epoch"] for r in rows]
            axes[row, column].plot(epochs, [r["train_loss"] for r in rows], label="train loss")
            axes[row, column].plot(epochs, [r["val_loss"] for r in rows], label="val loss")
            axes[row, column].set_title(f"{architecture} | {loss} loss")
            best = max(rows, key=lambda r: r["val_dice"])
            axes[row, 2].plot(epochs, [r["val_dice"] for r in rows], color=colors[column],
                              label=f"{loss} (best ep {int(best['epoch'])}: {best['val_dice']:.4f})")
            axes[row, 2].scatter([best["epoch"]], [best["val_dice"]], color=colors[column], s=24)
            axes[row, column].set_ylabel("loss")
        axes[row, 2].set_title(f"{architecture} | validation Dice")
        axes[row, 2].set_ylabel("val Dice")
    for column in range(3):
        if column < 2:
            values = [r[key] for model in histories for r in model[column]
                      for key in ("train_loss", "val_loss")]
        else:
            values = [r["val_dice"] for model in histories for run in model for r in run]
        low, high = min(values), max(values)
        padding = max((high - low) * .05, .001)
        for axis in axes[:, column]:
            axis.set_ylim(low - padding, high + padding)
    for axis in axes.flat:
        axis.set_xlabel("epoch")
        axis.grid(alpha=.25)
        axis.legend(fontsize=9)
    title = "DeepLabv3+ / U-Net" if include_reference else "DeepLabv3+"
    fig.suptitle(f"{title} learning curves (loss values are not comparable between BCE and BCE+Dice)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_figure(summaries, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    matrices = [np.asarray(s["pixel_confusion_counts_gt_rows_prediction_columns"]) for s in summaries]
    names = [f"DeepLabv3+ {loss} (epoch {report['checkpoint']['epoch']})"
             for loss, report in zip(("BCE", "BCE+Dice"), summaries)]
    for i, (name, counts) in enumerate(zip(names, matrices)):
        normalized = counts / counts.sum(axis=1, keepdims=True)
        for j, values in enumerate((counts, normalized)):
            maximum = max(m.max() for m in matrices) if j == 0 else 1
            axes[i, j].imshow(values, cmap="Blues", vmin=0, vmax=maximum)
            for y in range(2):
                for x in range(2):
                    label = f"{values[y,x]:,}" if j == 0 else f"{100*values[y,x]:.2f}%"
                    axes[i,j].text(x, y, label, ha="center", va="center",
                                   color="white" if values[y,x] > maximum*.5 else "black", fontsize=12)
            axes[i,j].set(xticks=[0,1], yticks=[0,1], xticklabels=["background", "lesion"],
                          yticklabels=["background", "lesion"], xlabel="Prediction", ylabel="Ground truth",
                          title=f"{name}\n{'pixel counts' if j == 0 else 'row normalized'}")
    fig.suptitle("DeepLabv3+ validation (300 images) pixel confusion matrices (not mean per-image scores)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    comparison_dir = EXPERIMENTS / "improvement_comparison"
    measured = read_json(comparison_dir / "comparison.json")
    analyses = [read_json(EXPERIMENTS / folder / "summary.json")
                for folder in ("baseline_failure_analysis", "improved_failure_analysis")]
    runs = [HERE / "runs" / name for name in ("deeplabv3plus_bce", "deeplabv3plus_bce_dice")]
    configs = [read_json(run / "config.json") for run in runs]
    environments = [read_json(run / "environment.json") for run in runs]
    for run, analysis in zip(runs, analyses):
        summary = read_json(run / "summary.json")
        assert summary["complete"] and summary["completed_epochs"] == summary["planned_epochs"] == 40
        assert summary["best_epoch"] == analysis["checkpoint"]["epoch"]
        assert sha(run / "best.pt") == analysis["checkpoint"]["checkpoint_sha256"]
        assert all(value == 0 for value in analysis["difference_from_checkpoint_record"].values())
    shared_keys = ("architecture", "model", "encoder_weights", "epochs", "batch_size", "lr", "seed", "workers",
                   "device", "optimizer", "precision", "trainable_encoder", "threshold", "threshold_operator",
                   "failure_iou_below", "model_selection", "manifest_sha256", "split_counts",
                   "total_parameters", "trainable_parameters")
    assert all(configs[0][k] == configs[1][k] for k in shared_keys)
    improved = EXPERIMENTS / "improved"
    improved.mkdir(exist_ok=True)
    # Publish portable line endings without changing any recorded CSV value.
    # The untouched raw training file remains in runs and its hash is recorded.
    write_csv(improved / "history.csv", read_csv(runs[1] / "history.csv"))
    shutil.copy2(runs[1] / "summary.json", improved / "summary.json")
    plot_curves(history(improved / "history.csv"), improved / "curves.png")
    reference = comparison_dir / "unet_reference"
    reference.mkdir(exist_ok=True)
    reference_files = {}
    for loss in ("bce", "bce_dice"):
        relative = f"U-Net/runs/unet_{loss}/history.csv"
        content = subprocess.check_output(["git", "show", f"{UNET_COMMIT}:{relative}"], cwd=REPO)
        path = reference / f"{loss}_history.csv"
        path.write_bytes(content)
        reference_files[relative] = {"sha256": sha(path), "url": f"{UNET_URL}/runs/unet_{loss}/history.csv"}
    readme_content = subprocess.check_output(["git", "show", f"{UNET_COMMIT}:U-Net/README.md"], cwd=REPO)
    reference_files["U-Net/README.md"] = {"sha256": hashlib.sha256(readme_content).hexdigest(), "url": f"{UNET_URL}/README.md"}
    unet = {
        "commit": UNET_COMMIT, "status": "teammate_reported_not_reproduced", "split": "val", "n": 300,
        "before": {"dice_mean": .8864, "iou_mean": .8161, "failure_count": 36, "under_failures": 22,
                   "over_failures": 14, "area_ratio_median": .966, "small_dice_mean": .839, "best_epoch": 40},
        "after": {"dice_mean": .8889, "iou_mean": .8184, "failure_count": 34, "under_failures": 15,
                  "over_failures": 19, "area_ratio_median": 1.009, "small_dice_mean": .850, "best_epoch": 24},
        "failures_resolved": 13, "new_failures": 11, "small_n": 58, "sources": reference_files,
        "limitations": ["Values retain README rounding; histories use five decimal places.",
                        "Improved weights and per-image evaluation records are not publicly available for reproduction.",
                        "Area ratio median population is not stated in U-Net README.",
                        "U-Net training uses >0.5; common evaluation uses >=0.5; actual evaluation artifacts are unavailable.",
                        "No same-host final test or timing comparison was run here."],
    }
    write_json(reference / "reference.json", unet)
    table = []
    for model, status in (("DeepLabv3+", "reproduced_validation"), ("U-Net", "teammate_reported")):
        for stage in ("before", "after"):
            if model == "DeepLabv3+":
                m = measured[stage]
                values = dict(dice=m["overall"]["dice_mean"], iou=m["overall"]["iou_mean"],
                              failures=m["overall"]["failure_count"], under=m["failure_area_directions"]["under"],
                              over=m["failure_area_directions"]["over"], median=m["prediction_to_target_area_median"],
                              small_dice=m["size_groups"]["small_lt_5_percent"]["dice_mean"], epoch=m["checkpoint"]["epoch"])
                source = "comparison.json"
            else:
                m = unet[stage]
                values = dict(dice=m["dice_mean"], iou=m["iou_mean"], failures=m["failure_count"],
                              under=m["under_failures"], over=m["over_failures"], median=m["area_ratio_median"],
                              small_dice=m["small_dice_mean"], epoch=m["best_epoch"])
                source = f"{UNET_URL}/README.md"
            table.append(dict(model=model, stage=stage, loss="bce" if stage == "before" else "bce_dice",
                              split="val", n=300, evidence=status, **values,
                              median_scope="all nonempty targets (300 images)" if model == "DeepLabv3+" else "not stated",
                              failures_resolved=(measured["failures_resolved"] if model == "DeepLabv3+" else 13) if stage == "after" else "",
                              new_failures=(measured["new_failures"] if model == "DeepLabv3+" else 11) if stage == "after" else "", source=source))
    write_csv(comparison_dir / "model_comparison.csv", table)
    paired = read_csv(comparison_dir / "paired_comparison.csv")
    groups = []
    for name, flag in (("all", None), ("small_lt_5_percent", "1"), ("other_ge_5_percent", "0")):
        subset = [row for row in paired if flag is None or row["small_lesion"] == flag]
        result = dict(group=name, n=len(subset),
                      improved_images=sum(float(r["iou_delta"]) > 0 for r in subset),
                      worsened_images=sum(float(r["iou_delta"]) < 0 for r in subset),
                      unchanged_images=sum(float(r["iou_delta"]) == 0 for r in subset),
                      failures_resolved=sum(r["failure_transition"] == "resolved" for r in subset),
                      new_failures=sum(r["failure_transition"] == "new" for r in subset),
                      persistent_failures=sum(r["failure_transition"] == "persistent" for r in subset))
        for metric in ("dice", "iou"):
            for stage in ("before", "after", "delta"):
                result[f"{metric}_{stage}"] = float(np.mean([float(r[f"{metric}_{stage}"]) for r in subset]))
            result[f"{metric}_contribution_to_overall_delta"] = result[f"{metric}_delta"] * len(subset) / len(paired)
        for metric in ("failed", "tp", "fp", "fn"):
            for stage in ("before", "after", "delta"):
                result[f"{metric}_{stage}"] = sum(int(r[f"{metric}_{stage}"]) for r in subset)
        groups.append(result)
    write_csv(comparison_dir / "group_comparison.csv", groups)
    pixel_summary = {}
    for stage, report in zip(("before", "after"), analyses):
        counts = report["pixel_confusion_counts_gt_rows_prediction_columns"]
        tn, fp, fn, tp = counts[0][0], counts[0][1], counts[1][0], counts[1][1]
        pixel_summary[stage] = dict(tn=tn, fp=fp, fn=fn, tp=tp,
                                   pooled_dice=2*tp/(2*tp+fp+fn), pooled_iou=tp/(tp+fp+fn),
                                   pixel_precision=tp/(tp+fp), pixel_recall=tp/(tp+fn))
    pixel_summary["note"] = "Pixel-pooled metrics are supplementary; primary IoU/Dice are unweighted per-image means."
    write_json(comparison_dir / "pixel_error_summary.json", pixel_summary)
    figures = comparison_dir / "figures"
    figures.mkdir(exist_ok=True)
    histories = [[history(run / "history.csv") for run in runs],
                 [history(reference / f"{loss}_history.csv") for loss in ("bce", "bce_dice")]]
    learning_figure(histories, figures / "learning_curves.png")
    learning_figure(histories, figures / "model_learning_comparison.png", include_reference=True)
    confusion_figure(analyses, figures / "confusion_matrix.png")
    provenance = {
        "purpose": "validation_improvement_reporting", "analysis_date": "2026-12-02",
        "presentation_updated": "2026-12-03",
        "figure_layout_reference": {
            "commit": UNET_COMMIT,
            "learning_and_confusion": f"{UNET_LAYOUT_URL}/plot_compare.py",
            "representative_example": f"{UNET_LAYOUT_URL}/plot_example.py",
            "learning_limits": "Union of both models' histories; no data clipped.",
            "confusion_limits": "Shared count range across stages; normalized range 0 to 100 percent.",
        },
        "training_executed_by_this_report": False, "test_evaluated": False,
        "shared_training_conditions": {key: configs[0][key] for key in shared_keys},
        "before": {"checkpoint": analyses[0]["checkpoint"]}, "after": {"checkpoint": analyses[1]["checkpoint"]},
        "data_hash": analyses[0]["data_hash"], "cohort_hash": analyses[0]["cohort_hash"],
        "environments": {stage: {k: env[k] for k in ("python", "platform", "packages", "gpu", "cuda_runtime", "cudnn", "cudnn_deterministic", "cudnn_benchmark", "git_commit", "git_dirty", "source_sha256")}
                         for stage, env in zip(("before", "after"), environments)},
        "source_artifacts_sha256": {str((run / name).relative_to(REPO)).replace('\\', '/'): sha(run / name)
                                    for run in runs for name in ("best.pt", "history.csv", "summary.json", "config.json", "environment.json")},
        "report_source_sha256": sha(Path(__file__)),
        "unet_reference": "unet_reference/reference.json",
        "limits": ["Single seed; no statistical superiority or causal claim.",
                   "GPU and package versions match; Windows builds differ (26200 vs 26300).",
                   "BCE and BCE+Dice loss values are not directly comparable.",
                   "Use best-Dice epoch 36 (36 failures), not final epoch 40 (34 failures)."],
    }
    write_json(comparison_dir / "provenance.json", provenance)
    print("Published completed improved history, learning curves, confusion matrices, attributed U-Net table and provenance.")


if __name__ == "__main__":
    main()
