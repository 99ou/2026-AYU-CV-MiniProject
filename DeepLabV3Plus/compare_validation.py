"""Compare paired BCE/BCE+Dice validation analyses without loading images or models."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from analyze_failures import aggregate, experiment_metadata
from core import write_csv


PROTOCOL = {
    "image_size": [256, 256], "threshold": 0.5, "operator": ">=",
    "failure_iou_below": 0.65, "small_lesion_target_fraction_below": 0.05,
    "batch_size": 1, "std_ddof": 0,
    "aggregation": "unweighted mean of per-image IoU/Dice",
    "area_direction": "prediction area <, >, or = target area; not spatial containment",
    "undefined_precision_recall_area_ratio": "null; empty CSV cell",
}


def close(actual, expected, name):
    if expected is None:
        valid = actual is None
    else:
        valid = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                 and math.isfinite(actual)
                 and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10))
    if not valid:
        raise ValueError(f"Inconsistent {name}: {actual!r} != {expected!r}")


def digest(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Missing or invalid {name}")
    return value


def parse_record(raw):
    """Verify scores and grouping against stored pixel counts before aggregating."""
    if not raw.get("image_id") or raw.get("split") != "val":
        raise ValueError("Each row requires a nonempty image_id and split=val")
    row = dict(raw)
    for key in ("tp", "fp", "fn", "tn", "pred_area", "target_area", "failed", "small_lesion", "target_touches_border"):
        row[key] = int(raw[key])
        if row[key] < 0:
            raise ValueError(f"Negative {key}")
    if any(row[k] not in (0, 1) for k in ("failed", "small_lesion", "target_touches_border")):
        raise ValueError("Expected binary flags")
    tp, fp, fn, tn = (row[k] for k in ("tp", "fp", "fn", "tn"))
    if tp + fp + fn + tn != 256 * 256 or row["pred_area"] != tp + fp or row["target_area"] != tp + fn:
        raise ValueError("Pixel counts disagree with areas or image size")
    union, denom = tp + fp + fn, 2 * tp + fp + fn
    expected = {"iou": tp / union if union else 1.0, "dice": 2 * tp / denom if denom else 1.0,
                "target_fraction": (tp + fn) / (256 * 256),
                "prediction_to_target_area": (tp + fp) / (tp + fn) if tp + fn else None}
    for key, value in expected.items():
        row[key] = float(raw[key]) if raw[key] != "" else None
        close(row[key], value, key)
    if row["failed"] != int(row["iou"] < 0.65) or row["small_lesion"] != int(row["target_fraction"] < 0.05):
        raise ValueError("Failure or small-lesion flag disagrees with the protocol")
    direction = "under" if fp < fn else "over" if fp > fn else "equal"
    if row["area_direction"] != direction:
        raise ValueError("Area direction disagrees with pixel counts")
    return row


def summarize(rows):
    failed = [r for r in rows if r["failed"]]
    ratios = [r["prediction_to_target_area"] for r in rows if r["target_area"] > 0]
    return {
        "overall": aggregate(rows),
        "failure_area_directions": {key: sum(r["area_direction"] == key for r in failed)
                                    for key in ("under", "over", "equal")},
        "prediction_to_target_area_median": statistics.median(ratios) if ratios else None,
        "area_ratio_n": len(ratios),
        "size_groups": {
            "small_lt_5_percent": aggregate([r for r in rows if r["small_lesion"]]),
            "other_ge_5_percent": aggregate([r for r in rows if not r["small_lesion"]]),
        },
    }


def load_analysis(directory, expected_loss):
    directory = Path(directory).resolve()
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8-sig"))
    _, purpose, improved = experiment_metadata(expected_loss)
    if (report.get("split") != "val" or report.get("purpose") != purpose
            or report.get("test_evaluated") is not False or report.get("training_executed") is not False
            or report.get("improvement_applied") is not improved):
        raise ValueError("Expected the corresponding validation-only failure analysis")
    protocol = report.get("protocol", {})
    if any(key not in protocol or protocol[key] != value for key, value in PROTOCOL.items()):
        raise ValueError("Missing or incompatible evaluation protocol")
    if protocol.get("device") not in ("cpu", "cuda"):
        raise ValueError("Missing or invalid device")
    for key in ("cohort_hash", "data_hash"):
        digest(report.get(key), key)
    checkpoint = report.get("checkpoint", {})
    if (checkpoint.get("loss") != expected_loss or checkpoint.get("architecture") != "deeplabv3plus"
            or checkpoint.get("encoder") != "resnet34" or checkpoint.get("frozen_encoder") is not False
            or type(checkpoint.get("epoch")) is not int or checkpoint["epoch"] < 1):
        raise ValueError("Expected a trained DeepLabv3+ ResNet34 checkpoint with matching loss")
    digest(checkpoint.get("checkpoint_sha256"), "checkpoint_sha256")
    for name in ("evaluation/core.py", "evaluation/benchmark.py"):
        digest(report.get("source_sha256", {}).get(name), name)
    with (directory / "per_image.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = [parse_record(row) for row in csv.DictReader(stream)]
    by_id = {r["image_id"]: r for r in records}
    if not records or len(by_id) != len(records) or report.get("n") != len(records):
        raise ValueError("Empty, duplicate or incorrectly counted image IDs")
    calculated = summarize(records)
    for key, value in calculated["overall"].items():
        close(report.get("overall", {}).get(key), value, f"overall.{key}")
    for group, metrics in calculated["size_groups"].items():
        for key, value in metrics.items():
            close(report.get("size_groups", {}).get(group, {}).get(key), value, f"{group}.{key}")
    if report.get("failure_area_directions") != calculated["failure_area_directions"]:
        raise ValueError("Failure area counts disagree with per-image records")
    return report, by_id, calculated


def render_report(result):
    before, after = result["before"], result["after"]
    def fmt(value):
        return "N/A" if value is None else f"{value:.5f}" if isinstance(value, float) else str(value)
    def line(label, a, b):
        delta = b - a if a is not None and b is not None else None
        return f"| {label} | {fmt(a)} | {fmt(b)} | {fmt(delta)} |"
    rows = ["# DeepLabv3+ 개선 전후 검증 비교", "", "| 항목 | BCE | BCE+Dice | 변화 (후−전) |",
            "|---|---:|---:|---:|", line("최적 에폭", before["checkpoint"]["epoch"], after["checkpoint"]["epoch"])]
    for key, label in (("dice_mean", "Dice 평균"), ("iou_mean", "IoU 평균"),
                       ("dice_std", "Dice 표준편차"), ("iou_std", "IoU 표준편차"),
                       ("failure_count", "실패 수 (IoU < 0.65)"), ("failure_rate", "실패율")):
        rows.append(line(label, before["overall"][key], after["overall"][key]))
    for key, label in (("under", "실패 중 예측 면적 < 정답"), ("over", "실패 중 예측 면적 > 정답"),
                       ("equal", "실패 중 예측 면적 = 정답")):
        rows.append(line(label, before["failure_area_directions"][key], after["failure_area_directions"][key]))
    rows.append(line("예측/정답 면적 비율 중앙값", before["prediction_to_target_area_median"], after["prediction_to_target_area_median"]))
    for key, label in (("n", "작은 병변 이미지 수"), ("dice_mean", "작은 병변 Dice"),
                       ("iou_mean", "작은 병변 IoU"), ("failure_count", "작은 병변 실패 수"),
                       ("failure_rate", "작은 병변 실패율")):
        rows.append(line(label, before["size_groups"]["small_lt_5_percent"][key], after["size_groups"]["small_lt_5_percent"][key]))
    rows += ["", f"동일 검증 이미지 {result['n']}장: 해결된 실패 {result['failures_resolved']}장, "
             f"새로 생긴 실패 {result['new_failures']}장, 계속 실패 {result['persistent_failures']}장.", "",
             "작은 병변은 정답 면적 < 5%이며, 면적 비율 중앙값은 정답이 비어 있지 않은 전체 이미지에서 계산합니다.",
             "면적 크기 관계는 공간적 포함 관계를 뜻하지 않습니다. 손실값은 BCE와 BCE+Dice 사이에서 직접 비교하지 않습니다.",
             "단일 시드 실험의 관찰 결과이며 통계적 유의성이나 실패 원인의 인과관계를 주장하지 않습니다.",
             "U-Net과 같은 항목을 보고하지만 이 파일에는 DeepLabv3+ 두 실험만 포함합니다. 테스트 성능·처리 시간·고전 기법 비교는 포함하지 않습니다.", ""]
    return "\n".join(rows)


def compare(before, after, output):
    before, after, output = (Path(p).resolve() for p in (before, after, output))
    if output.exists() or any(output.is_relative_to(p) for p in (before, after)):
        raise ValueError("Output must be a new directory outside both input analyses")
    a, ar, av = load_analysis(before, "bce")
    b, br, bv = load_analysis(after, "bce_dice")
    for key in ("data_hash", "cohort_hash"):
        if a[key] != b[key]:
            raise ValueError(f"Incomparable {key}")
    if a["protocol"] != b["protocol"]:
        raise ValueError("Incomparable evaluation protocols, including device")
    for name in ("evaluation/core.py", "evaluation/benchmark.py"):
        if a["source_sha256"][name] != b["source_sha256"][name]:
            raise ValueError(f"Different evaluator source: {name}")
    if ar.keys() != br.keys():
        raise ValueError("Different image IDs")
    paired = []
    for key, x in ar.items():
        y = br[key]
        if any(x[k] != y[k] for k in ("target_area", "target_fraction", "small_lesion", "target_touches_border")):
            raise ValueError(f"Different target metadata: {key}")
        row = {"image_id": key, "small_lesion": x["small_lesion"], "target_area": x["target_area"]}
        for metric in ("iou", "dice", "failed", "pred_area", "tp", "fp", "fn"):
            row.update({f"{metric}_before": x[metric], f"{metric}_after": y[metric], f"{metric}_delta": y[metric] - x[metric]})
        row["failure_transition"] = ("persistent" if y["failed"] else "resolved") if x["failed"] else ("new" if y["failed"] else "neither")
        paired.append(row)
    result = {
        "purpose": "paired_validation_improvement", "split": "val", "n": len(paired),
        "cohort_hash": a["cohort_hash"], "data_hash": a["data_hash"], "protocol": a["protocol"],
        "before": {"checkpoint": a["checkpoint"], **av}, "after": {"checkpoint": b["checkpoint"], **bv},
        "dice_mean_delta": bv["overall"]["dice_mean"] - av["overall"]["dice_mean"],
        "iou_mean_delta": bv["overall"]["iou_mean"] - av["overall"]["iou_mean"],
        "failures_resolved": sum(r["failure_transition"] == "resolved" for r in paired),
        "new_failures": sum(r["failure_transition"] == "new" for r in paired),
        "persistent_failures": sum(r["failure_transition"] == "persistent" for r in paired),
        "source_files_sha256": {label: {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                       for name in ("summary.json", "per_image.csv")}
                                for label, folder in (("before", before), ("after", after))},
        "note": "Single-seed paired validation differences; no statistical significance or causal claim. No test evaluation or timing.",
    }
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired_comparison.csv", paired)
    (output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output / "comparison.md").write_text(render_report(result), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(args.before, args.after, args.output)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(f"Saved validation comparison for {result['n']} images: {args.output}")


if __name__ == "__main__":
    main()
