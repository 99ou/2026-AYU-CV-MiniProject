"""Regenerate loss/Dice curves from saved CSVs without training or loading weights."""
import argparse
import csv
import json
import math
from pathlib import Path

from train import plot_curves

BASELINE = Path(__file__).resolve().parent / "experiments" / "baseline"


def load_history(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ("epoch", "train_loss", "val_loss", "val_dice")
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing curve columns: {path}")
        rows = [{key: float(row[key]) for key in fields} for row in reader]
    if not rows or any(not math.isfinite(value) for row in rows for value in row.values()):
        raise ValueError("Curve history must contain finite values.")
    epochs = [row["epoch"] for row in rows]
    if (any(epoch < 1 or not epoch.is_integer() for epoch in epochs)
            or epochs != sorted(set(epochs))):
        raise ValueError("Epochs must be increasing, unique positive integers.")
    if any(row["train_loss"] < 0 or row["val_loss"] < 0 or not 0 <= row["val_dice"] <= 1 for row in rows):
        raise ValueError("Loss must be nonnegative and Dice must be in [0,1].")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=BASELINE / "history.csv")
    parser.add_argument("--output", type=Path, default=BASELINE / "curves.png")
    parser.add_argument("--reference-history", type=Path,
                        help="Match axes to this saved experiment, rejecting any clipped data.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a PNG path")
    rows = load_history(args.history)
    reference = load_history(args.reference_history) if args.reference_history else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    limits = plot_curves(rows, args.output, reference_rows=reference)
    print(json.dumps({"output": str(args.output.resolve()), "epochs": len(rows),
                      "axis_limits": limits, "training_executed": False}, indent=2))


if __name__ == "__main__":
    main()
