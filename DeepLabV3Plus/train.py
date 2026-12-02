"""DeepLabv3+ training; --check runs evaluation-mode forward only."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from model import MODEL_CONFIG, build_model
from run_utils import validate_settings, verify_manifests, validate_output, write_json, write_history

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "datasets" / "ISIC2018_preprocessed_256"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "runs" / "deeplabv3plus_bce"
LOSS_CONFIGS = {
    "bce": {"name": "BCEWithLogitsLoss", "bce_weight": 1.0, "dice_weight": 0.0},
    "bce_dice": {
        "name": "BCEDiceLoss", "bce_weight": 0.5, "dice_weight": 0.5,
        "dice_smooth": 1.0, "dice_reduction": "per-image foreground soft Dice, then batch mean",
        "reference_commit": "c15715257ea8d97ef4704b266ce0ca18b59c4bf5",
        "reference_file": "U-Net/train_improved.py",
    },
}


def parse_args(argv=None, *, loss_name="bce"):
    if loss_name not in LOSS_CONFIGS:
        raise ValueError(f"Unknown loss: {loss_name}")
    parser = argparse.ArgumentParser(description=f"{__doc__} Loss: {loss_name}.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path,
                        default=DEFAULT_OUTPUT.parent / f"deeplabv3plus_{loss_name}")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--check", action="store_true",
                        help="Check device/model forward only; no training, downloads or run files.")
    return parser.parse_args(argv)


def select_device(name):
    import torch

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install the cu126 packages in README.md, then rerun --check.")
    device = torch.device(name)
    # is_available()만으로는 GPU 아키텍처와 실제 커널의 호환성을 확인할 수 없다.
    x = torch.ones(1, 3, 8, 8, device=device)
    kernel = torch.ones(2, 3, 3, 3, device=device)
    result = torch.nn.functional.conv2d(x, kernel)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("Device convolution produced nonfinite output.")
    if device.type == "cuda":
        torch.cuda.synchronize()
    return device


def environment(device):
    import torch

    packages = ("torch", "torchvision", "segmentation-models-pytorch", "numpy", "Pillow", "matplotlib")
    result = {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "device": str(device), "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result.update(gpu=props.name, gpu_memory_bytes=props.total_memory,
                      compute_capability=list(torch.cuda.get_device_capability(device)),
                      compiled_architectures=torch.cuda.get_arch_list())
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
        result["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        result["git_commit"] = None
    files = ("DeepLabV3Plus/model.py", "DeepLabV3Plus/train.py", "DeepLabV3Plus/run_utils.py",
             "DeepLabV3Plus/losses.py", "DeepLabV3Plus/train_improved.py",
             "data_preprocessing/code/dataset.py", "data_preprocessing/code/common.py", "evaluation/core.py")
    result["source_sha256"] = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in files}
    return result


def check_model(device):
    import torch

    model = build_model(pretrained=False).to(device).eval()
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 256, 256, device=device))
    if tuple(logits.shape) != (2, 1, 256, 256) or not torch.isfinite(logits).all().item():
        raise RuntimeError("Expected finite logits with shape (2,1,256,256).")
    print(f"PASS: device={device}, output={tuple(logits.shape)}, "
          f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    print("Evaluation-mode forward only. No pretrained download, backward, optimizer step or run files.")
    print("This does not verify batch-16 training memory.")


def validate(model, loader, loss_fn, device):
    import numpy as np
    import torch
    from core import scores

    model.eval()
    loss_sum, metrics = 0.0, []
    with torch.inference_mode():
        for batch in loader:
            x, y = batch["image"].to(device), batch["mask"].to(device)
            logits = model(x)
            if logits.shape != y.shape:
                raise RuntimeError("Model output and target shapes differ.")
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite validation loss.")
            loss_sum += loss.item() * x.size(0)
            masks = (logits.sigmoid()[:, 0] >= 0.5).cpu().numpy()
            targets = batch["mask"][:, 0].numpy()
            # 공통 평가 함수를 사용해 빈 마스크/실패 임계값/이미지별 평균 정의를 공유한다.
            metrics.extend(scores(pred, gt) for pred, gt in zip(masks, targets))
    return {
        "val_loss": loss_sum / len(metrics),
        "val_dice": float(np.mean([m["dice"] for m in metrics])),
        "val_iou": float(np.mean([m["iou"] for m in metrics])),
        "val_failure_count": sum(m["failed"] for m in metrics),
    }


def save_checkpoint(path, model, epoch, metrics, *, loss_name="bce"):
    import torch

    # 텐서와 기본 자료형만 포함해 공통 benchmark의 weights_only=True와 호환한다.
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": model.state_dict(), "epoch": epoch, "loss": loss_name,
                "loss_config": LOSS_CONFIGS[loss_name],
                "architecture": "deeplabv3plus", "encoder": "resnet34", **metrics}, temporary)
    temporary.replace(path)


def plot_curves(rows, path, *, reference_rows=None):
    """U-Net과 같은 손실/Dice 구성. 비교용 그림에는 참조 실험의 축을 적용한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw(axes, records):
        epochs = [r["epoch"] for r in records]
        axes[0].plot(epochs, [r["train_loss"] for r in records], label="train loss")
        axes[0].plot(epochs, [r["val_loss"] for r in records], label="val loss")
        axes[1].plot(epochs, [r["val_dice"] for r in records], label="val Dice")
        for axis, title, location in zip(axes, ("Loss", "Validation Dice"), ("upper right", "upper left")):
            axis.set_xlabel("epoch")
            axis.set_title(title)
            axis.legend(loc=location)
            axis.grid(alpha=0.3)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    try:
        draw(axes, rows)
        if reference_rows is not None:
            ref_fig, ref_axes = plt.subplots(1, 2, figsize=(12, 4))
            try:
                draw(ref_axes, reference_rows)
                for axis, ref_axis in zip(axes, ref_axes):
                    xlim, ylim = ref_axis.get_xlim(), ref_axis.get_ylim()
                    for line in axis.lines:
                        if (min(line.get_xdata()) < xlim[0] or max(line.get_xdata()) > xlim[1]
                                or min(line.get_ydata()) < ylim[0] or max(line.get_ydata()) > ylim[1]):
                            raise ValueError("Reference axes would hide data; use a wider comparison range.")
                    axis.set_xlim(xlim)
                    axis.set_ylim(ylim)
            finally:
                plt.close(ref_fig)
        limits = [{"x": list(axis.get_xlim()), "y": list(axis.get_ylim())} for axis in axes]
        fig.tight_layout()
        temporary = path.with_name(path.name + ".tmp")
        fig.savefig(temporary, format="png", dpi=100)
        temporary.replace(path)
        return limits
    finally:
        plt.close(fig)


def main(argv=None, *, loss_name="bce"):
    args = parse_args(argv, loss_name=loss_name)
    validate_settings(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                      seed=args.seed, workers=args.workers)
    # --help는 PyTorch 설치 전에도 실행할 수 있도록 의존성 import를 늦춘다.
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from losses import build_loss

    device = select_device(args.device)
    if args.check:
        check_model(device)
        return

    data, out = args.data.resolve(), args.output.resolve()
    validate_output(out, data)
    manifest_hashes = verify_manifests(data, REPO / "data_preprocessing/processed_manifests")
    sys.path.insert(0, str(REPO / "data_preprocessing/code"))
    sys.path.insert(0, str(REPO / "evaluation"))
    from dataset import ISICDataset

    # U-Net과 같은 시드, 셔플 generator, epoch 1부터 시작하는 증강을 사용한다.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train_ds = ISICDataset(data, "train", seed=args.seed)
    val_ds = ISICDataset(data, "val", seed=args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        persistent_workers=False, generator=torch.Generator().manual_seed(args.seed)
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print("Loading ImageNet ResNet34 weights (the first run may download them)...", flush=True)
    model = build_model(pretrained=True).to(device)
    loss_fn = build_loss(loss_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    env = environment(device)
    config = {
        "architecture": "deeplabv3plus", "model": MODEL_CONFIG, "encoder_weights": "imagenet",
        "data": str(data), "output": str(out), "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed, "workers": args.workers,
        "device": str(device), "optimizer": "Adam", "loss": LOSS_CONFIGS[loss_name]["name"],
        "loss_name": loss_name, "loss_config": LOSS_CONFIGS[loss_name],
        "initialization": "fresh ImageNet encoder and randomly initialized decoder; no checkpoint resume",
        "precision": "float32", "trainable_encoder": True, "threshold": 0.5,
        "threshold_operator": ">=", "failure_iou_below": 0.65,
        "model_selection": "highest validation mean per-image Dice; first epoch wins ties",
        "manifest_sha256": manifest_hashes, "split_counts": {"train": len(train_ds), "val": len(val_ds)},
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    write_json(out / "environment.json", env)
    print(f"device={device} | train={len(train_ds)} val={len(val_ds)} | output={out}", flush=True)
    rows, best_dice, best_epoch = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            x, y = batch["image"].to(device), batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            if logits.shape != y.shape:
                raise RuntimeError("Model output and target shapes differ.")
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            if step == 1 or step % 10 == 0 or step == len(train_loader):
                print(f"epoch {epoch:02d}/{args.epochs} batch {step}/{len(train_loader)} "
                      f"{loss_name.upper()}={loss.item():.5f}", flush=True)
        metrics = validate(model, val_loader, loss_fn, device)
        row = {"epoch": epoch, "train_loss": total_loss / len(train_ds), **metrics,
               "epoch_seconds": time.perf_counter() - started}
        rows.append(row)
        if metrics["val_dice"] > best_dice:
            best_dice, best_epoch = metrics["val_dice"], epoch
            save_checkpoint(out / "best.pt", model, epoch, metrics, loss_name=loss_name)
        write_history(out / "history.csv", rows)
        plot_curves(rows, out / "curves.png")
        write_json(out / "summary.json", {
            "completed_epochs": epoch, "planned_epochs": args.epochs,
            "complete": epoch == args.epochs, "best_epoch": best_epoch, "best_val_dice": best_dice,
            "loss": loss_name,
        })
        print(f"[{epoch:02d}/{args.epochs}] train={row['train_loss']:.5f} "
              f"val={metrics['val_loss']:.5f} Dice={metrics['val_dice']:.5f} "
              f"IoU={metrics['val_iou']:.5f} failures={metrics['val_failure_count']}/300 "
              f"best_epoch={best_epoch}", flush=True)
    print(f"Completed. Best val Dice={best_dice:.5f}; checkpoint={out / 'best.pt'}", flush=True)


def entrypoint(argv=None, *, loss_name="bce"):
    try:
        main(argv, loss_name=loss_name)
    except KeyboardInterrupt:
        print("Interrupted. Completed-epoch logs and best.pt remain; optimizer resume is not supported.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, FileExistsError, FileNotFoundError, ImportError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # Windows DataLoader 프로세스가 새 학습을 시작하지 않도록 main 보호가 필요하다.
    entrypoint()
