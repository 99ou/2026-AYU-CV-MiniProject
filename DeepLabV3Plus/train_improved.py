"""Train a fresh DeepLabv3+ with the U-Net team's 50:50 BCE+Dice loss.

The common training loop keeps the baseline split, augmentation, initialization,
optimizer and checkpoint selection. It never loads the baseline checkpoint.
"""
from train import entrypoint


if __name__ == "__main__":
    # Required for Windows DataLoader worker processes.
    entrypoint(loss_name="bce_dice")
