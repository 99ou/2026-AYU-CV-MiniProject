"""Binary losses; BCE+Dice matches the U-Net team's c157152 implementation."""
import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """0.5 BCE + 0.5 foreground soft Dice, image-wise mean and smoothing 1.

    The probabilities are not thresholded. This training loss is distinct from
    the hard-mask Dice metric used for checkpoint selection and evaluation.
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        prob = torch.sigmoid(logits).flatten(1)
        truth = target.flatten(1)
        dice = (2 * (prob * truth).sum(1) + 1) / (prob.sum(1) + truth.sum(1) + 1)
        return 0.5 * self.bce(logits, target) + 0.5 * (1 - dice).mean()


def build_loss(name):
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "bce_dice":
        return BCEDiceLoss()
    raise ValueError(f"Unknown loss: {name}")
