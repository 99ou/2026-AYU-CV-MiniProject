"""Check loss semantics and experiment separation without training a model."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "DeepLabV3Plus"))
sys.path.insert(0, str(REPO / "evaluation"))

import torch
from torch.utils.data import DataLoader
from losses import BCEDiceLoss, build_loss
from train import parse_args, save_checkpoint, validate


class ImprovementContracts(unittest.TestCase):
    def test_equal_weight_per_image_dice_including_empty_target(self):
        # At p=0.5, the three smoothed Dice scores are 1/2, 2/3, 3/4.
        # A global (batch-pooled) Dice would give a different answer.
        logits = torch.zeros(3, 1, 1, 2)
        target = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.float32).reshape_as(logits)
        expected = 0.5 * math.log(2) + 0.5 * (1 - (1 / 2 + 2 / 3 + 3 / 4) / 3)
        self.assertAlmostEqual(BCEDiceLoss()(logits, target).item(), expected, places=7)

    def test_extreme_logits_have_finite_loss_and_gradient(self):
        # Differentiate only a synthetic tensor: no network or optimizer is run.
        logits = torch.tensor([-80., 80., -80., 80.]).reshape(2, 1, 1, 2).requires_grad_()
        target = torch.tensor([1., 0., 0., 1.]).reshape_as(logits)
        loss = BCEDiceLoss()(logits, target)
        gradient, = torch.autograd.grad(loss, logits)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertLess(gradient.flatten()[0].item(), 0)
        self.assertGreater(gradient.flatten()[1].item(), 0)

    def test_partial_validation_batch_preserves_image_weighting(self):
        class Identity(torch.nn.Module):
            def forward(self, image):
                return image

        logits = torch.tensor([-2., 1., 0., 0., 3., -1.]).reshape(3, 1, 1, 2)
        target = torch.tensor([0., 0., 1., 0., 1., 1.]).reshape_as(logits)
        logits, target = logits.repeat(1, 1, 256, 128), target.repeat(1, 1, 256, 128)
        loader = DataLoader([{"image": x, "mask": y} for x, y in zip(logits, target)], batch_size=2)
        result = validate(Identity(), loader, BCEDiceLoss(), torch.device("cpu"))
        self.assertAlmostEqual(result["val_loss"], BCEDiceLoss()(logits, target).item(), places=7)

    def test_default_conditions_match_with_separate_output(self):
        before = vars(parse_args([]))
        after = vars(parse_args([], loss_name="bce_dice"))
        self.assertEqual(before.pop("output").name, "deeplabv3plus_bce")
        self.assertEqual(after.pop("output").name, "deeplabv3plus_bce_dice")
        self.assertEqual(before, after)
        self.assertEqual((after["epochs"], after["batch_size"], after["lr"], after["seed"]),
                         (40, 16, 1e-4, 42))
        self.assertIsInstance(build_loss("bce"), torch.nn.BCEWithLogitsLoss)
        with self.assertRaises(ValueError):
            build_loss("unknown")

    def test_improved_checkpoint_is_self_describing_and_weights_only_safe(self):
        model = torch.nn.Conv2d(3, 1, 1)
        original = {key: value.clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            save_checkpoint(path, model, 7, {"val_dice": 0.8}, loss_name="bce_dice")
            state = torch.load(path, weights_only=True, map_location="cpu")
        self.assertEqual(state["loss"], "bce_dice")
        self.assertEqual(state["loss_config"]["dice_smooth"], 1.0)
        self.assertEqual(state["epoch"], 7)
        self.assertEqual(state["architecture"], "deeplabv3plus")
        for name, value in original.items():
            self.assertTrue(torch.equal(value, state["state_dict"][name]))
            self.assertTrue(torch.equal(value, model.state_dict()[name]))


if __name__ == "__main__":
    unittest.main()
