"""학습 없이 검증 집계·고정 분할·출력 보호·공통 추론 연결을 검사한다."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "DeepLabV3Plus"))
sys.path.insert(0, str(REPO / "evaluation"))

import numpy as np
import torch
from torch.utils.data import DataLoader
from model import build_model
from run_utils import validate_settings, verify_manifests, validate_output
from train import validate, save_checkpoint
from benchmark import SMPPredictor


class TrainingContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_validation_weights_partial_batch_and_uses_common_threshold(self):
        class FixedLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, image):
                return image[:, :1] * self.scale

        logits = torch.stack([torch.full((3, 256, 256), value) for value in (-10.0, 0.0, 10.0)])
        masks = torch.zeros(3, 1, 256, 256)
        masks[1] = 1
        masks[2, :, :128] = 1
        loader = DataLoader([{"image": x, "mask": y} for x, y in zip(logits, masks)], batch_size=2)
        model = FixedLogits()
        loss_fn = torch.nn.BCEWithLogitsLoss()
        result = validate(model, loader, loss_fn, torch.device("cpu"))
        expected_loss = loss_fn(logits[:, :1], masks).item()
        self.assertAlmostEqual(result["val_loss"], expected_loss, places=5)
        self.assertAlmostEqual(result["val_dice"], (1 + 1 + 2 / 3) / 3)
        self.assertAlmostEqual(result["val_iou"], (1 + 1 + 0.5) / 3)
        self.assertEqual(result["val_failure_count"], 1)
        self.assertFalse(model.training)
        self.assertIsNone(model.scale.grad)
        self.assertEqual(model.scale.item(), 1.0)

    def test_last_singleton_batch_is_rejected_without_dropping_images(self):
        for batch_size in (1, 29, 31):  # 900 % 29 == 900 % 31 == 1
            with self.subTest(batch_size=batch_size), self.assertRaises(ValueError):
                validate_settings(epochs=40, batch_size=batch_size, lr=1e-4, seed=42, workers=2)
        validate_settings(epochs=40, batch_size=16, lr=1e-4, seed=42, workers=2)

    def test_existing_output_and_output_inside_data_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            marker = data / "source.txt"
            marker.write_text("preserve", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_output(data / "runs", data)
            with self.assertRaises(FileExistsError):
                validate_output(root, data)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_self_consistent_but_changed_split_is_rejected(self):
        frozen = REPO / "data_preprocessing/processed_manifests"
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in ("manifest", "train", "val", "test"):
                (data / f"{name}.csv").write_bytes((frozen / f"{name}.csv").read_bytes())
            verify_manifests(data, frozen)
            # manifest와 train을 함께 바꿔도 팀의 고정 순서와 다르면 거절한다.
            for name in ("manifest", "train"):
                path = data / f"{name}.csv"
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                rows[0], rows[1] = rows[1], rows[0]
                with path.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            with self.assertRaises(ValueError):
                verify_manifests(data, frozen)

    def test_checkpoint_matches_shared_benchmark_without_training(self):
        torch.manual_seed(42)
        model = build_model(pretrained=False).eval()
        rgb = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = np.ascontiguousarray(((rgb.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1))
        with torch.inference_mode():
            logits = model(torch.from_numpy(x)[None])
            reference = (logits.sigmoid()[0, 0] >= 0.5).numpy()
        self.assertEqual(tuple(logits.shape), (1, 1, 256, 256))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.pt"
            save_checkpoint(path, model, 0, {"val_dice": 0.0})
            predictor = SMPPredictor("deeplabv3plus", path, device="cpu")
            np.testing.assert_array_equal(predictor.predict(rgb), reference)
            self.assertEqual(predictor.total_parameters, sum(p.numel() for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
