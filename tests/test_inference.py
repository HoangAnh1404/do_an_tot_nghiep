"""CPU tests for binary metrics, tiled reconstruction, and exported artifacts."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def optional_module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name == name:
            return None
        raise


metrics_module = optional_module("urbanchange.metrics")
inference_module = optional_module("urbanchange.inference")
visualize_module = optional_module("urbanchange.visualize")


class PixelChangeModel(nn.Module):
    """The first channel of B independently defines each changed pixel."""

    def forward(self, a, b):
        score = b[:, 0:1]
        return torch.cat((-score, score), dim=1)


class BinaryMetricsTests(unittest.TestCase):
    def accumulator(self):
        self.assertIsNotNone(metrics_module, "Binary metrics API is missing")
        return metrics_module.BinaryMetrics()

    def test_counts_and_rates_match_hand_calculation_across_updates(self):
        metrics = self.accumulator()
        metrics.update(np.array([1, 1]), np.array([1, 0]))
        metrics.update(torch.tensor([0, 0]), torch.tensor([1, 0]))
        result = metrics.compute()
        self.assertEqual({key: result[key] for key in ("tp", "fp", "fn", "tn", "pixels")},
                         {"tp": 1, "fp": 1, "fn": 1, "tn": 1, "pixels": 4})
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["iou"], 1.0 / 3.0)

    def test_empty_and_all_negative_have_zero_denominator_rates(self):
        metrics = self.accumulator()
        self.assertEqual(metrics.compute()["pixels"], 0)
        metrics.update(np.zeros((2, 3), dtype=np.uint8), np.zeros((2, 3), dtype=np.uint8))
        result = metrics.compute()
        self.assertEqual(result["tn"], 6)
        self.assertEqual([result[key] for key in ("precision", "recall", "f1", "iou")], [0.0] * 4)

    def test_valid_mask_excludes_padded_pixels_from_every_count(self):
        metrics = self.accumulator()
        metrics.update(np.array([[1, 1], [1, 1]]), np.array([[1, 0], [0, 0]]),
                       valid=np.array([[1, 0], [0, 0]], dtype=bool))
        self.assertEqual(metrics.compute()["pixels"], 1)
        self.assertEqual(metrics.compute()["tp"], 1)
        self.assertEqual(metrics.compute()["fp"], 0)

    def test_mismatched_shapes_and_nonbinary_values_are_rejected(self):
        metrics = self.accumulator()
        with self.assertRaises(ValueError):
            metrics.update(np.zeros((2, 3)), np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            metrics.update(np.array([0, 255]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            metrics.update(np.array([0, 1]), np.array([0, np.nan]))
        with self.assertRaises(ValueError):
            metrics.update(np.array([0, 1]), np.array([0, 1]), np.ones((2, 1)))


class TiledInferenceTests(unittest.TestCase):
    def predictor(self):
        self.assertIsNotNone(inference_module, "Tiled inference API is missing")
        return inference_module.predict_pair

    def test_asymmetric_image_is_reconstructed_with_padding_cropped(self):
        predict = self.predictor()
        a = np.zeros((5, 7, 3), dtype=np.uint8)
        b = np.zeros_like(a)
        expected = np.array([[0, 1, 0, 1, 1, 0, 1],
                             [1, 0, 0, 1, 0, 1, 0],
                             [1, 1, 0, 0, 1, 0, 1],
                             [0, 0, 1, 1, 0, 1, 1],
                             [1, 0, 1, 0, 1, 1, 0]], dtype=np.uint8)
        b[:, :, 0] = expected * 255
        prediction = predict(PixelChangeModel(), a, b, patch_size=4)
        np.testing.assert_array_equal(prediction, expected)
        self.assertEqual(prediction.dtype, np.uint8)

    def test_mismatched_rgb_shapes_and_bad_patch_size_fail_before_model(self):
        predict = self.predictor()
        a = np.zeros((5, 7, 3), dtype=np.uint8)
        for other in (np.zeros((7, 5, 3), dtype=np.uint8), np.zeros((5, 7), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                predict(PixelChangeModel(), a, other, patch_size=4)
        with self.assertRaises(ValueError):
            predict(PixelChangeModel(), a, a, patch_size=0)

    def test_model_must_return_two_classes_at_input_resolution(self):
        predict = self.predictor()

        class BadShapeModel(nn.Module):
            def forward(self, a, b):
                return a[:, :1, :-1, :-1]

        a = np.zeros((2, 3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            predict(BadShapeModel(), a, a, patch_size=4)

    def test_nonfinite_model_outputs_are_rejected_instead_of_becoming_masks(self):
        predict = self.predictor()

        class NonfiniteModel(nn.Module):
            def forward(self, a, b):
                return torch.full((1, 2, a.shape[-2], a.shape[-1]), float("nan"))

        a = np.zeros((2, 3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            predict(NonfiniteModel(), a, a, patch_size=4)

    def test_eval_mode_and_no_grad_are_used_during_prediction(self):
        predict = self.predictor()

        class ModeCheckingModel(PixelChangeModel):
            def forward(self, a, b):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Inference must use eval mode without gradients")
                return super().forward(a, b)

        a = np.zeros((2, 3, 3), dtype=np.uint8)
        predict(ModeCheckingModel(), a, a, patch_size=4)

    def test_evaluation_counts_original_pixels_and_exports_all_predictions(self):
        self.assertIsNotNone(inference_module, "Evaluation API is missing")
        from urbanchange.data import PairRecord

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for pair_id in ("first", "second"):
                a = np.zeros((3, 5, 3), dtype=np.uint8)
                b = a.copy()
                b[0, 0, 0] = 255
                target = np.zeros((3, 5), dtype=np.uint8)
                target[0, 0] = 255
                for name, array in (("a", a), ("b", b), ("new", target), ("dem", np.zeros_like(target))):
                    Image.fromarray(array).save(root / (pair_id + "_" + name + ".png"))
                records.append(PairRecord(pair_id, "val", *(root / (pair_id + "_" + name + ".png")
                                                             for name in ("a", "b", "new", "dem"))))
            output = root / "outputs"
            result = inference_module.evaluate_records(PixelChangeModel(), records, output,
                                                       patch_size=4, save_limit=1)
            self.assertEqual(result["pixels"], 30)
            self.assertEqual(result["tp"], 2)
            self.assertEqual(result["tn"], 28)
            self.assertEqual(result["iou"], 1.0)
            self.assertEqual(result["evaluated_pair_count"], 2)
            self.assertEqual(result["evaluated_pair_ids"], ["first", "second"])
            self.assertEqual(result["evaluation_scope"], "supplied_records")
            self.assertEqual(json.loads((output / "metrics.json").read_text())["pixels"], 30)
            self.assertTrue((output / "metrics.csv").is_file())
            self.assertEqual(len(list((output / "predictions").glob("*.png"))), 2)
            self.assertEqual(len(list((output / "figures").glob("*.png"))), 1)
            with Image.open(output / "predictions" / "first.png") as image:
                saved = np.asarray(image)
            self.assertEqual(saved.shape, (3, 5))
            self.assertEqual(set(np.unique(saved)), {0, 255})


class VisualizationTests(unittest.TestCase):
    def test_prediction_and_confusion_legend_preserve_known_pixel_colors(self):
        self.assertIsNotNone(visualize_module, "Visualization API is missing")
        prediction = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        target = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        confusion = visualize_module.confusion_image(prediction, target)
        np.testing.assert_array_equal(np.asarray(confusion),
                                      np.array([[[0, 255, 0], [255, 0, 0]],
                                                [[0, 0, 255], [0, 0, 0]]], dtype=np.uint8))
        with tempfile.TemporaryDirectory() as temporary:
            a = np.zeros((2, 2, 3), dtype=np.uint8)
            paths = visualize_module.save_prediction(temporary, "example", a, a, prediction, target)
            self.assertTrue(Path(paths["prediction"]).is_file())
            self.assertTrue(Path(paths["figure"]).is_file())
            with Image.open(paths["figure"]) as image:
                self.assertGreater(image.width, a.shape[1] * 4)
                self.assertGreater(image.height, a.shape[0])


if __name__ == "__main__":
    unittest.main()
