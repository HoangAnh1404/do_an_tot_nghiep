"""Regression tests for pairing, colored mask decoding, and aligned patches."""
import csv
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.urbanchange.data import (ChangeDataset, PairRecord, Patch, decode_mask,
                              discover_pairs, extract_patch, grid_patches,
                              image_tensor, load_pair)
from src.urbanchange.audit import audit_data


def make_pair(root, split="train", name="tile", shape=(3, 5), offset=0):
    """Write a small, spatially encoded pair, never touch the real dataset."""
    h, w = shape
    values = (np.arange(h * w).reshape(h, w) + offset).astype(np.uint8)
    a = np.stack([values, values, values], axis=-1)
    new = np.zeros((h, w, 3), dtype=np.uint8)
    dem = np.zeros_like(new)
    new[..., 2] = (values % 2) * 255
    dem[..., 0] = (values % 3 == 0) * 255
    paths = {}
    for dirname, array in (("Image1", a), ("Image2", a.copy()),
                           ("label1", new), ("label2", dem)):
        path = Path(root) / split / dirname / (name + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(str(path))
        paths[dirname] = path
    return PairRecord(name, split, paths["Image1"], paths["Image2"],
                      paths["label1"], paths["label2"])


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_colored_masks_union_overlap_and_ignore_alpha(self):
        record = make_pair(self.root, shape=(2, 3))
        new = np.array([[[0, 0, 255], [0, 0, 255], [0, 0, 0]],
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=np.uint8)
        dem = np.array([[[255, 0, 0], [0, 0, 0], [255, 0, 0]],
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=np.uint8)
        Image.fromarray(new).save(str(record.new))
        Image.fromarray(dem).save(str(record.dem))
        a, b, mask = load_pair(record)
        np.testing.assert_array_equal(mask, [[1, 1, 1], [0, 0, 0]])
        self.assertEqual(a.shape, (2, 3, 3))
        self.assertEqual(b.dtype, np.uint8)
        rgba = np.zeros((2, 3, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        rgba[0, 0, 2] = 1
        path = self.root / "rgba.png"
        Image.fromarray(rgba).save(str(path))
        np.testing.assert_array_equal(decode_mask(path), [[1, 0, 0], [0, 0, 0]])

    def test_palette_colors_decode_and_invalid_values_rejected(self):
        path = self.root / "palette.png"
        im = Image.fromarray(np.array([[0, 1]], dtype=np.uint8), mode="P")
        im.putpalette([0, 0, 0, 0, 0, 255] + [0] * 762)
        im.save(str(path))
        np.testing.assert_array_equal(decode_mask(path), [[0, 1]])
        Image.fromarray(np.array([[0, 127]], dtype=np.uint8)).save(str(path))
        with self.assertRaisesRegex(ValueError, "127|values|binary"):
            decode_mask(path)

    def test_discovery_case_insensitive_metadata_and_expected_ids(self):
        record = make_pair(self.root)
        (self.root / "__MACOSX").mkdir()
        (self.root / "train" / "Image1" / "._tile.png").write_text("ignored")
        (self.root / "train" / ".DS_Store").write_text("ignored")
        (self.root / "train" / "label1").rename(self.root / "train" / "LaBeL1")
        records = discover_pairs(self.root, splits=("TRAIN",))
        self.assertEqual(list(records), ["TRAIN"])
        self.assertEqual([r.pair_id for r in records["TRAIN"]], ["tile"])
        self.assertEqual(records["TRAIN"][0].new.parent.name, "LaBeL1")
        self.assertEqual(records["TRAIN"][0].a, record.a)

    def test_missing_duplicate_ids_and_split_leaks_fail_loudly(self):
        record = make_pair(self.root)
        record.dem.unlink()
        with self.assertRaisesRegex(ValueError, "unmatched|missing"):
            discover_pairs(self.root, splits=("train",))
        record = make_pair(self.root)
        Image.open(str(record.a)).save(str(record.a.with_suffix(".bmp")))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            discover_pairs(self.root, splits=("train",))
        record.a.with_suffix(".bmp").unlink()
        make_pair(self.root, split="val")
        with self.assertRaisesRegex(ValueError, "split|leak|disjoint"):
            discover_pairs(self.root, splits=("train", "val"))

    def test_dimension_mismatch_rejected(self):
        record = make_pair(self.root)
        Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(str(record.b))
        with self.assertRaisesRegex(ValueError, "shape|dimension|size"):
            load_pair(record)

    def test_grid_has_no_overlap_and_padding_keeps_valid_extent(self):
        patches = grid_patches(3, 5, 4)
        self.assertEqual(patches, [Patch(0, 0, 3, 4), Patch(0, 4, 3, 1)])
        patch = extract_patch(np.arange(15).reshape(3, 5), patches[1], 4)
        np.testing.assert_array_equal(patch, [[4, 0, 0, 0], [9, 0, 0, 0],
                                            [14, 0, 0, 0], [0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            grid_patches(0, 5, 4)

    def test_image_tensor_has_expected_normalized_channels(self):
        tensor = image_tensor(np.array([[[0, 127, 255]]], dtype=np.uint8))
        self.assertEqual(tuple(tensor.shape), (3, 1, 1))
        self.assertEqual(tensor.dtype, torch.float32)
        np.testing.assert_allclose(tensor[:, 0, 0].numpy(), [-1, -1 / 255., 1], atol=1e-6)

    def test_evaluation_grid_deterministic_with_valid_padding(self):
        record = make_pair(self.root)
        ds = ChangeDataset([record], patch_size=4, training=False)
        self.assertEqual(len(ds), 2)
        item = ds[1]
        self.assertEqual(item["crop"].tolist(), [0, 4, 3, 1])
        self.assertEqual(int(item["valid"].sum()), 3)
        self.assertEqual(item["M"].dtype, torch.long)
        self.assertEqual(item["valid"].dtype, torch.bool)
        self.assertEqual(item["path_new"], str(record.new))
        self.assertTrue(torch.equal(item["A"], ds[1]["A"]))

    def test_dataset_crops_rgb_before_numpy_allocation(self):
        """A small patch must still load when a full RGB array cannot fit."""
        record = make_pair(self.root, split="val", shape=(35, 37))
        ds = ChangeDataset([record], patch_size=16, training=False,
                           mean=(0, 0, 0), std=(1, 1, 1))
        original_array = np.array

        def limited_array(value, *args, **kwargs):
            if isinstance(value, Image.Image) and value.mode == "RGB" and max(value.size) > 16:
                raise MemoryError("full RGB conversion exceeds the simulated allocation budget")
            return original_array(value, *args, **kwargs)

        with patch("src.urbanchange.data.np.array", side_effect=limited_array):
            try:
                item = ds[-1]  # Bottom-right tile also exercises valid padding.
            except MemoryError as error:
                self.fail("Dataset still converts full RGB images instead of the requested patch: " + str(error))
        self.assertEqual(item["crop"].tolist(), [32, 32, 3, 5])
        self.assertEqual(int(item["valid"].sum()), 15)
        values = (np.arange(35 * 37).reshape(35, 37).astype(np.uint8))[32:, 32:]
        np.testing.assert_array_equal(torch.round(item["A"][0, :3, :5] * 255).numpy(), values)
        self.assertTrue(torch.equal(item["A"], item["B"]))
        expected = ((values % 2 == 1) | (values % 3 == 0)).astype(np.int64)
        np.testing.assert_array_equal(item["M"][:3, :5].numpy(), expected)
        self.assertEqual(int(item["M"][~item["valid"]].sum()), 0)

    def test_dataset_memory_error_identifies_original_pair_and_split(self):
        record = make_pair(self.root, split="val", name="allocation_case", shape=(7, 8))
        ds = ChangeDataset([record], patch_size=4, training=False)
        with patch("src.urbanchange.data.np.array", side_effect=MemoryError("simulated allocation failure")):
            with self.assertRaisesRegex(MemoryError, "pair_id=allocation_case.*split=val"):
                ds[0]

    def test_patch_loading_still_validates_full_mask_and_image_dimensions(self):
        record = make_pair(self.root, split="val", shape=(35, 37))
        ds = ChangeDataset([record], patch_size=16, training=False)
        with Image.open(record.new) as image:
            invalid = np.array(image)
        invalid[-1, -1] = [0, 127, 0]  # Outside the first requested tile.
        Image.fromarray(invalid).save(record.new)
        with self.assertRaisesRegex(ValueError, "127|non-binary"):
            ds[0]
        record = make_pair(self.root, split="val", shape=(35, 37))
        Image.fromarray(np.zeros((34, 37, 3), dtype=np.uint8)).save(record.b)
        with self.assertRaisesRegex(ValueError, "shape|dimension|size"):
            ds[0]

    def test_training_random_crops_and_augmentations_keep_everything_aligned(self):
        record = make_pair(self.root, shape=(7, 8))
        ds = ChangeDataset([record], patch_size=4, training=True,
                           mean=(0, 0, 0), std=(1, 1, 1))
        random.seed(41)
        crops = set()
        for _ in range(20):
            item = ds[0]
            crops.add(tuple(item["crop"].tolist()))
            values = torch.round(item["A"][0] * 255).long()
            expected = ((values % 2 == 1) | (values % 3 == 0)).long()
            self.assertTrue(torch.equal(item["M"], expected))
            self.assertTrue(torch.equal(item["A"], item["B"]))
            self.assertEqual(int(item["valid"].sum()), 16)
        self.assertGreater(len(crops), 1)
        small = ChangeDataset([make_pair(self.root, name="small", shape=(2, 3))],
                              patch_size=4, training=True, mean=(0, 0, 0), std=(1, 1, 1))
        for _ in range(10):
            item = small[0]
            self.assertEqual(int(item["valid"].sum()), 6)
            self.assertEqual(int(item["M"][~item["valid"]].sum()), 0)

    def test_quick_audit_writes_manifest_scope_and_overlap_statistics(self):
        for split in ("train", "val", "test"):
            make_pair(self.root, split=split, name=split, shape=(3, 5))
        output = self.root / "audit"
        report = audit_data(self.root, output, samples_per_split=1)
        self.assertEqual(report["counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(report["sampled_pairs"], 3)
        self.assertEqual(report["header_pairs_checked"], 3)
        self.assertEqual(report["min_dimensions"], {"height": 3, "width": 5})
        self.assertGreater(report["samples"][0]["overlap_pixels"], 0)
        self.assertEqual(json.loads((output / "audit.json").read_text())["mode"], "quick")
        with (output / "manifest.csv").open(newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)
        self.assertGreater(len(list(output.glob("*.png"))), 0)


if __name__ == "__main__":
    unittest.main()
