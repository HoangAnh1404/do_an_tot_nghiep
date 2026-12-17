"""Read-only S2Looking/LEVIR pairing, binary masks and aligned patches."""
from dataclasses import dataclass
from pathlib import Path
import random
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DEFAULT_FOLDERS = {"a": "Image1", "b": "Image2", "new": "label1", "dem": "label2"}


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    split: str
    a: Path
    b: Path
    new: Path
    # `new` holds the single change label for LEVIR; no demolition mask exists.
    dem: Optional[Path] = None


@dataclass(frozen=True)
class Patch:
    """Original image coordinates and the valid extent of a padded patch."""
    y: int
    x: int
    height: int
    width: int


def _metadata(path):
    return path.name.startswith(".") or path.name.casefold() == "__macosx"


def _real_directory(parent, name):
    matches = [p for p in parent.iterdir() if p.is_dir() and not _metadata(p)
               and p.name.casefold() == str(name).casefold()]
    if len(matches) != 1:
        raise ValueError("Expected one directory {!r} under {}; found {}".format(name, parent, len(matches)))
    return matches[0]


def _folder_names(folders):
    single = any(str(key).casefold() == 'label' for key in (folders or {}))
    result = {'a': 'A', 'b': 'B', 'label': 'label'} if single else dict(DEFAULT_FOLDERS)
    aliases = {"image1": "a", "image2": "b", "label1": "new", "label2": "dem"}
    for key, value in (folders or {}).items():
        normalized = aliases.get(str(key).casefold(), str(key).casefold())
        if normalized not in result:
            raise ValueError("Unknown/mixed folder role {!r}; expected {}".format(key, ', '.join(result)))
        result[normalized] = str(value)
    return result


def discover_pairs(root, splits=("train", "val", "test"), folders=None):
    """Match image stems strictly, ignoring macOS and dot-prefixed metadata.

    Folder and ID comparison is case insensitive. A repeated stem (even across
    extensions), an unmatched ID, or an ID shared by splits is an error.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Dataset root does not exist: {}".format(root))
    names = _folder_names(folders)
    records = {}
    seen = {}
    for split in splits:
        directory = _real_directory(root, split)
        by_role = {}
        for role, folder in names.items():
            folder_path = _real_directory(directory, folder)
            by_id = {}
            for path in sorted(folder_path.iterdir()):
                if not path.is_file() or _metadata(path) or path.suffix.casefold() not in IMAGE_SUFFIXES:
                    continue
                key = path.stem.casefold()
                if key in by_id:
                    raise ValueError("duplicate pair ID {!r} in {}: {} and {}".format(
                        path.stem, folder_path, by_id[key].name, path.name))
                by_id[key] = path
            by_role[role] = by_id
        all_ids = set().union(*(set(v) for v in by_role.values()))
        if not all_ids:
            raise ValueError("No paired images found for split {} under {}".format(split, directory))
        missing = {role: sorted(all_ids - set(values)) for role, values in by_role.items()
                   if all_ids - set(values)}
        if missing:
            details = "; ".join("{} missing {} IDs (examples: {})".format(
                role, len(values), ", ".join(values[:10])) for role, values in missing.items())
            raise ValueError("unmatched pairs in split {}: {}".format(split, details))
        split_records = []
        for key in sorted(all_ids):
            if key in seen:
                raise ValueError("Pair ID {!r} occurs in splits {} and {}; split IDs must be disjoint".format(
                    key, seen[key], split))
            seen[key] = split
            label = by_role['label'][key] if 'label' in by_role else by_role['new'][key]
            demolition = None if 'label' in by_role else by_role['dem'][key]
            split_records.append(PairRecord(by_role['a'][key].stem, str(split),
                                            by_role['a'][key], by_role['b'][key], label, demolition))
        records[str(split)] = split_records
    return records


def decode_mask(path, grayscale_threshold=None):
    """Decode 0/1 or 0/255 masks, including colored and paletted masks.

    Foreground means any nonzero RGB channel; alpha never defines foreground.
    RGB conversion of palette images decodes colors instead of palette indices.
    Single grayscale change masks may opt into thresholding (LEVIR:128), while
    preserving true 0/1 masks. Default colored S2Looking decoding stays strict.
    """
    path = Path(path)
    with Image.open(str(path)) as image:
        if image.mode == "P":
            array = np.asarray(image.convert("RGB"))
        elif image.mode in ("RGB", "RGBA"):
            array = np.asarray(image)[..., :3]
        elif image.mode == "LA":
            array = np.asarray(image)[..., 0]
        elif image.mode in ("1", "L", "I", "I;16", "I;16B", "F"):
            array = np.asarray(image)
        else:
            raise ValueError("Unsupported mask mode {} at {}".format(image.mode, path))
        if grayscale_threshold is not None:
            if type(grayscale_threshold) is not int or not 1 <= grayscale_threshold <= 255:
                raise ValueError('grayscale_threshold must be an integer in [1,255]')
            if array.ndim == 3:
                if not np.all(array == array[..., :1]):
                    raise ValueError('Single change mask must be grayscale: ' + str(path))
                array = array[..., 0]
            if (not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 255)
                    or np.any(array != np.floor(array))):
                raise ValueError('Grayscale mask must contain finite integers in [0,255]: ' + str(path))
            mask = array != 0 if np.max(array) <= 1 else array >= grayscale_threshold
            return mask.astype(np.uint8)
        values = np.unique(array)
        invalid = values[~np.isin(values, [0, 1, 255])]
        if len(invalid):
            raise ValueError("Mask {} has non-binary values {}; allowed values are 0, 1, 255".format(
                path, invalid[:10].tolist()))
        mask = np.any(array != 0, axis=-1) if array.ndim == 3 else array != 0
        return mask.astype(np.uint8)


def _load_pair_mask(record):
    """Validate the whole annotation before sampling, including off-crop pixels."""
    new = decode_mask(record.new, grayscale_threshold=128 if record.dem is None else None)
    if record.dem is None:
        return new
    dem = decode_mask(record.dem)
    if new.shape != dem.shape:
        raise ValueError("Pair {} has mismatched mask dimensions: {} and {}".format(
            record.pair_id, new.shape, dem.shape))
    return np.logical_or(new, dem).astype(np.uint8)


def load_pair(record):
    """Read full original arrays for auditing and whole-image inference."""
    with Image.open(str(record.a)) as image:
        a = np.array(image.convert("RGB"), dtype=np.uint8)
    with Image.open(str(record.b)) as image:
        b = np.array(image.convert("RGB"), dtype=np.uint8)
    mask = _load_pair_mask(record)
    if len({a.shape[:2], b.shape[:2], mask.shape}) != 1:
        raise ValueError("Pair {} has mismatched dimensions: A {}, B {}, mask {}".format(
            record.pair_id, a.shape[:2], b.shape[:2], mask.shape))
    return a, b, mask


def _read_rgb_patch(path, window, mask_shape):
    """Crop in Pillow before RGB conversion/NumPy copies; retain no image cache.

    PNG decoding may still need the full Pillow image buffer. Only the small
    requested crop is materialized as RGB bytes and a NumPy array.
    """
    with Image.open(str(path)) as image:
        if image.size != (mask_shape[1], mask_shape[0]):
            raise ValueError("Image {} size {} does not match mask dimensions {}".format(
                path, image.size, mask_shape))
        if (min(window.y, window.x) < 0 or min(window.height, window.width) <= 0
                or window.y + window.height > mask_shape[0]
                or window.x + window.width > mask_shape[1]):
            raise ValueError("Patch extent is outside image dimensions: {}".format(path))
        region = (window.x, window.y, window.x + window.width, window.y + window.height)
        with image.crop(region) as cropped:
            with cropped.convert("RGB") as rgb:
                return np.array(rgb, dtype=np.uint8)


def image_tensor(array, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 HWC image")
    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    if mean_array.shape != (3,) or std_array.shape != (3,) or np.any(std_array <= 0):
        raise ValueError("mean and positive std must each contain three values")
    normalized = (array.astype(np.float32) / 255.0 - mean_array) / std_array
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))


def grid_patches(height, width, patch_size):
    if min(height, width, patch_size) <= 0:
        raise ValueError("Image dimensions and patch_size must be positive")
    return [Patch(y, x, min(patch_size, height - y), min(patch_size, width - x))
            for y in range(0, height, patch_size) for x in range(0, width, patch_size)]


def extract_patch(array, window, patch_size):
    array = np.asarray(array)
    if (patch_size <= 0 or min(window.y, window.x) < 0 or
            min(window.height, window.width) <= 0 or
            max(window.height, window.width) > patch_size or
            window.y + window.height > array.shape[0] or
            window.x + window.width > array.shape[1]):
        raise ValueError("Patch extent is outside the image or patch_size")
    result = np.zeros((patch_size, patch_size) + array.shape[2:], dtype=array.dtype)
    result[:window.height, :window.width] = array[window.y:window.y + window.height,
                                                window.x:window.x + window.width]
    return result


class ChangeDataset(Dataset):
    """Random aligned training crops; deterministic full-image evaluation grids."""
    def __init__(self, records, patch_size=256, training=False,
                 mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), augment=True,
                 positive_crop_probability=0.0, min_change_fraction=0.001,
                 positive_crop_attempts=10):
        self.records = list(records)
        self.patch_size = int(patch_size)
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")
        self.training = bool(training)
        self.mean, self.std = mean, std
        self.augment = bool(augment)
        if (not math.isfinite(positive_crop_probability) or not 0 <= positive_crop_probability <= 1
                or not math.isfinite(min_change_fraction) or not 0 <= min_change_fraction <= 1
                or type(positive_crop_attempts) is not int or positive_crop_attempts < 1):
            raise ValueError('Invalid positive crop probability, fraction or retry count')
        self.positive_crop_probability = float(positive_crop_probability)
        self.min_change_fraction = float(min_change_fraction)
        self.positive_crop_attempts = positive_crop_attempts
        self.index = []
        if not self.training:
            for i, record in enumerate(self.records):
                with Image.open(str(record.a)) as image:
                    width, height = image.size
                self.index.extend((i, patch) for patch in grid_patches(height, width, self.patch_size))

    def __len__(self):
        return len(self.records) if self.training else len(self.index)

    def _training_window(self, mask):
        height, width = mask.shape
        valid_height, valid_width = min(height, self.patch_size), min(width, self.patch_size)
        positive = (self.positive_crop_probability > 0
                    and random.random() < self.positive_crop_probability)
        foreground = np.flatnonzero(mask) if positive else []
        if not positive or len(foreground) == 0:
            # Keep the original pair and the original two randint calls. With
            # p=0 no additional random draw changes old experiment/resume RNG.
            return Patch(random.randint(0, max(0, height - self.patch_size)),
                         random.randint(0, max(0, width - self.patch_size)),
                         valid_height, valid_width), 'random_empty_pair' if positive else 'random'
        best, best_fraction = None, -1.0
        for _ in range(self.positive_crop_attempts):
            anchor_y, anchor_x = divmod(int(foreground[random.randrange(len(foreground))]), width)
            y = random.randint(max(0, anchor_y - self.patch_size + 1),
                               min(anchor_y, max(0, height - self.patch_size)))
            x = random.randint(max(0, anchor_x - self.patch_size + 1),
                               min(anchor_x, max(0, width - self.patch_size)))
            window = Patch(y, x, valid_height, valid_width)
            fraction = float(mask[y:y + valid_height, x:x + valid_width].mean())
            if fraction > best_fraction:
                best, best_fraction = window, fraction
            if fraction >= self.min_change_fraction:
                return window, 'positive'
        return best, 'positive_best_effort'

    def __getitem__(self, index):
        record = self.records[index] if self.training else self.records[self.index[index][0]]
        try:
            return self._read_sample(record, index)
        except MemoryError as error:
            raise MemoryError(
                "Host RAM allocation failed for pair_id={} split={}; A={} B={} label={}. "
                "Check Windows RAM/commit/pagefile and other running processes.".format(
                    record.pair_id, record.split, record.a, record.b, record.new)) from error

    def _read_sample(self, record, index):
        mask = _load_pair_mask(record)
        if self.training:
            window, crop_strategy = self._training_window(mask)
        else:
            window = self.index[index][1]
            crop_strategy = 'grid'
        local = Patch(0, 0, window.height, window.width)
        arrays = [extract_patch(_read_rgb_patch(path, window, mask.shape), local, self.patch_size)
                  for path in (record.a, record.b)]
        arrays.append(extract_patch(mask, window, self.patch_size))
        valid = np.zeros((self.patch_size, self.patch_size), dtype=bool)
        valid[:window.height, :window.width] = True
        arrays.append(valid)
        if self.training and self.augment:
            # Geometric transforms are shared, including the padding validity mask.
            if random.random() < 0.5:
                arrays = [np.flip(array, axis=1) for array in arrays]
            if random.random() < 0.5:
                arrays = [np.flip(array, axis=0) for array in arrays]
            rotations = random.randrange(4)
            arrays = [np.rot90(array, rotations, axes=(0, 1)) for array in arrays]
        a, b, mask, valid = [np.ascontiguousarray(array) for array in arrays]
        return {"A": image_tensor(a, self.mean, self.std), "B": image_tensor(b, self.mean, self.std),
                "M": torch.from_numpy(mask.astype(np.int64)), "valid": torch.from_numpy(valid),
                "pair_id": record.pair_id, "split": record.split,
                "crop_strategy": crop_strategy,
                "change_fraction": float(mask.sum()) / int(valid.sum()),
                "crop": torch.tensor([window.y, window.x, window.height, window.width], dtype=torch.long),
                "path_a": str(record.a), "path_b": str(record.b),
                "path_new": str(record.new), "path_dem": '' if record.dem is None else str(record.dem),
                "label_semantics": 'binary_change' if record.dem is None else 'new_or_dem'}
