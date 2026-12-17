"""Dataset inventory and bounded pixel audits, with PIL illustrations."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import decode_mask, discover_pairs, load_pair


EXPECTED_COUNTS = {"train": 3500, "val": 500, "test": 1000}


def _sample_indices(count, limit):
    return sorted(set(np.linspace(0, count - 1, min(count, limit), dtype=int).tolist()))


def _mask_description(path):
    with Image.open(str(path)) as image:
        mode, size = image.mode, image.size
        if image.mode == "P":
            array = np.asarray(image.convert("RGB"))
        else:
            array = np.asarray(image)
            if image.mode in ("RGBA", "LA"):
                array = array[..., :3] if image.mode == "RGBA" else array[..., 0]
        values = np.unique(array)
        colors = np.unique(array.reshape(-1, array.shape[-1]), axis=0).tolist() if array.ndim == 3 else None
        return {"mode": mode, "size": list(size), "dtype": str(array.dtype),
                "min": int(array.min()), "max": int(array.max()),
                "values": values.tolist(), "colors": colors}


def _illustrate(a, b, new, dem, target, path, single_mask=False):
    scale = min(256.0 / a.shape[1], 256.0 / a.shape[0])
    size = (max(1, int(a.shape[1] * scale)), max(1, int(a.shape[0] * scale)))
    colors = np.zeros(a.shape, dtype=np.uint8)
    colors[new.astype(bool)] = (0, 80, 255)
    colors[dem.astype(bool)] = (255, 50, 0)
    colors[(new & dem).astype(bool)] = (255, 0, 255)
    views = [Image.fromarray(a), Image.fromarray(b), Image.fromarray(colors), Image.fromarray(target * 255)]
    labels = ["Image1", "Image2", "label1 blue / label2 red", "binary union"]
    if single_mask:
        views[2] = Image.fromarray(target * 255)
        labels = ['Image A', 'Image B', 'Binary label', 'Binary target']
    canvas = Image.new("RGB", (size[0] * 4, size[1] + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (view, label) in enumerate(zip(views, labels)):
        view = view.resize(size, resample=Image.BILINEAR if i < 2 else Image.NEAREST)
        canvas.paste(view.convert("RGB"), (i * size[0], 24))
        draw.text((i * size[0] + 3, 4), label, fill="black")
    canvas.save(str(path))


def audit_data(root, output_dir, mode="quick", samples_per_split=3, folders=None, expected_counts=None):
    """Validate all filenames and headers; quick mode decodes selected pixels.

    Full mode deliberately decodes every pair. Neither mode modifies source data.
    """
    if mode not in ("quick", "full"):
        raise ValueError("audit mode must be quick or full")
    if samples_per_split <= 0:
        raise ValueError("samples_per_split must be positive")
    if expected_counts is not None and (not isinstance(expected_counts, dict)
            or set(expected_counts) != {'train', 'val', 'test'}
            or any(type(n) is not int or n < 0 for n in expected_counts.values())):
        raise ValueError('expected_counts must contain nonnegative train/val/test counts')
    records_by_split = discover_pairs(root, folders=folders)
    output_dir = Path(output_dir)
    root_resolved = Path(root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {split: len(records) for split, records in records_by_split.items()}
    single_mask = all(record.dem is None for records in records_by_split.values() for record in records)
    expected = (dict(expected_counts) if expected_counts is not None else
                {'train': 445, 'val': 64, 'test': 128} if single_mask else EXPECTED_COUNTS)
    report = {"root": str(root_resolved), "mode": mode, "counts": counts,
              "expected_counts": dict(expected),
              "counts_match_expected": counts == expected,
              "expected_counts_source": 'configured' if expected_counts is not None else 'default_layout_reference',
              "label_mode": 'single_binary_mask' if single_mask else 'new_or_dem',
              "scope": "All filenames and paired image headers; {} pixel pairs per split".format(
                  "all" if mode == "full" else "up to {}".format(samples_per_split)),
              "pairing": "case-insensitive image stem; strict complete and disjoint splits",
              "foreground_rule": ('grayscale label >=128 -> change; true 0/1 masks preserved' if single_mask
                                  else 'any nonzero RGB channel in label1 OR label2; alpha ignored'),
              "header_pairs_checked": 0, "sampled_pairs": 0, "samples": [],
              "min_dimensions": {"height": None, "width": None}, "headers": {}}
    manifest = []
    for split, records in records_by_split.items():
        indices = set(range(len(records))) if mode == "full" else set(_sample_indices(len(records), samples_per_split))
        header_modes = {}
        for index, record in enumerate(records):
            sizes = []
            for role in ("a", "b", "new", "dem"):
                path = getattr(record, role)
                if path is None:
                    continue
                try:
                    with Image.open(str(path)) as image:
                        sizes.append(image.size)
                        key = role + ":" + image.mode
                        header_modes[key] = header_modes.get(key, 0) + 1
                except Exception as exc:
                    raise ValueError("Cannot read {} header for pair {}: {}".format(role, record.pair_id, path)) from exc
            if len(set(sizes)) != 1:
                raise ValueError("Pair {} in {} has mismatched header dimensions {}".format(record.pair_id, split, sizes))
            width, height = sizes[0]
            if min(width, height) <= 0:
                raise ValueError("Pair {} has invalid dimensions {}".format(record.pair_id, sizes[0]))
            for key, value in (("height", height), ("width", width)):
                previous = report["min_dimensions"][key]
                report["min_dimensions"][key] = value if previous is None else min(previous, value)
            report["header_pairs_checked"] += 1
            manifest.append(dict(pair_id=record.pair_id, split=split, a=str(record.a), b=str(record.b),
                                 new=str(record.new), dem=None if record.dem is None else str(record.dem),
                                 height=height, width=width))
            if index not in indices:
                continue
            a, b, target = load_pair(record)
            new = decode_mask(record.new, grayscale_threshold=128 if single_mask else None)
            dem = np.zeros_like(new) if record.dem is None else decode_mask(record.dem)
            sample = {"pair_id": record.pair_id, "split": split, "height": height, "width": width,
                      "a_range": [int(a.min()), int(a.max())], "b_range": [int(b.min()), int(b.max())],
                      "a_mode": "RGB", "b_mode": "RGB", "new": _mask_description(record.new),
                      "dem": None if record.dem is None else _mask_description(record.dem), "new_ratio": float(new.mean()),
                      "dem_ratio": float(dem.mean()), "union_ratio": float(target.mean()),
                      "overlap_pixels": int(np.logical_and(new, dem).sum())}
            if single_mask:
                sample = {k: sample[k] for k in ('pair_id', 'split', 'height', 'width', 'a_range',
                                                 'b_range', 'a_mode', 'b_mode')}
                sample.update(label=_mask_description(record.new), change_ratio=float(target.mean()))
            label_dirs = ([] if single_mask else [p for p in record.new.parent.parent.iterdir()
                          if p.is_dir() and p.name.casefold() == "label"])
            if len(label_dirs) == 1:
                candidates = [p for p in label_dirs[0].iterdir() if not p.name.startswith(".")
                              and p.stem.casefold() == record.pair_id.casefold()]
                if len(candidates) == 1:
                    sample["premerged_label_matches_union"] = bool(np.array_equal(decode_mask(candidates[0]), target))
            report["samples"].append(sample)
            report["sampled_pairs"] += 1
            # Full audits retain bounded illustrative output.
            if index in set(_sample_indices(len(records), min(samples_per_split, 3))):
                _illustrate(a, b, new, dem, target, output_dir / (split + "_" + record.pair_id + ".png"), single_mask)
        report["headers"][split] = header_modes
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "split", "a", "b", "new", "dem", "height", "width"])
        writer.writeheader()
        writer.writerows(manifest)
    (output_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
