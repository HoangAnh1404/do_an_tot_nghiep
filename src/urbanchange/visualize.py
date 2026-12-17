"""PIL-only prediction masks and labeled qualitative comparison figures."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .metrics import binary_array


CONFUSION_COLORS = {
    "TP": (0, 255, 0),
    "FP": (255, 0, 0),
    "FN": (0, 0, 255),
    "TN": (0, 0, 0),
}


def confusion_image(prediction, target):
    """Encode TP green, FP red, FN blue and TN black at original resolution."""
    prediction = binary_array(prediction, "prediction")
    target = binary_array(target, "target")
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("prediction and target must have matching HW shapes")
    pixels = np.zeros(prediction.shape + (3,), dtype=np.uint8)
    pixels[prediction & target] = CONFUSION_COLORS["TP"]
    pixels[prediction & ~target] = CONFUSION_COLORS["FP"]
    pixels[~prediction & target] = CONFUSION_COLORS["FN"]
    return Image.fromarray(pixels, mode="RGB")


def safe_pair_id(pair_id):
    """Keep caller-provided pair identifiers inside the output directory."""
    pair_id = str(pair_id)
    if not pair_id or pair_id in (".", "..") or any(character in pair_id for character in '/\\<>:"|?*'):
        raise ValueError("pair_id must be a filename without path separators")
    return pair_id


def save_prediction(output_dir, pair_id, a, b, prediction, target=None,
                    save_figure=True, max_panel_size=512):
    """Save a full-resolution 0/255 PNG and an optional figure with a legend.

    Only display panels are resized; binary predictions retain every source
    pixel. ``save_figure=False`` lets evaluations cap figure storage while still
    retaining a mask for every evaluated pair.
    """
    pair_id = safe_pair_id(pair_id)
    prediction = binary_array(prediction, "prediction")
    a, b = np.asarray(a), np.asarray(b)
    if prediction.ndim != 2 or a.shape != prediction.shape + (3,) or b.shape != a.shape:
        raise ValueError("RGB image and binary prediction dimensions must match")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("RGB images must use uint8 pixels")
    if target is not None:
        target = binary_array(target, "target")
        if target.shape != prediction.shape:
            raise ValueError("target and prediction dimensions must match")
    if not isinstance(max_panel_size, int) or max_panel_size < 1:
        raise ValueError("max_panel_size must be a positive integer")

    output_dir = Path(output_dir)
    mask_dir = output_dir / "predictions"
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / (pair_id + ".png")
    mask = Image.fromarray(prediction.astype(np.uint8) * 255, mode="L")
    mask.save(mask_path)
    result = {"prediction": str(mask_path)}
    if not save_figure:
        return result

    if target is not None:
        error_dir = output_dir / 'errors'
        error_dir.mkdir(parents=True, exist_ok=True)
        error_path = error_dir / (pair_id + '.png')
        confusion_image(prediction, target).save(error_path)
        result['errors'] = str(error_path)

    overlay = b.copy()
    overlay[prediction] = (0.55 * b[prediction] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    panels = [("Before", Image.fromarray(a)), ("After", Image.fromarray(b))]
    if target is not None:
        panels.append(("Ground truth", Image.fromarray(target.astype(np.uint8) * 255).convert("RGB")))
    panels.extend([("Prediction", mask.convert("RGB")), ("Prediction overlay (red)", Image.fromarray(overlay))])
    if target is not None:
        panels.append(("Confusion", confusion_image(prediction, target)))

    height, width = prediction.shape
    scale = min(1.0, float(max_panel_size) / max(height, width))
    panel_width = max(160, int(round(width * scale)))
    panel_height = max(1, int(round(height * scale)))
    columns = 3 if target is not None else 2
    rows = 2
    label_height, margin, footer_height = 24, 10, 64
    figure = Image.new("RGB", (max(520, columns * (panel_width + margin) + margin),
                               rows * (panel_height + label_height + margin) + margin + footer_height), "white")
    draw = ImageDraw.Draw(figure)
    for index, (label, panel) in enumerate(panels):
        x = margin + (index % columns) * (panel_width + margin)
        y = margin + (index // columns) * (panel_height + label_height + margin)
        draw.text((x, y + 4), label, fill="black")
        interpolation = Image.Resampling.NEAREST if label in ("Ground truth", "Prediction", "Confusion") else Image.Resampling.BILINEAR
        panel = panel.resize((panel_width, panel_height), interpolation)
        figure.paste(panel, (x, y + label_height))

    footer_y = rows * (panel_height + label_height + margin) + margin
    draw.text((margin, footer_y), "Pair: " + pair_id, fill="black")
    if target is not None:
        labels = [("TP", "correct change"), ("FP", "false change"),
                  ("FN", "missed change"), ("TN", "correct unchanged")]
        for index, (code, description) in enumerate(labels):
            x = margin + (index % 2) * 250
            y = footer_y + 22 + (index // 2) * 18
            draw.rectangle((x, y, x + 12, y + 12), fill=CONFUSION_COLORS[code], outline=(100, 100, 100))
            draw.text((x + 18, y + 1), code + ": " + description, fill="black")
    else:
        draw.text((margin, footer_y + 24), "Red overlay: predicted change; no ground truth supplied.", fill="black")
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / (pair_id + ".png")
    figure.save(figure_path)
    result["figure"] = str(figure_path)
    return result
