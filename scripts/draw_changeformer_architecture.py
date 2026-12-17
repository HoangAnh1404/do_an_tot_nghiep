"""Draw the project's real ChangeFormerV6 graph for LEVIR-CD, without Torch.

The decoder graph is drawn from the V6 source, not from stale stride comments.
Images are real, aligned dataset crops; the figure does not invent predictions.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[1]
INK = "#203047"
BLUE = "#3974ad"
PURPLE = "#8a60ac"
ORANGE = "#bf7930"
GRAY = "#677487"
TRAIN = "#b45c50"


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else WORKSPACE / path


def display_path(path):
    try:
        return str(path.relative_to(WORKSPACE))
    except ValueError:
        return str(path)


def read_stages(repo, patch_size):
    """Read literal V6 stage settings with AST; never import the model or CUDA."""
    source = repo / "models" / "ChangeFormer.py"
    module = ast.parse(source.read_text(encoding="utf-8-sig"))
    classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
    init = next(node for node in classes["ChangeFormerV6"].body
                if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    values, encoder_args = {}, {}
    for node in init.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Attribute):
            continue
        if target.attr in ("embed_dims", "depths"):
            values[target.attr] = ast.literal_eval(node.value)
        if target.attr == "Tenc_x2":
            encoder_args = {item.arg: item.value for item in node.value.keywords}
    kernel = ast.literal_eval(encoder_args["patch_size"])
    heads = ast.literal_eval(encoder_args["num_heads"])
    ratios = ast.literal_eval(encoder_args["sr_ratios"])
    enc_init = next(node for node in classes["EncoderTransformer_v3"].body
                    if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    embeds = {}
    for node in enc_init.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and target.attr in {
                    "patch_embed1", "patch_embed2", "patch_embed3", "patch_embed4"}:
                args = {item.arg: item.value for item in node.value.keywords}
                key = args["patch_size"]
                size = kernel if isinstance(key, ast.Name) and key.id == "patch_size" else ast.literal_eval(key)
                embeds[int(target.attr[-1])] = (size, ast.literal_eval(args["stride"]))
    stages, spatial = [], patch_size
    for index in range(4):
        size, stride = embeds[index + 1]
        spatial = (spatial + 2 * (size // 2) - size) // stride + 1
        stages.append({"stage": index + 1, "channels": values["embed_dims"][index],
                       "blocks": values["depths"][index], "heads": heads[index],
                       "sr_ratio": ratios[index], "kernel": size, "stride": stride,
                       "height": spatial, "width": spatial})
    return stages, source


def example_crop(root, folders, pair_id, patch_size):
    """Choose a positive fixed-grid crop only to illustrate the input/GT nodes."""
    if Path(pair_id).name != pair_id or pair_id in (".", ".."):
        raise ValueError("pair-id must be a filename stem")
    paths = {key: root / "val" / folders[key] / (pair_id + ".png")
             for key in ("a", "b", "label")}
    with Image.open(paths["a"]) as image:
        a = np.array(image.convert("RGB"))
    with Image.open(paths["b"]) as image:
        b = np.array(image.convert("RGB"))
    with Image.open(paths["label"]) as image:
        raw = np.array(image.convert("L"))
    mask = (raw > 0 if raw.max() <= 1 else raw >= 128).astype(np.uint8)
    if a.shape != b.shape or a.shape[:2] != mask.shape:
        raise ValueError("Illustration A, B and label must be aligned and have matching dimensions")
    height, width = mask.shape
    if min(height, width) < patch_size:
        raise ValueError("Illustration requires an unpadded patch")
    windows = [(y, x) for y in range(0, height - patch_size + 1, patch_size)
               for x in range(0, width - patch_size + 1, patch_size)]
    y, x = max(windows, key=lambda pos: mask[pos[0]:pos[0] + patch_size,
                                          pos[1]:pos[1] + patch_size].sum())
    crops = [array[y:y + patch_size, x:x + patch_size] for array in (a, b, mask)]
    return crops, {"split": "val", "pair_id": pair_id, "crop_yxhw": [y, x, patch_size, patch_size],
                   "selection": "most-positive nonoverlapping tile, for diagram illustration only",
                   "paths": {key: display_path(path) for key, path in paths.items()}}


def draw(stages, crops, sample, output_dir):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(20, 15.6))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.012, top=0.988)
    ax.set(xlim=(0, 20), ylim=(0, 15.6), aspect="equal")
    ax.axis("off")
    node_labels = []

    def label(x, y, value, size=13, color=INK, weight="normal", ha="center", **kwargs):
        return ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
                       ha=ha, va="center", zorder=5, **kwargs)

    def box(x, y, w, h, title, lines=(), face="#edf3fb", edge=BLUE,
            title_size=14, text_size=12.5):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.10",
                              facecolor=face, edgecolor=edge, linewidth=1.35, zorder=3)
        ax.add_patch(rect)
        texts = [label(x + w / 2, y + h - 0.27, title, title_size, weight="bold")]
        if lines:
            compact = h <= 1.3 and len(lines) > 1
            positions = np.linspace(y + h - (0.58 if compact else 0.68),
                                    y + (0.19 if compact else 0.23), len(lines))
            if len(lines) == 1:
                positions = [y + 0.24]
            texts.extend(label(x + w / 2, pos, line, text_size)
                         for pos, line in zip(positions, lines))
        node_labels.append((rect, texts))
        return rect

    def arrow(points, color=GRAY, dashed=False, width=1.5):
        if len(points) > 2:
            ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]],
                    color=color, linewidth=width, linestyle="--" if dashed else "-", zorder=2)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                    mutation_scale=14, linewidth=width, color=color,
                                    linestyle="--" if dashed else "-", zorder=2,
                                    shrinkA=1, shrinkB=2))

    def photo(array, x, y, w, h, grayscale=False):
        ax.imshow(array, extent=(x, x + w, y, y + h), origin="upper",
                  cmap="gray" if grayscale else None,
                  vmin=0 if grayscale else None, vmax=1 if grayscale else None,
                  interpolation="nearest", zorder=3)
        ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#b8c3cf", linewidth=1, zorder=4))

    label(0.45, 15.14, "ChangeFormerV6 · Phát hiện thay đổi công trình", 23, weight="bold", ha="left")
    label(0.45, 14.63, "LEVIR-CD  |  Hai ảnh RGB cùng khu vực  |  Patch 256 × 256  |  Nhãn 0 / 1", 14, ha="left", color=GRAY)

    # The paired arrows denote two separate calls to the same encoder, not a 6-channel input.
    frame = FancyBboxPatch((4.35, 10.6), 15.2, 3.45, boxstyle="round,pad=0.02,rounding_size=0.14",
                           facecolor="#f7f9fd", edgecolor="#bdcce0", linewidth=1.2, zorder=0)
    ax.add_patch(frame)
    label(11.95, 13.71, "ENCODER SIAMESE PHÂN CẤP — cùng trọng số θ cho A và B", 15, weight="bold", color=BLUE)
    photo(crops[0], 0.45, 12.15, 1.2, 1.2)
    photo(crops[1], 0.45, 10.70, 1.2, 1.2)
    label(1.90, 13.08, "A — trước thay đổi", 13, BLUE, "bold", ha="left")
    label(1.90, 12.77, "RGB · 256 × 256", 11.5, BLUE, ha="left")
    label(1.90, 11.64, "B — sau thay đổi", 13, PURPLE, "bold", ha="left")
    label(1.90, 11.33, "RGB · 256 × 256", 11.5, PURPLE, ha="left")
    label(2.05, 10.22, "Chuẩn hóa mỗi ảnh: (x/255 − 0,5) / 0,5", 11.7)
    label(2.05, 9.91, "Tensor A, B: [B, 3, 256, 256]", 11.7)

    lefts = [4.65 + 3.79 * index for index in range(4)]
    width = 3.12
    centers = [x + width / 2 for x in lefts]
    arrow([(1.65, 12.46), (4.02, 12.46), (4.02, 12.36), (lefts[0], 12.36)], BLUE)
    arrow([(1.65, 10.93), (4.02, 10.93), (4.02, 11.58), (lefts[0], 11.58)], PURPLE)
    for index, (x, center, stage) in enumerate(zip(lefts, centers, stages)):
        i, channels, spatial = index + 1, stage["channels"], stage["height"]
        box(x, 10.95, width, 2.25, "Stage {}".format(i), [
            "OverlapConv {}×{}, s={}".format(stage["kernel"], stage["kernel"], stage["stride"]),
            "{} Transformer blocks".format(stage["blocks"]),
            "F{}(A), F{}(B): C={} · {}×{}".format(i, i, channels, spatial, spatial),
            "heads={} · SR={}".format(stage["heads"], stage["sr_ratio"])], text_size=12)
        if index < 3:
            for y, color in [(12.36, BLUE), (11.58, PURPLE)]:
                arrow([(x + width, y), (lefts[index + 1], y)], color)
        arrow([(center, 10.95), (center, 9.85)])
        box(x, 9.0, width, 0.85, "MLP{} — dùng chung A/B".format(i),
            ["Linear {} → 256 / mỗi ảnh".format(channels)], face="#e8f5f5", edge="#3b9398", title_size=13)
        arrow([(center, 9.0), (center, 8.35)])
        label(center, 8.68, "P{}(A), P{}(B): 256 kênh".format(i, i), 11.3, color=GRAY,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        box(x, 7.30, width, 1.05, "Nối hai thời điểm → conv_diff", [
            "Concat: 256 + 256 = 512 kênh", "Δ{}: 512 → 256 kênh".format(i)],
            face="#fff3df", edge=ORANGE, title_size=12.4, text_size=11.7)
        arrow([(center, 7.30), (center, 6.60)], ORANGE)
        title = "D4 = Δ4" if i == 4 else "D{} = Δ{} + ↑D{}".format(i, i, i + 1)
        box(x, 5.75, width, 0.85, title, ["[B, 256, {}, {}]".format(spatial, spatial)],
            face="#fff0e5", edge=ORANGE, title_size=13.5)
        if index:
            arrow([(x, 6.15), (lefts[index - 1] + width, 6.15)], ORANGE)
            label((x + lefts[index - 1] + width) / 2, 6.78, "↑2, +", 11.5, ORANGE)
        arrow([(center, 5.75), (center, 4.90)])
        label(center, 5.31, "Bilinear ×{}".format(2 ** index) if index else "Giữ 64×64", 11.5, GRAY,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    box(4.65, 4.0, 14.49, 0.90,
        "FUSION ĐA MỨC: Resize D4, D3, D2 về 64×64, cùng D1 → Concat [B, 1024, 64, 64]",
        ["Conv 1×1 (1024 → 256) + BatchNorm → [B, 256, 64, 64]"], title_size=13.5, text_size=13)

    # The convolutions, rather than bilinear interpolation, restore the final full resolution.
    arrow([(4.65, 4.45), (4.05, 4.45), (4.05, 2.62), (4.65, 2.62)])
    box(lefts[0], 2.05, width, 1.15, "Khôi phục ×2", [
        "Deconv 4×4, s=2 + ResBlock", "[B, 256, 128, 128]"], face="#eff0fc", edge="#787fbc", text_size=11.8)
    box(lefts[1], 2.05, width, 1.15, "Khôi phục ×2", [
        "Deconv 4×4, s=2 + ResBlock", "[B, 256, 256, 256]"], face="#eff0fc", edge="#787fbc", text_size=11.8)
    box(lefts[2], 2.05, width, 1.15, "Logits cuối", [
        "Conv 3×3: 256 → 2", "[B, 2, 256, 256]"], face="#eaf3fb", edge=BLUE)
    box(lefts[3], 2.05, width, 1.15, "Mask thay đổi", [
        "Argmax theo 2 lớp", "0: không đổi · 1: thay đổi"], face="#e6f4e9", edge="#538c64", text_size=11.8)
    for index in range(3):
        arrow([(lefts[index] + width, 2.62), (lefts[index + 1], 2.62)])

    box(0.50, 7.83, 3.1, 1.65, "Hai nhánh Siamese", [
        "A và B được encode riêng.", "Cùng bộ trọng số θ.", "Giữ đặc trưng từng thời điểm."],
        face="#f7f9fc", edge="#b8c3cf", title_size=13.5, text_size=11.4)
    box(0.50, 5.62, 3.1, 1.65, "Adapter của dự án", [
        "Upstream tính thêm 4 đầu phụ.", "Chọn outputs[-1] (logits cuối).", "Loss chỉ dùng đầu ra cuối."],
        face="#f7f9fc", edge="#b8c3cf", title_size=13.5, text_size=11.2)
    box(0.50, 3.0, 3.1, 2.05, "Ký hiệu", [
        "B: batch · C: số kênh.", "Tensor ghi [B, C, H, W].", "↑: bilinear upsampling.",
        "Nét đứt: nhánh loss khi train."], face="#f7f9fc", edge="#b8c3cf", title_size=13.5, text_size=11.4)
    label(11.95, 3.58, "conv_diff = Conv 3×3 → ReLU → BN → Conv 3×3 → ReLU", 11.8, GRAY)

    photo(crops[2], 0.55, 0.55, 1.1, 1.1, grayscale=True)
    label(1.87, 1.50, "Nhãn thật LEVIR-CD", 12.5, INK, "bold", ha="left")
    label(1.87, 1.17, "M: [B, 256, 256], long", 11.8, ha="left")
    label(1.87, 0.84, "Đen = 0; trắng = 1", 11.8, ha="left")
    box(10.42, 0.48, 5.5, 0.87, "CrossEntropyLoss (logits cuối, M)",
        ["Không softmax trước loss · valid loại phần padding"],
        face="#fff0eb", edge=TRAIN, title_size=13.2, text_size=11.5)
    arrow([(centers[2], 2.05), (centers[2], 1.35)], TRAIN, dashed=True)
    arrow([(5.85, 0.91), (10.42, 0.91)], TRAIN, dashed=True)
    label(8.0, 1.20, "Giám sát khi huấn luyện", 11.6, TRAIN)
    label(17.55, 1.05, "Đầu ra suy luận\n[B, 256, 256]", 12.5, color="#538c64", linespacing=1.6)
    label(0.50, 0.17, "Ảnh và nhãn thật minh họa từ LEVIR-CD: {} · crop (y,x,h,w)={}.".format(
        sample["pair_id"], tuple(sample["crop_yxhw"])), 9.8, GRAY, ha="left")

    # Check that every node's labels are inside its box before exporting.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for rect, texts in node_labels:
        bounds = rect.get_window_extent(renderer).expanded(1.005, 1.03)
        for text in texts:
            actual = text.get_window_extent(renderer)
            if not (bounds.x0 <= actual.x0 and bounds.x1 >= actual.x1 and
                    bounds.y0 <= actual.y0 and bounds.y1 >= actual.y1):
                raise ValueError("Node text extends outside its box: " + text.get_text())
    paths = []
    for suffix in ("png", "svg", "pdf"):
        path = output_dir / ("changeformer_v6_levir_architecture." + suffix)
        fig.savefig(path, dpi=220 if suffix == "png" else 300, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/changeformer_levir_train.json")
    parser.add_argument("--pair-id", default="val_1")
    parser.add_argument("--output-dir", default="figures/changeformer_levir_architecture")
    args = parser.parse_args(argv)
    config_path = resolve_path(args.config)
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if (cfg["model"]["name"] != "changeformer_v6" or cfg["model"]["embed_dim"] != 256
            or cfg["model"]["n_class"] != 2 or cfg["data"]["patch_size"] != 256):
        raise ValueError("This publication figure describes V6, embed_dim=256, n_class=2 and patch=256")
    if cfg["data"]["mean"] != [0.5] * 3 or cfg["data"]["std"] != [0.5] * 3:
        raise ValueError("The normalization printed in this figure requires mean/std=0.5")
    if cfg["data"].get("kind") != "LEVIR-CD" or "label" not in cfg["data"]["folders"]:
        raise ValueError("This figure requires LEVIR-CD with a single binary label folder")
    if cfg.get("loss", {}).get("name", "ce") != "ce":
        raise ValueError("The training branch in this figure describes cross entropy")
    if cfg.get("eval", {}).get("threshold", 0.5) != 0.5 or cfg.get("eval", {}).get("threshold_file"):
        raise ValueError("The argmax inference branch requires the default threshold=0.5")
    stages, source = read_stages(resolve_path(cfg["model"]["repo"]), 256)
    crops, sample = example_crop(resolve_path(cfg["data"]["root"]), cfg["data"]["folders"], args.pair_id, 256)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = draw(stages, crops, sample, output_dir)
    metadata = {"model": "ChangeFormerV6", "dataset": "LEVIR-CD", "config": str(config_path),
                "patch_size": 256, "tensor_order": "B,C,H,W", "embedding_dim": 256,
                "classes": {"0": "no building change", "1": "building change"},
                "encoder_stages": stages, "shared_encoder": True, "shared_per_scale_projection": True,
                "difference": "projection each image -> channel concat -> learned conv_diff",
                "top_down": ["D4=delta4", "D3=delta3+up2(D4)", "D2=delta2+up2(D3)", "D1=delta1+up2(D2)"],
                "auxiliary_outputs_used_for_loss": False, "final_logits": ["B", 2, 256, 256],
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "illustration": sample, "files": [str(path) for path in paths],
                "verification": "Source inspection and AST settings; figure only, no training or forward pass."}
    metadata_path = output_dir / "architecture.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": [str(path) for path in paths] + [str(metadata_path)],
                      "encoder_stages": stages}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
