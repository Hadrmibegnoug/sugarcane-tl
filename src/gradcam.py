"""
Grad-CAM interpretability: for the best run of each model, show where the
network looks when it classifies test images of every class.

Output: results/gradcam/gradcam_grid.png
        rows = classes, columns = original image + one heatmap per model

Usage:
    python src/gradcam.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from data import get_transforms
from models import build_model
from train import CLASSES

MODEL_LABEL = {"scratch": "CNN scratch", "efficientnetv2": "EfficientNetV2",
               "mobilenetv4": "MobileNetV4", "convnextv2": "ConvNeXtV2", "senet": "SENet"}


def target_layer(model, name):
    """Last convolutional block of each architecture."""
    return {
        "scratch": lambda m: m.features[-1],
        "efficientnetv2": lambda m: m.conv_head,
        "mobilenetv4": lambda m: m.blocks[-1],
        "convnextv2": lambda m: m.stages[-1],
        "senet": lambda m: m.layer4[-1],
    }[name](model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--splits", default="results/splits")
    ap.add_argument("--out", default="results/gradcam")
    ap.add_argument("--img_size", type=int, default=224)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # best run (by F1) of each model, from summary.csv
    summ = pd.read_csv(os.path.join(os.path.dirname(args.runs_dir.rstrip("/")), "summary.csv"))
    summ = summ[summ["model"] != "fusion"].sort_values("f1", ascending=False)
    best_runs = [(r.model, f"{r.model}_{r.strategy}") for r in
                 summ.drop_duplicates("model").itertuples()]
    order = ["scratch", "efficientnetv2", "mobilenetv4", "convnextv2", "senet"]
    best_runs.sort(key=lambda t: order.index(t[0]))
    print("Runs used:", [r for _, r in best_runs])

    # one test image per class (fixed seed)
    test = pd.read_csv(os.path.join(args.splits, "test.csv"))
    samples = [test[test.label == c].sample(1, random_state=0).iloc[0] for c in CLASSES]
    raw = [Image.open(s.path).convert("RGB").resize((args.img_size, args.img_size))
           for s in samples]
    rgb = [np.asarray(im, dtype=np.float32) / 255.0 for im in raw]

    cols = 1 + len(best_runs)
    fig, axes = plt.subplots(len(CLASSES), cols, figsize=(2.3 * cols, 2.3 * len(CLASSES)))
    for i, c in enumerate(CLASSES):
        axes[i, 0].imshow(rgb[i])
        axes[i, 0].set_ylabel(c, fontsize=10)
    axes[0, 0].set_title("Original", fontsize=10)

    for j, (name, run) in enumerate(best_runs, start=1):
        model, mean, std = build_model(name, len(CLASSES), pretrained=False)
        model.load_state_dict(torch.load(os.path.join(args.runs_dir, run, "best_model.pth"),
                                         map_location=device))
        model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(True)      # Grad-CAM needs gradients even if frozen
        _, eval_tf = get_transforms(args.img_size, mean, std)
        cam = GradCAM(model=model, target_layers=[target_layer(model, name)])
        for i, s in enumerate(samples):
            x = eval_tf(Image.open(s.path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(x).argmax(1).item()
            # heatmap for the TRUE class
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(i)])[0]
            axes[i, j].imshow(show_cam_on_image(rgb[i], heat, use_rgb=True))
            ok = "✓" if pred == i else f"✗ {CLASSES[pred]}"
            axes[i, j].text(3, 18, ok, color="white", fontsize=8,
                            bbox=dict(facecolor="black", alpha=0.5, pad=1))
        axes[0, j].set_title(MODEL_LABEL[name], fontsize=10)
        del cam, model

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    path = os.path.join(args.out, "gradcam_grid.png")
    plt.savefig(path, dpi=200)
    print("Saved", path)


if __name__ == "__main__":
    main()
