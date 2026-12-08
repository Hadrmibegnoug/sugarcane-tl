"""
Step 1 - Dataset exploration and stratified split.

What this script does:
  1. Finds the class folders automatically (Healthy, Mosaic, RedRot, Rust, Yellow).
  2. Counts images per class and detects corrupted / unreadable files.
  3. Collects image sizes (width x height).
  4. Makes a stratified split 70% train / 15% val / 15% test (seed 42).
     -> No image is copied: the split is saved as CSV files (path, label).
  5. Saves figures (class distribution, sample images) and a LaTeX table
     ready to paste into the report.

Usage:
    python src/explore_split.py --data_dir "path/to/dataset" --out_dir results
"""
import argparse
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # no window needed, figures are saved to files
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 42


def find_class_root(data_dir):
    """Return the folder whose sub-folders are the classes.
    Kaggle zips sometimes contain an extra top-level folder, so we go down
    until we find a folder whose sub-folders contain images."""
    for root, dirs, _ in os.walk(data_dir):
        dirs.sort()
        has_imgs = [
            d for d in dirs
            if any(os.path.splitext(f)[1].lower() in IMG_EXT
                   for f in os.listdir(os.path.join(root, d)))
        ]
        if len(has_imgs) >= 2:
            return root, has_imgs
    raise RuntimeError(f"No class folders with images found in {data_dir}")


def scan_images(class_root, classes):
    """List all images, check that each one opens correctly, record its size."""
    rows, corrupted = [], []
    for c in classes:
        folder = os.path.join(class_root, c)
        for f in sorted(os.listdir(folder)):
            if os.path.splitext(f)[1].lower() not in IMG_EXT:
                continue
            path = os.path.join(folder, f)
            try:
                with Image.open(path) as im:
                    im.verify()            # detects truncated / broken files
                with Image.open(path) as im:
                    w, h = im.size
                    mode = im.mode
                rows.append({"path": path, "label": c, "width": w,
                             "height": h, "mode": mode})
            except Exception as e:
                corrupted.append((path, str(e)))
    return pd.DataFrame(rows), corrupted


def stratified_split(df):
    """70/15/15 split, keeping the class proportions in every subset."""
    train, tmp = train_test_split(df, test_size=0.30, stratify=df["label"],
                                  random_state=SEED)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["label"],
                                 random_state=SEED)
    return train, val, test


def plot_distribution(counts, out_path):
    plt.figure(figsize=(6, 4))
    bars = plt.bar(counts.index, counts.values, color="#4C9F70")
    for b, v in zip(bars, counts.values):
        plt.text(b.get_x() + b.get_width() / 2, v, str(v),
                 ha="center", va="bottom", fontsize=9)
    plt.ylabel("Number of images")
    plt.title("Class distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_samples(df, classes, out_path, n=4):
    fig, axes = plt.subplots(len(classes), n, figsize=(2.2 * n, 2.2 * len(classes)))
    for i, c in enumerate(classes):
        sample = df[df["label"] == c].sample(min(n, (df["label"] == c).sum()),
                                             random_state=SEED)
        for j in range(n):
            ax = axes[i, j] if len(classes) > 1 else axes[j]
            ax.axis("off")
            if j < len(sample):
                ax.imshow(Image.open(sample.iloc[j]["path"]).convert("RGB"))
            if j == 0:
                ax.set_title(c, fontsize=10, loc="left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def latex_table(train, val, test, classes):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Classe & Total & Train & Val & Test\\", r"\midrule"]
    tr, va, te = (Counter(x["label"]) for x in (train, val, test))
    for c in classes:
        lines.append(f"{c} & {tr[c] + va[c] + te[c]} & {tr[c]} & {va[c]} & {te[c]} \\\\")
    lines += [r"\midrule",
              f"Total & {len(train) + len(val) + len(test)} & {len(train)} & "
              f"{len(val)} & {len(test)} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder of the Kaggle dataset")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    split_dir = os.path.join(args.out_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)

    class_root, classes = find_class_root(args.data_dir)
    print(f"Class folder : {class_root}")
    print(f"Classes ({len(classes)}): {classes}\n")

    df, corrupted = scan_images(class_root, classes)

    # ---- 1. counts ----
    counts = df["label"].value_counts().reindex(classes)
    print("Images per class:")
    print(counts.to_string())
    print(f"Total valid images : {len(df)}")
    ratio = counts.max() / counts.min()
    print(f"Imbalance ratio (max/min): {ratio:.2f}"
          + ("  -> imbalanced, consider class weights" if ratio > 1.5 else ""))

    # ---- 2. corrupted files ----
    print(f"\nCorrupted / unreadable files: {len(corrupted)}")
    for p, e in corrupted:
        print("  ", p, "->", e)

    # ---- 3. sizes and colour modes ----
    print("\nImage sizes (width x height), most frequent:")
    print((df["width"].astype(str) + "x" + df["height"].astype(str))
          .value_counts().head(5).to_string())
    print(f"Width  min/mean/max: {df.width.min()} / {df.width.mean():.0f} / {df.width.max()}")
    print(f"Height min/mean/max: {df.height.min()} / {df.height.mean():.0f} / {df.height.max()}")
    print("Colour modes:", {k: int(v) for k, v in df["mode"].value_counts().items()})

    # ---- 4. split ----
    train, val, test = stratified_split(df)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part[["path", "label"]].to_csv(os.path.join(split_dir, f"{name}.csv"), index=False)
    print(f"\nSplit -> train {len(train)} | val {len(val)} | test {len(test)}")
    print(f"CSV files saved in {split_dir}")

    # ---- 5. outputs for the report ----
    plot_distribution(counts, os.path.join(args.out_dir, "class_distribution.png"))
    plot_samples(df, classes, os.path.join(args.out_dir, "sample_images.png"))
    tex = latex_table(train, val, test, classes)
    with open(os.path.join(args.out_dir, "dataset_table.tex"), "w") as f:
        f.write(tex)
    df.to_csv(os.path.join(args.out_dir, "all_images.csv"), index=False)
    if corrupted:
        pd.DataFrame(corrupted, columns=["path", "error"]).to_csv(
            os.path.join(args.out_dir, "corrupted.csv"), index=False)
    print("\nLaTeX table (also saved in dataset_table.tex):\n")
    print(tex)


if __name__ == "__main__":
    main()
