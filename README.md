# Sugarcane Leaf Disease Classification — Transfer Learning

Deep Learning module project (Master ISI S3). Classification of sugarcane leaf images
into 5 classes (Healthy, Mosaic, RedRot, Rust, Yellow) with pretrained CNNs
(EfficientNetV2, MobileNetV4, ConvNeXtV2, SENet), a CNN from scratch and feature fusion.
Strategies compared: feature extraction, partial fine-tuning, full fine-tuning.

## Dataset
Sugarcane Leaf Disease Dataset (Kaggle, N. Sankalana), derived from Daphal & Koli (2022),
Mendeley Data, doi:10.17632/9424skmnrk.1. The dataset is **not** stored in this repository:
download it from Kaggle and place it in `data/`.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Exploration and stratified split (70/15/15, seed 42):
```bash
python src/explore_split.py --data_dir data/ --out_dir results
```

2. Train one configuration (model x strategy):
```bash
python src/train.py --model efficientnetv2 --strategy partial
```
Models: `scratch`, `efficientnetv2`, `mobilenetv4`, `convnextv2`, `senet`.
Strategies: `fe` (feature extraction), `partial` (partial fine-tuning), `full` (full fine-tuning).

3. Run all 13 experiments with identical settings, then the feature fusion and Grad-CAM:
```bash
bash run_all.sh
```
Each run writes to `results/runs/<model>_<strategy>/`: best checkpoint, history,
metrics.json, learning curves, confusion matrix and ROC curves.

4. Separately (after training):
```bash
python src/fusion.py      # fusion of the 2 best architectures
python src/gradcam.py     # results/gradcam/gradcam_grid.png
```

On Kaggle (free GPU): open `sugarcane_tl_kaggle.ipynb`, enable GPU + Internet, add the dataset, and *Save & Run All*.

5. Stratified 5-fold cross-validation of the best configuration (test set kept aside):
```bash
python src/cross_validate.py --model senet --strategy full --batch_size 16 --precision fp32
```

## Project structure
```
data/        dataset (not versioned)
src/         source code
results/     figures, tables, CSV splits
paper/       LaTeX report
```