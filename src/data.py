"""
Dataset and transforms. The split CSV files (path, label) are produced by
explore_split.py, so every model uses exactly the same images.
"""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


class LeafDataset(Dataset):
    def __init__(self, csv_path, classes, transform):
        self.df = pd.read_csv(csv_path)
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), self.class_to_idx[row["label"]]


def get_transforms(img_size, mean, std):
    # Training: augmentation (only on the training set)
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),                     # pixels -> [0, 1]
        T.Normalize(mean, std),           # (x - mean) / std
    ])
    # Validation / test: resize + normalisation only
    eval_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def get_loaders(split_dir, classes, img_size, mean, std, batch_size, workers=4):
    train_tf, eval_tf = get_transforms(img_size, mean, std)
    pin = torch.cuda.is_available()
    ds = {
        "train": LeafDataset(f"{split_dir}/train.csv", classes, train_tf),
        "val": LeafDataset(f"{split_dir}/val.csv", classes, eval_tf),
        "test": LeafDataset(f"{split_dir}/test.csv", classes, eval_tf),
    }
    g = torch.Generator().manual_seed(42)
    return {
        "train": DataLoader(ds["train"], batch_size, shuffle=True, num_workers=workers,
                            pin_memory=pin, generator=g, drop_last=False),
        "val": DataLoader(ds["val"], batch_size, shuffle=False, num_workers=workers,
                          pin_memory=pin),
        "test": DataLoader(ds["test"], batch_size, shuffle=False, num_workers=workers,
                           pin_memory=pin),
    }
