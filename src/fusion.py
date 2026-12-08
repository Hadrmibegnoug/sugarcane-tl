"""
Feature fusion: the global-pooled feature vectors of two fine-tuned backbones
are concatenated, f = [f1 || f2], and a small classifier is trained on top.

The backbones are frozen (their best checkpoints from train.py are reused),
so features are extracted once, then only the fusion head is trained.

Usage:
    python src/fusion.py                       # picks the 2 best models automatically
    python src/fusion.py --runs efficientnetv2_full convnextv2_partial
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data import get_loaders
from evaluate import evaluate_and_save
from models import build_model
from train import CLASSES, set_seed


@torch.no_grad()
def extract(model, loader, device):
    """Global-pooled feature vector (before the classifier) for every image."""
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        f = model.forward_head(model.forward_features(x.to(device)), pre_logits=True)
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def pick_best_two(summary_csv):
    """Best run (by F1) of the two best *different* pretrained architectures."""
    df = pd.read_csv(summary_csv)
    df = df[~df["model"].isin(["scratch", "fusion"])].sort_values("f1", ascending=False)
    best = df.drop_duplicates("model").head(2)
    return [f"{r.model}_{r.strategy}" for r in best.itertuples()]


class FusionHead(nn.Module):
    def __init__(self, in_dim, num_classes, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, default=None,
                    help="two run folders, e.g. efficientnetv2_full convnextv2_partial")
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--splits", default="results/splits")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    args, _ = ap.parse_known_args()   # ignores train.py-only options passed by run_all.sh

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = args.runs or pick_best_two(os.path.join(os.path.dirname(args.runs_dir.rstrip("/")),
                                                   "summary.csv"))
    print("Fusion of:", runs)
    t0 = time.time()

    # ---- 1. extract features of train / val / test with each frozen backbone ----
    feats = {"train": [], "val": [], "test": []}
    labels, backbone_params = {}, 0
    for run in runs:
        name = run.rsplit("_", 1)[0]
        model, mean, std = build_model(name, len(CLASSES), pretrained=False)
        model.load_state_dict(torch.load(os.path.join(args.runs_dir, run, "best_model.pth"),
                                         map_location=device))
        model.to(device)
        backbone_params += sum(p.numel() for p in model.parameters())
        # eval transforms for every split (no augmentation: features computed once)
        loaders = get_loaders(args.splits, CLASSES, args.img_size, mean, std,
                              args.batch_size, args.workers)
        for split in feats:
            ld = loaders[split]
            if split == "train":   # same images, but without augmentation / shuffle
                ld = DataLoader(ld.dataset, args.batch_size, shuffle=False,
                                num_workers=args.workers)
                ld.dataset.transform = loaders["val"].dataset.transform
            f, y = extract(model, ld, device)
            feats[split].append(f)
            labels[split] = y
        print(f"  {run}: feature dim = {f.shape[1]}")
        del model
    X = {s: torch.cat(feats[s], dim=1) for s in feats}       # concatenation
    print("Fused feature dim:", X["train"].shape[1])

    # ---- 2. train the fusion classifier ----
    tl = DataLoader(TensorDataset(X["train"], labels["train"]), args.batch_size, shuffle=True)
    vl = DataLoader(TensorDataset(X["val"], labels["val"]), args.batch_size)
    te = DataLoader(TensorDataset(X["test"], labels["test"]), args.batch_size)
    head = FusionHead(X["train"].shape[1], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    out_dir = os.path.join(args.runs_dir, "fusion_" + "+".join(runs))
    os.makedirs(out_dir, exist_ok=True)
    history, best, bad = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        stats = {}
        for phase, loader in (("train", tl), ("val", vl)):
            head.train(phase == "train")
            tot, cor, n = 0.0, 0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                with torch.set_grad_enabled(phase == "train"):
                    out = head(x)
                    loss = crit(out, y)
                    if phase == "train":
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                tot += loss.item() * x.size(0)
                cor += (out.argmax(1) == y).sum().item()
                n += x.size(0)
            stats[phase] = (tot / n, cor / n)
        sched.step()
        history.append({"epoch": epoch, "train_loss": stats["train"][0],
                        "train_acc": stats["train"][1], "val_loss": stats["val"][0],
                        "val_acc": stats["val"][1]})
        print(f"Epoch {epoch:02d} | train acc {stats['train'][1]:.4f} | "
              f"val loss {stats['val'][0]:.4f} acc {stats['val'][1]:.4f}")
        if stats["val"][0] < best:
            best, bad = stats["val"][0], 0
            torch.save(head.state_dict(), os.path.join(out_dir, "best_head.pth"))
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping")
                break
    train_time = time.time() - t0
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    # ---- 3. test evaluation ----
    head.load_state_dict(torch.load(os.path.join(out_dir, "best_head.pth"), map_location=device))
    metrics = evaluate_and_save(head, te, device, CLASSES, out_dir, history)
    head_p = sum(p.numel() for p in head.parameters())
    metrics.update({
        "model": "fusion", "strategy": "fusion", "fused_runs": runs,
        "params_total_M": round((backbone_params + head_p) / 1e6, 2),
        "params_trainable_M": round(head_p / 1e6, 2),
        "train_time_min": round(train_time / 60, 2),
        "epochs_run": len(history),
        "note": "inference_ms_per_img measures the fusion head only (features precomputed)",
    })
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print({k: metrics[k] for k in ["accuracy", "precision", "recall", "f1", "auc"]})


if __name__ == "__main__":
    main()
