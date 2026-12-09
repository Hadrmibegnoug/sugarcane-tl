"""
Train and evaluate one (model, strategy) configuration.

Examples:
    python src/train.py --model scratch
    python src/train.py --model efficientnetv2 --strategy fe
    python src/train.py --model convnextv2 --strategy partial
    python src/train.py --model senet --strategy full

Outputs in results/runs/<model>_<strategy>/:
    best_model.pth, history.csv, metrics.json,
    learning_curves.png, confusion_matrix.png, roc_curves.png
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from data import get_loaders
from evaluate import evaluate_and_save
from models import apply_strategy, build_model, count_params

CLASSES = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]
USE_AMP = True  # mixed precision (float16); set by --precision


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              freeze_bn=False):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    train = optimizer is not None
    model.train(train)
    if train and freeze_bn:
        # Feature extraction: the frozen backbone stays in eval mode so its
        # BatchNorm statistics are not modified; only the head is in train mode.
        model.eval()
        model.get_classifier().train()
    if train and isinstance(getattr(model, "norm_head", None),
                            nn.modules.batchnorm._BatchNorm):
        # MobileNetV4: this BatchNorm is applied to globally pooled 1x1 features.
        # With batch size 16 its batch statistics are too noisy and its running
        # variance collapses, which makes validation logits explode. It is kept
        # in inference mode (ImageNet statistics); its weights are still trained.
        model.norm_head.eval()
    total_loss, correct, n, n_loss, skipped = 0.0, 0, 0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="train" if train else "val"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda" and USE_AMP):
                out = model(x)
                loss = criterion(out.float(), y)
            if not torch.isfinite(loss):
                skipped += 1  # overflow in mixed precision: skip batch
                if train:
                    optimizer.zero_grad(set_to_none=True)
                continue
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            n_loss += x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    if skipped:
        print(f"  warning: {skipped} batch(es) skipped (non-finite loss)")
    return total_loss / max(n_loss, 1), correct / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["scratch", "efficientnetv2", "mobilenetv4", "convnextv2", "senet"])
    ap.add_argument("--strategy", default="full", choices=["fe", "partial", "full"],
                    help="ignored for the scratch model")
    ap.add_argument("--splits", default="results/splits")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lr_backbone", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--precision", default="amp", choices=["amp", "fp32"],
                    help="amp = mixed precision float16, fp32 = full precision")
    ap.add_argument("--no_pretrained", action="store_true", help="for quick tests only")
    args = ap.parse_args()
    global USE_AMP
    USE_AMP = args.precision == "amp"

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strategy = "none" if args.model == "scratch" else args.strategy
    run_name = f"{args.model}_{strategy}"
    out_dir = os.path.join(args.out, run_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Run: {run_name} | device: {device} | precision: {args.precision}")

    # ---- model + strategy ----
    model, mean, std = build_model(args.model, len(CLASSES), not args.no_pretrained)
    head_params, backbone_params = apply_strategy(model, args.model, strategy)
    model.to(device)
    total_p, trainable_p = count_params(model)
    print(f"Parameters: total {total_p/1e6:.2f} M | trainable {trainable_p/1e6:.2f} M")

    loaders = get_loaders(args.splits, CLASSES, args.img_size, mean, std,
                          args.batch_size, args.workers)

    # ---- optimiser: head lr 1e-3, fine-tuned backbone layers lr 1e-4 ----
    groups = [{"params": head_params, "lr": args.lr_head}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.lr_backbone})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and USE_AMP)

    # ---- training loop with early stopping on validation loss ----
    history, best_val, bad_epochs = [], float("inf"), 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device,
                                    optimizer, scaler, freeze_bn=strategy == "fe")
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}")
        if va_loss < best_val:
            best_val, bad_epochs = va_loss, 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pth"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break
    train_time = time.time() - t0
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    # ---- test evaluation with the best checkpoint ----
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_model.pth"),
                                     map_location=device))
    metrics = evaluate_and_save(model, loaders["test"], device, CLASSES, out_dir, history)
    metrics.update({
        "model": args.model, "strategy": strategy,
        "params_total_M": round(total_p / 1e6, 2),
        "params_trainable_M": round(trainable_p / 1e6, 2),
        "train_time_min": round(train_time / 60, 2),
        "epochs_run": len(history),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config": vars(args),
    })
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("config", "per_class")},
                     indent=2))


if __name__ == "__main__":
    main()
