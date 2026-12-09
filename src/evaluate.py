"""
Test-set evaluation: metrics (accuracy, macro precision/recall/F1, AUC),
confusion matrix, ROC curves (one-vs-rest) and learning curves.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    n_imgs, t0 = 0, time.time()
    for x, y in loader:
        out = model(x.to(device))
        probs.append(torch.softmax(out.float(), 1).cpu())
        labels.append(y)
        n_imgs += x.size(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = (time.time() - t0) / n_imgs * 1000
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), ms_per_img


def plot_learning_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_acc"] for h in history], label="Train")
    ax[0].plot(ep, [h["val_acc"] for h in history], label="Validation")
    ax[0].set(title="Accuracy", xlabel="Epoch")
    ax[1].plot(ep, [h["train_loss"] for h in history], label="Train")
    ax[1].plot(ep, [h["val_loss"] for h in history], label="Validation")
    ax[1].set(title="Loss", xlabel="Epoch")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_confusion(cm, classes, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_roc(y_true, probs, classes, path):
    y_bin = label_binarize(y_true, classes=range(len(classes)))
    plt.figure(figsize=(5.5, 4.5))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"{c} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves (one-vs-rest)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def evaluate_and_save(model, loader, device, classes, out_dir, history):
    probs, y_true, ms_per_img = predict(model, loader, device)
    n_bad = int((~np.isfinite(probs)).any(axis=1).sum())
    if n_bad:
        print(f"  WARNING: {n_bad} test image(s) with NaN/inf predictions")
        probs = np.nan_to_num(probs, nan=1.0 / len(classes), posinf=1.0, neginf=0.0)
    y_pred = probs.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro",
                                                  zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    plot_learning_curves(history, os.path.join(out_dir, "learning_curves.png"))
    plot_confusion(cm, classes, os.path.join(out_dir, "confusion_matrix.png"))
    plot_roc(y_true, probs, classes, os.path.join(out_dir, "roc_curves.png"))
    np.save(os.path.join(out_dir, "test_probs.npy"), probs)
    report = classification_report(y_true, y_pred, target_names=classes,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "auc": round(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"), 4),
        "inference_ms_per_img": round(ms_per_img, 2),
        "nonfinite_predictions": n_bad,
        "confusion_matrix": cm.tolist(),
        "per_class": {c: {k: round(v, 4) for k, v in report[c].items()} for c in classes},
    }
