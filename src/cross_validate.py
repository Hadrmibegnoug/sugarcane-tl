"""
Stratified 5-fold cross-validation of one configuration (default: SENet, full fine-tuning).

- The TEST set (results/splits/test.csv, 379 images) is never touched.
- Train + validation images (2,142) are merged and split into 5 stratified folds.
- For each fold k: train on the 4 other folds, validate (early stopping) on fold k,
  then evaluate on the fixed test set. Training is done by src/train.py with
  exactly the same settings as the other experiments.
- Results: mean +/- standard deviation over the 5 folds.

Usage:
    python src/cross_validate.py --model senet --strategy full --batch_size 16 --precision fp32
Outputs:
    results/cv/<model>_<strategy>/fold_k/...   (one training per fold)
    results/cv/<model>_<strategy>/cv_summary.csv and cv_summary.json
"""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="senet")
    ap.add_argument("--strategy", default="full")
    ap.add_argument("--splits", default="results/splits")
    ap.add_argument("--out", default="results/cv")
    ap.add_argument("--folds", type=int, default=5)
    args, train_args = ap.parse_known_args()   # other options are passed to train.py

    run = f"{args.model}_{'none' if args.model == 'scratch' else args.strategy}"
    root = os.path.join(args.out, run)
    os.makedirs(root, exist_ok=True)

    # 1. merge train + val (the test set stays aside)
    pool = pd.concat([pd.read_csv(os.path.join(args.splits, "train.csv")),
                      pd.read_csv(os.path.join(args.splits, "val.csv"))], ignore_index=True)
    test_csv = os.path.join(args.splits, "test.csv")
    print(f"Cross-validation of {run}: {len(pool)} images in {args.folds} folds, "
          f"fixed test set = {len(pd.read_csv(test_csv))} images")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    rows = []
    for k, (tr_idx, va_idx) in enumerate(skf.split(pool, pool["label"]), start=1):
        fold_dir = os.path.join(root, f"fold_{k}")
        split_dir = os.path.join(fold_dir, "splits")
        os.makedirs(split_dir, exist_ok=True)
        pool.iloc[tr_idx].to_csv(os.path.join(split_dir, "train.csv"), index=False)
        pool.iloc[va_idx].to_csv(os.path.join(split_dir, "val.csv"), index=False)
        pd.read_csv(test_csv).to_csv(os.path.join(split_dir, "test.csv"), index=False)

        metrics_file = os.path.join(fold_dir, run, "metrics.json")
        if not os.path.exists(metrics_file):          # allows resuming after a stop
            print(f"\n===== Fold {k}/{args.folds}: train {len(tr_idx)} | val {len(va_idx)} =====",
                  flush=True)
            cmd = [sys.executable, "src/train.py", "--model", args.model,
                   "--strategy", args.strategy, "--splits", split_dir, "--out", fold_dir] + train_args
            subprocess.run(cmd, check=True)
        else:
            print(f"Fold {k}: already done, skipped")

        m = json.load(open(metrics_file))
        hist = pd.read_csv(os.path.join(fold_dir, run, "history.csv"))
        best = hist.loc[hist["val_loss"].idxmin()]     # checkpoint kept by train.py
        rows.append({"fold": k, "val_accuracy": best["val_acc"], "best_epoch": int(best["epoch"]),
                     "test_accuracy": m["accuracy"], "test_precision": m["precision"],
                     "test_recall": m["recall"], "test_f1": m["f1"], "test_auc": m["auc"],
                     "train_time_min": m["train_time_min"]})

    # 2. mean +/- std over the folds
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("fold", "best_epoch")]
    summary = {c: {"mean": round(df[c].mean(), 4), "std": round(df[c].std(ddof=1), 4)} for c in cols}
    df.to_csv(os.path.join(root, "cv_summary.csv"), index=False)
    json.dump({"run": run, "folds": args.folds, "per_fold": rows, "summary": summary},
              open(os.path.join(root, "cv_summary.json"), "w"), indent=2)

    print("\n" + df.to_string(index=False))
    print(f"\n{run} - {args.folds}-fold cross-validation (mean +/- std):")
    for c in cols:
        scale = 1 if c in ("test_auc", "train_time_min") else 100
        print(f"  {c:16s}: {summary[c]['mean'] * scale:.2f} +/- {summary[c]['std'] * scale:.2f}")


if __name__ == "__main__":
    main()