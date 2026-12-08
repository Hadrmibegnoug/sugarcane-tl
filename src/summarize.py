"""
Collect metrics.json of all runs into one table (CSV + LaTeX for the report).

Usage:
    python src/summarize.py --runs results/runs
"""
import argparse
import glob
import json
import os

import pandas as pd

STRAT_FR = {"none": "--", "fe": "Extraction de caract.", "partial": "FT partiel",
            "full": "FT complet", "fusion": "Concaténation"}
ORDER = ["scratch", "efficientnetv2", "mobilenetv4", "convnextv2", "senet", "fusion"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    args = ap.parse_args()

    rows = []
    for f in glob.glob(os.path.join(args.runs, "*", "metrics.json")):
        m = json.load(open(f))
        rows.append({k: m[k] for k in ["model", "strategy", "accuracy", "precision",
                                       "recall", "f1", "auc", "params_total_M",
                                       "params_trainable_M", "train_time_min",
                                       "inference_ms_per_img", "epochs_run"]})
    df = pd.DataFrame(rows)
    S_ORDER = ["none", "fe", "partial", "full", "fusion"]
    df["o1"] = df["model"].map(lambda m: ORDER.index(m) if m in ORDER else 99)
    df["o2"] = df["strategy"].map(lambda s: S_ORDER.index(s) if s in S_ORDER else 99)
    df = df.sort_values(["o1", "o2"]).drop(columns=["o1", "o2"])
    df.to_csv(os.path.join(os.path.dirname(args.runs.rstrip("/")), "summary.csv"), index=False)
    print(df.to_string(index=False))

    lines = []
    for _, r in df.iterrows():
        lines.append(f"{r.model} & {STRAT_FR.get(r.strategy, r.strategy)} & "
                     f"{r.accuracy*100:.2f} & {r.precision*100:.2f} & {r.recall*100:.2f} & "
                     f"{r.f1*100:.2f} & {r.auc:.4f} & {r.params_total_M:.1f}\\,M & "
                     f"{r.train_time_min:.1f} min \\\\")
    tex = "\n".join(lines)
    with open(os.path.join(os.path.dirname(args.runs.rstrip("/")), "summary_table.tex"), "w") as f:
        f.write(tex)
    print("\nLaTeX rows (summary_table.tex):\n" + tex)
    best = df.loc[df["f1"].idxmax()]
    print(f"\nBest F1: {best.model} / {best.strategy} -> {best.f1:.4f}")


if __name__ == "__main__":
    main()
