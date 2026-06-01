#!/usr/bin/env python
"""
Display pneumonia detection results with an overfitting check.

Usage:
    python show_results.py
"""

import os
import sys
import argparse

import matplotlib
import pandas as pd


RESULTS_FILE = "results.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Show saved pneumonia detection results")
    parser.add_argument("--show", action="store_true", help="open plot windows for saved images")
    return parser.parse_args()


def status_from_gap(gap):
    if gap <= 0.05:
        return "No overfitting"
    if gap <= 0.12:
        return "Mild gap"
    return "High gap - review"


args = parse_args()
if not args.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("\n" + "=" * 90)
print("PNEUMONIA DETECTION - MODEL COMPARISON AND RELIABILITY CHECK")
print("=" * 90 + "\n")

if not os.path.exists(RESULTS_FILE):
    print("ERROR: results.csv not found")
    print("-" * 90)
    print("Run training/evaluation first:")
    print("  python train_ensemble_models.py --epochs 8 --no-show")
    print("Then display the saved results:")
    print("  python show_results.py")
    print("-" * 90 + "\n")
    sys.exit(1)

df = pd.read_csv(RESULTS_FILE)
print(f"Loaded saved metrics from {RESULTS_FILE}\n")

enriched_results = False
if "Generalization Gap" not in df.columns and {"Train Acc", "Test Acc"}.issubset(df.columns):
    df["Generalization Gap"] = df["Train Acc"] - df["Test Acc"]
    enriched_results = True

if "Overfitting Status" not in df.columns and "Generalization Gap" in df.columns:
    df["Overfitting Status"] = df["Generalization Gap"].apply(status_from_gap)
    enriched_results = True

sort_cols = [col for col in ["Test F1", "Test Acc"] if col in df.columns]
if sort_cols:
    df = df.sort_values(sort_cols, ascending=False).reset_index(drop=True)

if enriched_results:
    df.to_csv(RESULTS_FILE, index=False)
    print("Updated results.csv with generalization-gap and overfitting-status columns.\n")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", None)

print("=" * 180)
print("COMPREHENSIVE METRICS")
print("=" * 180)
print(df.to_string(index=False))
print("=" * 180 + "\n")

print("-" * 90)
print("SUMMARY")
print("-" * 90)

if "Test Acc" in df.columns:
    best_acc_idx = df["Test Acc"].idxmax()
    row = df.loc[best_acc_idx]
    print(f"Best Test Accuracy : {row['Model']:20s} -> Acc={row['Test Acc']:.4f}")

if "Test F1" in df.columns:
    best_f1_idx = df["Test F1"].idxmax()
    row = df.loc[best_f1_idx]
    print(f"Best Test F1-score : {row['Model']:20s} -> F1={row['Test F1']:.4f}")

if "Test Rec" in df.columns:
    best_rec_idx = df["Test Rec"].idxmax()
    row = df.loc[best_rec_idx]
    print(f"Best Test Recall   : {row['Model']:20s} -> Recall={row['Test Rec']:.4f}")

if "Generalization Gap" in df.columns:
    reliable = df[df["Generalization Gap"] <= 0.05]
    if not reliable.empty:
        best_reliable = reliable.sort_values(["Test F1", "Test Acc"], ascending=False).iloc[0]
        print(
            f"Most reliable high performer: {best_reliable['Model']:20s} "
            f"-> gap={best_reliable['Generalization Gap']:.4f}, "
            f"status={best_reliable['Overfitting Status']}"
        )
    else:
        smallest_gap = df.loc[df["Generalization Gap"].idxmin()]
        print(
            f"Smallest train-test gap: {smallest_gap['Model']:20s} "
            f"-> gap={smallest_gap['Generalization Gap']:.4f}, "
            f"status={smallest_gap['Overfitting Status']}"
        )

print("-" * 90 + "\n")

cm_files = sorted([f for f in os.listdir(".") if f.startswith("cm_") and f.endswith(".png")])
history_files = sorted([f for f in os.listdir(".") if f.startswith("history_") and f.endswith(".png")])

if cm_files:
    print(f"Found {len(cm_files)} confusion matrix image(s):")
    for i, fname in enumerate(cm_files, 1):
        print(f"  {i}. {fname}")
else:
    print("No confusion matrix images found.")

if history_files:
    print(f"\nFound {len(history_files)} training history plot(s):")
    for i, fname in enumerate(history_files, 1):
        print(f"  {i}. {fname}")

if args.show:
    for fname in cm_files + history_files:
        try:
            img = plt.imread(fname)
            plt.figure(figsize=(8, 6))
            plt.imshow(img)
            plt.axis("off")
            title = fname.replace(".png", "").replace("_", " ").upper()
            plt.title(title, fontsize=13, fontweight="bold", pad=16)
            plt.tight_layout()
            plt.show()
        except Exception as exc:
            print(f"Could not display {fname}: {exc}")
else:
    print("\nPlot windows are disabled by default. Use --show to open images interactively.")

print("\n" + "=" * 90)
print("END OF RESULTS DISPLAY")
print("=" * 90 + "\n")
