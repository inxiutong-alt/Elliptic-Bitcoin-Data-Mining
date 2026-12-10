#!/usr/bin/env python3
"""
Phase 6: Temporal Performance & Distribution-Shift Diagnostics
==============================================================

This script performs post-hoc diagnostics only. It DOES NOT train models,
change thresholds, tune hyperparameters, or rerun the frozen final test.

Inputs
------
1) Processed node table containing:
   - one time-step column (default: time_step)
   - one label column (default: label)
   - the 165 numeric transaction features

2) Optional per-time-step model metrics CSV containing:
   - time_step
   - A0_AP, A3_AP, A0_ROC_AUC, A3_ROC_AUC
   or the equivalent columns specified through command-line options.

Label handling
--------------
By default, common Elliptic encodings are recognized:
  illicit: 1, "1", "Illicit", "illicit"
  licit:   2, "2", "Licit", "licit"
  unknown: "unknown", "Unknown", "unknown/NA", "NA", "0"
If your processed data uses a different encoding, explicitly set
--illicit-values, --licit-values, and --unknown-values.

Outputs
-------
outputs/phase6/
  label_distribution.csv
  feature_shift_summary.csv
  feature_shift_top_features.csv
  figures/label_distribution.png
  figures/feature_shift_top_features.png
  figures/temporal_AP.png                  (if metrics CSV supplied)
  figures/temporal_ROC_AUC.png             (if metrics CSV supplied)

Example
-------
python phase6_temporal_diagnostics.py \
  --nodes data/processed/nodes.csv \
  --metrics outputs/phase1_10/final_test_metrics_by_time_step.csv \
  --time-col time_step \
  --label-col label

For large CSV files, install pandas/numpy/matplotlib:
  pip install pandas numpy matplotlib
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--nodes", required=True, help="Processed nodes CSV file.")
    p.add_argument(
        "--metrics", default=None, help="Optional final_test_metrics_by_time_step.csv."
    )
    p.add_argument(
        "--output-dir",
        default="outputs/phase6",
        help="Output directory (default: outputs/phase6).",
    )
    p.add_argument("--time-col", default="time_step")
    p.add_argument("--label-col", default="label")
    p.add_argument(
        "--id-col",
        default=None,
        help="Optional node ID column to exclude from features.",
    )
    p.add_argument(
        "--illicit-values",
        default="1,illicit",
        help='Comma-separated illicit labels (default: "1,illicit").',
    )
    p.add_argument(
        "--licit-values",
        default="2,licit",
        help='Comma-separated licit labels (default: "2,licit").',
    )
    p.add_argument(
        "--unknown-values",
        default="0,unknown,na,n/a,unknown/na",
        help='Comma-separated unknown labels (default: "0,unknown,na,n/a,unknown/na").',
    )
    p.add_argument("--train-start", type=int, default=1)
    p.add_argument("--train-end", type=int, default=34)
    p.add_argument("--early-start", type=int, default=35)
    p.add_argument("--early-end", type=int, default=42)
    p.add_argument("--late-start", type=int, default=43)
    p.add_argument("--late-end", type=int, default=49)
    p.add_argument("--top-n", type=int, default=20)
    p.add_argument("--metrics-time-col", default="time_step")
    p.add_argument("--a0-ap-col", default="A0_AP")
    p.add_argument("--a3-ap-col", default="A3_AP")
    p.add_argument("--a0-auc-col", default="A0_ROC_AUC")
    p.add_argument("--a3-auc-col", default="A3_ROC_AUC")
    return p.parse_args()


def split_values(raw: str) -> set[str]:
    return {x.strip().lower() for x in raw.split(",") if x.strip()}


def normalize_label(value) -> str:
    if pd.isna(value):
        return "unknown"
    return str(value).strip().lower()


def classify_labels(series: pd.Series, args: argparse.Namespace) -> pd.Series:
    illicit = split_values(args.illicit_values)
    licit = split_values(args.licit_values)
    unknown = split_values(args.unknown_values)

    normalized = series.map(normalize_label)
    overlap = (illicit & licit) | (illicit & unknown) | (licit & unknown)
    if overlap:
        raise ValueError(f"Label encodings overlap: {sorted(overlap)}")

    def map_one(v: str) -> str:
        if v in illicit:
            return "Illicit"
        if v in licit:
            return "Licit"
        if v in unknown:
            return "Unknown"
        return "Unmapped"

    return normalized.map(map_one)


def period_name(t: int, args: argparse.Namespace) -> str:
    if args.train_start <= t <= args.train_end:
        return "Training (T1-T34)"
    if args.early_start <= t <= args.early_end:
        return "Earlier test (T35-T42)"
    if args.late_start <= t <= args.late_end:
        return "Later test (T43-T49)"
    return "Outside configured periods"


def make_label_distribution(
    df: pd.DataFrame, args: argparse.Namespace, out_dir: Path
) -> pd.DataFrame:
    tmp = df[[args.time_col, args.label_col]].copy()
    tmp[args.time_col] = pd.to_numeric(tmp[args.time_col], errors="coerce")
    tmp = tmp.dropna(subset=[args.time_col])
    tmp[args.time_col] = tmp[args.time_col].astype(int)
    tmp["label_group"] = classify_labels(tmp[args.label_col], args)

    counts = tmp.groupby([args.time_col, "label_group"]).size().unstack(fill_value=0)
    for col in ["Illicit", "Licit", "Unknown", "Unmapped"]:
        if col not in counts:
            counts[col] = 0
    counts = counts[["Illicit", "Licit", "Unknown", "Unmapped"]]
    counts["known_count"] = counts["Illicit"] + counts["Licit"]
    counts["all_count"] = counts[["Illicit", "Licit", "Unknown", "Unmapped"]].sum(
        axis=1
    )
    counts["illicit_ratio_among_known"] = np.where(
        counts["known_count"] > 0, counts["Illicit"] / counts["known_count"], np.nan
    )
    counts["unknown_ratio_all"] = np.where(
        counts["all_count"] > 0, counts["Unknown"] / counts["all_count"], np.nan
    )
    counts["period"] = [period_name(int(t), args) for t in counts.index]
    counts = counts.reset_index().rename(columns={args.time_col: "time_step"})
    counts.to_csv(out_dir / "label_distribution.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(11, 6))
    x = counts["time_step"]
    bottom = np.zeros(len(counts))
    for col, label in [
        ("Licit", "Known Licit"),
        ("Illicit", "Known Illicit"),
        ("Unknown", "Unknown"),
        ("Unmapped", "Unmapped labels"),
    ]:
        vals = counts[col].to_numpy()
        ax1.bar(x, vals, bottom=bottom, label=label)
        bottom += vals

    ax1.axvline(args.early_end + 0.5, linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Time step")
    ax1.set_ylabel("Number of transactions")
    ax1.set_xticks(x)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        counts["illicit_ratio_among_known"] * 100,
        marker="o",
        linewidth=2,
        label="Illicit ratio among known labels",
    )
    ax2.set_ylabel("Illicit proportion among known labels (%)")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax1.set_title("Label Distribution Across Time Steps")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "label_distribution.png", dpi=220)
    plt.close(fig)
    return counts


def numeric_feature_columns(df: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    excluded = {args.time_col, args.label_col}
    if args.id_col:
        excluded.add(args.id_col)
    excluded.update({"node_idx", "txId", "tx_id", "transaction_id"})
    cols = []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    if not cols:
        raise ValueError(
            "No numeric feature columns found after excluding ID/time/label."
        )
    return cols


def standardized_mean_difference(reference: pd.Series, comparison: pd.Series) -> float:
    """Absolute standardized mean difference using pooled sample SD."""
    a = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(comparison, errors="coerce").dropna().to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0 if np.mean(a) == np.mean(b) else np.inf
    return float((np.mean(b) - np.mean(a)) / pooled)


def make_feature_shift(
    df: pd.DataFrame, args: argparse.Namespace, out_dir: Path
) -> pd.DataFrame:
    work = df.copy()
    work[args.time_col] = pd.to_numeric(work[args.time_col], errors="coerce")
    work = work.dropna(subset=[args.time_col])
    work[args.time_col] = work[args.time_col].astype(int)

    features = numeric_feature_columns(work, args)
    train = work[work[args.time_col].between(args.train_start, args.train_end)]
    early = work[work[args.time_col].between(args.early_start, args.early_end)]
    late = work[work[args.time_col].between(args.late_start, args.late_end)]

    if train.empty or early.empty or late.empty:
        raise ValueError(
            "At least one comparison period is empty. Check time-step values "
            "and the configured period boundaries."
        )

    rows = []
    for feature in features:
        tr = pd.to_numeric(train[feature], errors="coerce")
        er = pd.to_numeric(early[feature], errors="coerce")
        lr = pd.to_numeric(late[feature], errors="coerce")
        rows.append(
            {
                "feature": feature,
                "train_mean": tr.mean(),
                "early_test_mean": er.mean(),
                "late_test_mean": lr.mean(),
                "train_std": tr.std(),
                "early_test_std": er.std(),
                "late_test_std": lr.std(),
                "smd_early_vs_train": standardized_mean_difference(tr, er),
                "smd_late_vs_train": standardized_mean_difference(tr, lr),
                "abs_smd_early_vs_train": abs(standardized_mean_difference(tr, er)),
                "abs_smd_late_vs_train": abs(standardized_mean_difference(tr, lr)),
                "train_nonmissing": int(tr.notna().sum()),
                "early_nonmissing": int(er.notna().sum()),
                "late_nonmissing": int(lr.notna().sum()),
            }
        )

    summary = pd.DataFrame(rows)
    summary["max_abs_smd"] = summary[
        ["abs_smd_early_vs_train", "abs_smd_late_vs_train"]
    ].max(axis=1)
    summary = summary.sort_values("max_abs_smd", ascending=False)
    summary.to_csv(out_dir / "feature_shift_summary.csv", index=False)

    top = summary.head(args.top_n).copy()
    top.to_csv(out_dir / "feature_shift_top_features.csv", index=False)

    plot_df = top.sort_values("max_abs_smd", ascending=True)
    y = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(10, max(6, 0.35 * len(plot_df))))
    ax.barh(
        y - 0.18,
        plot_df["abs_smd_early_vs_train"],
        height=0.35,
        label="Earlier test vs training",
    )
    ax.barh(
        y + 0.18,
        plot_df["abs_smd_late_vs_train"],
        height=0.35,
        label="Later test vs training",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature"])
    ax.set_xlabel("Absolute standardized mean difference (|SMD|)")
    ax.set_title(f"Top {len(plot_df)} Features with Largest Distribution Differences")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "feature_shift_top_features.png", dpi=220)
    plt.close(fig)
    return summary


def find_metric_column(
    df: pd.DataFrame, requested: str, candidates: Iterable[str]
) -> str:
    if requested in df.columns:
        return requested
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Cannot find metric column '{requested}'. Available columns: {list(df.columns)}"
    )


def make_temporal_metric_plots(
    metrics_path: str, args: argparse.Namespace, out_dir: Path
) -> None:
    """
    Supports both:
      A) wide format: A0_AP, A3_AP, A0_ROC_AUC, A3_ROC_AUC
      B) long format: model, time_step, average_precision, roc_auc
    """
    m = pd.read_csv(metrics_path)

    # The project's current final_test_metrics_by_time_step.csv uses long format.
    if {"model", "time_step", "average_precision", "roc_auc"}.issubset(m.columns):
        m["time_step"] = pd.to_numeric(m["time_step"], errors="coerce")
        m = m.dropna(subset=["time_step"]).copy()
        m["model_norm"] = m["model"].astype(str).str.lower()

        def select_model(token: str) -> pd.DataFrame:
            selected = m[m["model_norm"].str.contains(token, regex=False)].copy()
            if selected.empty:
                raise ValueError(
                    f"Cannot identify {token.upper()} rows in model column. "
                    f"Observed model values: {sorted(m['model'].astype(str).unique())}"
                )
            return selected.sort_values("time_step")

        model_frames = {
            "A0 (165 features)": select_model("a0"),
            "A3 (355 features)": select_model("a3"),
        }

        metric_specs = [
            (
                "average_precision",
                "AP",
                "temporal_AP.png",
                "Per-time-step Average Precision",
            ),
            ("roc_auc", "ROC-AUC", "temporal_ROC_AUC.png", "Per-time-step ROC-AUC"),
        ]

        for col, ylabel, filename, title in metric_specs:
            fig, ax = plt.subplots(figsize=(10, 5.5))
            for label, frame in model_frames.items():
                ax.plot(
                    frame["time_step"], frame[col], marker="o", linewidth=2, label=label
                )
            ax.axvline(
                args.early_end + 0.5,
                linestyle="--",
                linewidth=1.2,
                label="Post-hoc boundary",
            )
            ax.set_title(title)
            ax.set_xlabel("Final test time step")
            ax.set_ylabel(ylabel)
            ax.set_xticks(sorted(m["time_step"].astype(int).unique()))
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "figures" / filename, dpi=220)
            plt.close(fig)
        return

    # Otherwise, try the original wide-format schema.
    tcol = find_metric_column(
        m, args.metrics_time_col, ["time_step", "Time", "time", "timestep"]
    )
    ap0 = find_metric_column(
        m, args.a0_ap_col, ["A0_AP", "a0_ap", "AP_A0", "A0 Average Precision"]
    )
    ap3 = find_metric_column(
        m, args.a3_ap_col, ["A3_AP", "a3_ap", "AP_A3", "A3 Average Precision"]
    )
    auc0 = find_metric_column(
        m, args.a0_auc_col, ["A0_ROC_AUC", "A0_AUC", "a0_roc_auc"]
    )
    auc3 = find_metric_column(
        m, args.a3_auc_col, ["A3_ROC_AUC", "A3_AUC", "a3_roc_auc"]
    )

    m[tcol] = pd.to_numeric(m[tcol], errors="coerce")
    m = m.dropna(subset=[tcol]).sort_values(tcol)
    for metric, c0, c3, filename, title in [
        ("AP", ap0, ap3, "temporal_AP.png", "Per-time-step Average Precision"),
        ("ROC-AUC", auc0, auc3, "temporal_ROC_AUC.png", "Per-time-step ROC-AUC"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(m[tcol], m[c0], marker="o", linewidth=2, label="A0 (165 features)")
        ax.plot(m[tcol], m[c3], marker="o", linewidth=2, label="A3 (355 features)")
        ax.axvline(
            args.early_end + 0.5,
            linestyle="--",
            linewidth=1.2,
            label="Post-hoc boundary",
        )
        ax.set_title(title)
        ax.set_xlabel("Final test time step")
        ax.set_ylabel(metric)
        ax.set_xticks(m[tcol].astype(int))
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / filename, dpi=220)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    nodes_path = Path(args.nodes)
    if not nodes_path.exists():
        raise FileNotFoundError(f"Nodes file not found: {nodes_path}")

    print(f"[1/3] Reading processed nodes: {nodes_path}")
    nodes = pd.read_csv(nodes_path, low_memory=False)
    for col in [args.time_col, args.label_col]:
        if col not in nodes.columns:
            raise ValueError(
                f"Required column '{col}' not found. Available columns: {list(nodes.columns)}"
            )

    print("[2/3] Building label distribution summary and plot...")
    label_summary = make_label_distribution(nodes, args, out_dir)
    print(f"  Saved {len(label_summary)} time-step rows.")

    print("[3/3] Computing feature distribution differences...")
    feature_summary = make_feature_shift(nodes, args, out_dir)
    print(
        f"  Saved distribution statistics for {len(feature_summary)} numeric features."
    )

    if args.metrics:
        print("Creating temporal AP and ROC-AUC plots...")
        make_temporal_metric_plots(args.metrics, args, out_dir)

    print("\nFinished. Outputs:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p}")
    print(
        "\nReminder: this is post-hoc diagnosis only. Do not retrain or retune "
        "the frozen final models based on these results."
    )


if __name__ == "__main__":
    main()
