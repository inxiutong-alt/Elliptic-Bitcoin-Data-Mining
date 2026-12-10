"""Phase 1.9B: paired temporal XGBoost ablations for directed neighborhood features.

    python -m src.phase1_9a_directed_neighborhood_features
    python -m src.phase1_9b_neighborhood_predictive_validation

Goal: test whether directed 1-hop and 2-hop feature-only aggregation provides
incremental predictive value beyond the original 165 released features and
previously engineered degree/graph statistics. No neighbor labels are used.

Two rolling folds, using only known labels to fit/evaluate supervised models:
  fold1: train steps 1-16, validate 17-24
  fold2: train steps 1-24, validate 25-34
Unknown rows contribute features to graph aggregation and are scored post hoc,
but never treated as negative labels or used for supervised fitting.

All variants use IDENTICAL train/validation rows, XGBoost hyperparameters, and
fixed random seed. The model is selected using development folds only; final
steps 35-49 remain unopened for prediction or evaluation. The original release
seems to use upstream dataset-wide standardization, which cannot be undone.

IMPORTANT: Aggregation uses entire within-time-step graph snapshots, so this
is a transductive snapshot benchmark, not leakage-free online deployment.
"""
from pathlib import Path
import json
import math
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1_9b"
OUT.mkdir(parents=True, exist_ok=True)

NODES = DATA / "nodes.csv.gz"
NEIGHBORS = DATA / "directed_neighborhood_features_dev.csv.gz"
GRAPH = DATA / "graph_features.csv.gz"
FEAT = [f"f_{i:03d}" for i in range(1, 166)]
LOCAL = [f"f_{i:03d}" for i in range(1, 94)]
HOP_NAMES = {
    k: [f"nb_{k}_{f}" for f in LOCAL]
    for k in ("in1", "out1", "in2", "out2")
}
COUNTS = (
    "nb_in_degree", "nb_out_degree",
    "nb_in_2hop_walk_count", "nb_out_2hop_walk_count",
)
FOLDS = {
    "fold1": {"train": (1, 16), "validation": (17, 24)},
    "fold2": {"train": (1, 24), "validation": (25, 34)},
}
SEED = 42
TOP_FRACTIONS = [0.01, 0.05]

# Keep these EXACTLY matched to the Phase 1.6D original-165 XGB baseline.
XGB_PARAMS = {
    "n_estimators": 350,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": SEED,
    "importance_type": "gain",
}

# Fixed a priori: neither validation labels nor performance drives the view list.
VIEW_SPECS = {
    "A0_original_165": ["original"],
    "A1_original_degree4": ["original", "degree4"],
    "A2_original_undirected_1hop": ["original", "degree4", "undirected1"],
    "A3_original_directed_1hop": ["original", "degree4", "in1", "out1"],
    "A4_original_directed_1_2hop": ["original", "degree4", "in1", "out1", "in2", "out2"],
    "A5_original_graph16": ["original", "graph16"],
    "A6_original_graph16_directed_1hop": ["original", "graph16", "degree4", "in1", "out1"],
    "A7_original_graph16_directed_1_2hop": [
        "original", "graph16", "degree4", "in1", "out1", "in2", "out2"
    ],
}


def stream_development(path, columns=None):
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    chunks = []
    for chunk in pd.read_csv(path, compression="gzip", usecols=columns, chunksize=50_000):
        if "time_step" not in chunk:
            raise ValueError(f"time_step is absent from {path}")
        selected = chunk.loc[chunk.time_step.between(1, 34)]
        if len(selected):
            chunks.append(selected.copy())
    if not chunks:
        raise ValueError(f"No rows with time steps 1-34 in {path}")
    return pd.concat(chunks, ignore_index=True)


def load_data():
    print("Reading development-only node, neighborhood, and graph tables...")
    nodes = stream_development(NODES, ["node_idx", "time_step", "class", *FEAT])
    nodes["class"] = nodes["class"].astype(str).str.lower().str.strip()
    if not nodes["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Unexpected class labels; do not treat Unknown as licit.")
    if not nodes.node_idx.is_unique:
        raise ValueError("Duplicate node_idx in nodes.csv.gz")

    # Avoid unexpected memory inflation from CSV float64 parsing.
    nodes[FEAT] = nodes[FEAT].astype(np.float32)

    neigh_cols = ["node_idx", "time_step", *COUNTS]
    for cols in HOP_NAMES.values():
        neigh_cols.extend(cols)
    neighbors = stream_development(NEIGHBORS, neigh_cols)
    feature_cols_nb = neigh_cols[2:]
    neighbors[feature_cols_nb] = neighbors[feature_cols_nb].astype(np.float32)
    if not neighbors.node_idx.is_unique:
        raise ValueError("Duplicate node_idx in neighborhood feature table")

    graph = stream_development(GRAPH)
    graph_cols = [col for col in graph if col.startswith("graph_")]
    if len(graph_cols) != 16:
        raise ValueError(f"Expected 16 Phase 1.6B graph features; got {len(graph_cols)}")
    graph[graph_cols] = graph[graph_cols].astype(np.float32)
    if not graph.node_idx.is_unique:
        raise ValueError("Duplicate node_idx in Phase 1.6B graph table")

    # Validate metadata, node-set equality, and one-to-one joins before fits.
    expected = set(nodes.node_idx)
    if set(neighbors.node_idx) != expected or set(graph.node_idx) != expected:
        raise ValueError("Input feature tables have inconsistent dev node coverage")
    df = nodes.merge(
        neighbors, on="node_idx", how="left", validate="one_to_one",
        suffixes=("", "_nb")
    )
    df = df.merge(
        graph[["node_idx", "time_step", *graph_cols]],
        on="node_idx", how="left", validate="one_to_one",
        suffixes=("", "_graph")
    )
    if not (df.time_step == df.time_step_nb).all():
        raise ValueError("Neighbor feature time-step mismatches")
    if not (df.time_step == df.time_step_graph).all():
        raise ValueError("Graph feature time-step mismatches")
    df = df.drop(columns=["time_step_nb", "time_step_graph"])
    if len(df) != len(nodes):
        raise ValueError("Join unexpectedly changed development node count")
    values = df[[*FEAT, *feature_cols_nb, *graph_cols]].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite values in model features")
    if not df.time_step.between(1, 34).all():
        raise AssertionError("Final test time steps included in analysis")
    print(
        f"Development nodes={len(df):,}, 165 original + "
        f"{len(feature_cols_nb)} neighbor + {len(graph_cols)} existing graph features"
    )
    return df, graph_cols


def build_view_arrays(df, graph_cols):
    """Build float32 arrays once; assemble fold-specific variant matrices later."""
    counts = df[list(COUNTS)].to_numpy(dtype=np.float32)
    degree4 = np.log1p(counts)
    in1 = df[HOP_NAMES["in1"]].to_numpy(dtype=np.float32)
    out1 = df[HOP_NAMES["out1"]].to_numpy(dtype=np.float32)
    indeg = counts[:, 0:1]
    outdeg = counts[:, 1:2]
    undirected = (in1 * indeg + out1 * outdeg) / np.maximum(indeg + outdeg, 1)

    arrays = {
        "original": df[FEAT].to_numpy(dtype=np.float32),
        "graph16": df[graph_cols].to_numpy(dtype=np.float32),
        "degree4": degree4,
        "undirected1": undirected,
        "in1": in1,
        "out1": out1,
        "in2": df[HOP_NAMES["in2"]].to_numpy(dtype=np.float32),
        "out2": df[HOP_NAMES["out2"]].to_numpy(dtype=np.float32),
    }
    names = {
        "original": FEAT,
        "graph16": graph_cols,
        "degree4": [f"log1p_{x}" for x in COUNTS],
        "undirected1": [f"nb_any1_{f}" for f in LOCAL],
        "in1": HOP_NAMES["in1"],
        "out1": HOP_NAMES["out1"],
        "in2": HOP_NAMES["in2"],
        "out2": HOP_NAMES["out2"],
    }
    for key, matrix in arrays.items():
        if matrix.shape != (len(df), len(names[key])):
            raise AssertionError(f"Bad dimensions for feature view {key}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite features in view {key}")
    return arrays, names


def metrics_for_labeled(y, scores):
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=np.int8)
    if len(np.unique(y)) != 2:
        return {
            "ap": np.nan, "roc_auc": np.nan,
            "precision_0_5": np.nan, "recall_0_5": np.nan,
            "macro_f1_0_5": np.nan, "tp": np.nan, "fp": np.nan,
            "tn": np.nan, "fn": np.nan,
        }
    predictions = (scores >= 0.5).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "ap": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision_0_5": float(precision_score(y, predictions, zero_division=0)),
        "recall_0_5": float(recall_score(y, predictions, zero_division=0)),
        "macro_f1_0_5": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def labeled_topk(y, scores, frac):
    n = len(y)
    k = max(1, int(math.ceil(n * frac)))
    order = np.argsort(-scores, kind="stable")
    hits = int(y[order[:k]].sum())
    return {
        "k": k,
        "illicit_hits": hits,
        "precision": float(hits / k),
        "recall_known_illicit": float(hits / y.sum()) if int(y.sum()) else np.nan,
        "boundary_tie": bool(
            k < len(scores) and scores[order[k-1]] == scores[order[k]]
        ),
        "top_indices": order[:k],
    }


def allnode_topk(class_values, scores, frac):
    k = max(1, int(math.ceil(len(scores) * frac)))
    order = np.argsort(-scores, kind="stable")[:k]
    classes = np.asarray(class_values)[order]
    illicit = int((classes == "1").sum())
    licit = int((classes == "2").sum())
    unknown = int((classes == "unknown").sum())
    return {
        "fraction": float(frac),
        "k_all_nodes": k,
        "n_known_illicit": illicit,
        "n_known_licit": licit,
        "n_unknown": unknown,
        "known_label_coverage": (illicit + licit) / k,
        "illicit_rate_among_known": illicit / (illicit + licit)
        if illicit + licit else np.nan,
        "unknown_fraction": unknown / k,
    }


def main():
    print("Phase 1.9B: fixed-hyperparameter temporal XGBoost ablations")
    df, graph_cols = load_data()
    arrays, name_by_block = build_view_arrays(df, graph_cols)

    fold_rows = []
    time_rows = []
    all_topk_rows = []
    baseline_delta_rows = []
    recovery_rows = []
    importance_rows = []
    score_frames = []
    baseline_checks = []

    for fold, ranges in FOLDS.items():
        tr_lo, tr_hi = ranges["train"]
        va_lo, va_hi = ranges["validation"]
        known = df["class"].isin(["1", "2"]).to_numpy()
        train_idx = np.flatnonzero(
            df.time_step.between(tr_lo, tr_hi).to_numpy() & known
        )
        validation_idx = np.flatnonzero(
            df.time_step.between(va_lo, va_hi).to_numpy()
        )
        val_meta = df.iloc[validation_idx][["node_idx", "time_step", "class"]].reset_index(drop=True)
        va_known = val_meta["class"].isin(["1", "2"]).to_numpy()
        val_pos = np.flatnonzero(va_known)
        ytr = (df.iloc[train_idx]["class"] == "1").astype(np.int8).to_numpy()
        yva = (val_meta.loc[va_known, "class"] == "1").astype(np.int8).to_numpy()
        if len(np.unique(ytr)) != 2 or len(np.unique(yva)) != 2:
            raise ValueError(f"Both known classes required in {fold}")
        pos = int(ytr.sum())
        neg = len(ytr) - pos
        print(
            f"\n{fold}: train={len(train_idx):,} labeled "
            f"({pos:,} illicit); val={len(validation_idx):,} total, "
            f"{len(val_pos):,} labeled, {int(yva.sum()):,} illicit"
        )
        baseline_scores = None
        baseline_metrics = None
        for variant, blocks in VIEW_SPECS.items():
            starts = time.perf_counter()
            colnames = [col for block in blocks for col in name_by_block[block]]
            if len(set(colnames)) != len(colnames):
                raise AssertionError(f"Duplicate feature names in {variant}")
            Xtr = np.concatenate([arrays[block][train_idx] for block in blocks], axis=1)
            Xva = np.concatenate([arrays[block][validation_idx] for block in blocks], axis=1)
            model = XGBClassifier(
                **XGB_PARAMS, scale_pos_weight=neg / pos
            )
            fit_start = time.perf_counter()
            model.fit(Xtr, ytr)
            scores = model.predict_proba(Xva)[:, 1]
            fit_seconds = time.perf_counter() - fit_start
            known_scores = scores[va_known]
            m = metrics_for_labeled(yva, known_scores)
            k5 = labeled_topk(yva, known_scores, 0.05)
            fold_rows.append({
                "fold": fold, "variant": variant,
                "n_features": len(colnames),
                "n_train_labeled": len(train_idx),
                "n_validation_all": len(validation_idx),
                "n_validation_known": len(yva),
                "n_validation_unknown": int((~va_known).sum()),
                "train_known_illicit_rate": float(ytr.mean()),
                "validation_known_illicit_rate": float(yva.mean()),
                "fit_predict_seconds": round(float(fit_seconds), 3),
                "total_variant_seconds": round(time.perf_counter() - starts, 3),
                "precision_at_5pct_known": k5["precision"],
                "recall_at_5pct_known": k5["recall_known_illicit"],
                "hits_at_5pct_known": k5["illicit_hits"],
                **m,
            })

            for fraction in TOP_FRACTIONS:
                all_topk_rows.append({
                    "fold": fold, "variant": variant,
                    **allnode_topk(val_meta["class"].to_numpy(), scores, fraction),
                })

            for t in range(va_lo, va_hi + 1):
                t_known = va_known & (val_meta.time_step.to_numpy() == t)
                if not t_known.any():
                    continue
                ytime = (val_meta.loc[t_known, "class"] == "1").astype(np.int8).to_numpy()
                mtime = metrics_for_labeled(ytime, scores[t_known])
                time_rows.append({
                    "fold": fold, "variant": variant, "time_step": t,
                    "n_labeled": len(ytime), "n_illicit_labeled": int(ytime.sum()),
                    "known_illicit_prevalence": float(ytime.mean()),
                    "ap": mtime["ap"], "roc_auc": mtime["roc_auc"],
                })

            gain = model.feature_importances_
            if len(gain) != len(colnames):
                raise AssertionError("XGBoost feature importance dimension mismatch")
            for block in blocks:
                features = name_by_block[block]
                # Each group is contiguous and has a unique name.
                offset = colnames.index(features[0])
                importances = gain[offset:offset + len(features)]
                for fname, imp in zip(features, importances):
                    importance_rows.append({
                        "fold": fold, "variant": variant,
                        "block": block, "feature": fname,
                        "normalized_gain_importance": float(imp),
                    })

            sc = val_meta.copy()
            sc["fold"] = fold
            sc["variant"] = variant
            sc["predicted_illicit_probability"] = np.asarray(scores, dtype=np.float32)
            score_frames.append(sc)

            if variant == "A0_original_165":
                baseline_scores = scores.copy()
                baseline_metrics = m.copy()
                expected_ap = {"fold1": 0.8872, "fold2": 0.9851}[fold]
                difference = abs(m["ap"] - expected_ap)
                baseline_checks.append({
                    "fold": fold,
                    "original_baseline_ap": m["ap"],
                    "phase1_6d_expected_approx_ap": expected_ap,
                    "absolute_difference": difference,
                    "within_0_02_tolerance": difference < 0.02,
                })
                if difference >= 0.02:
                    warnings.warn(
                        f"Baseline {fold} AP={m['ap']:.4f} differs from "
                        f"Phase 1.6D ~{expected_ap:.4f}. Inspect split and version."
                    )

            if baseline_scores is not None:
                delta = m["ap"] - baseline_metrics["ap"]
                baseline_delta_rows.append({
                    "fold": fold, "variant": variant,
                    "baseline_ap": baseline_metrics["ap"],
                    "variant_ap": m["ap"],
                    "paired_delta_ap": float(delta),
                    "paired_delta_precision_at_5pct_known": float(
                        k5["precision"] - labeled_topk(
                            yva, baseline_scores[va_known], 0.05
                        )["precision"]
                    ),
                })
                # Fixed threshold is only a descriptive operating point, not
                # a calibrated probability threshold or a tuned cutoff.
                baseline_preds = (baseline_scores[va_known] >= 0.5)
                variant_preds = (known_scores >= 0.5)
                positive_mask = yva == 1
                rescued = int((positive_mask & ~baseline_preds & variant_preds).sum())
                new_missed = int((positive_mask & baseline_preds & ~variant_preds).sum())

                baseline_top = labeled_topk(yva, baseline_scores[va_known], 0.05)
                variant_top = labeled_topk(yva, known_scores, 0.05)
                btop = set(map(int, baseline_top["top_indices"]))
                vtop = set(map(int, variant_top["top_indices"]))
                newly_ranked = np.array(sorted(vtop - btop), dtype=int)
                displaced = np.array(sorted(btop - vtop), dtype=int)
                recovery_rows.append({
                    "fold": fold, "variant": variant,
                    "baseline_false_negatives_at_0_5": int((positive_mask & ~baseline_preds).sum()),
                    "baseline_true_positives_at_0_5": int((positive_mask & baseline_preds).sum()),
                    "rescued_illicit_at_0_5": rescued,
                    "newly_missed_illicit_at_0_5": new_missed,
                    "net_change_illicit_detected_at_0_5": rescued - new_missed,
                    "new_top5_known_nodes": len(newly_ranked),
                    "illicit_among_new_top5_known_nodes": int(yva[newly_ranked].sum()),
                    "illicit_among_displaced_top5_known_nodes": int(yva[displaced].sum()),
                    "top5_known_jaccard_with_baseline": len(btop & vtop) / len(btop | vtop),
                })

            print(
                f"  {variant:37s} features={len(colnames):3d} "
                f"AP={m['ap']:.4f} delta={delta:+.4f} "
                f"P@5%={k5['precision']:.4f} fit={fit_seconds:.1f}s"
            )
            del Xtr, Xva, model

    # Optional strict cross-check against the immutable Phase 1.5 node_idx splits.
    split_dir = ROOT / "outputs" / "phase1_5"
    if split_dir.is_dir():
        for fold, ranges in FOLDS.items():
            for split_name, step_range in ranges.items():
                split_file = split_dir / f"{fold}_{split_name}_node_idx.csv"
                if not split_file.exists():
                    warnings.warn(f"Phase 1.5 split file absent; skipped ID check: {split_file}")
                    continue
                saved = set(pd.read_csv(split_file)["node_idx"].astype("int64"))
                derived = set(df.loc[
                    df.time_step.between(*step_range) & df["class"].isin(["1", "2"]),
                    "node_idx",
                ].astype("int64"))
                if saved != derived:
                    raise ValueError(
                        f"Phase 1.9 derived IDs differ from Phase 1.5 "
                        f"{fold} {split_name}: saved={len(saved)} derived={len(derived)}"
                    )
        print("Phase 1.5 split ID cross-check complete.")

    metrics = pd.DataFrame(fold_rows)
    metrics.to_csv(OUT / "neighborhood_model_metrics_by_fold.csv", index=False)
    summary = (
        metrics.groupby("variant", as_index=False)
        .agg(
            mean_ap=("ap", "mean"), sd_ap=("ap", "std"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_macro_f1=("macro_f1_0_5", "mean"),
            mean_illicit_recall_0_5=("recall_0_5", "mean"),
            mean_precision_at_5pct_known=("precision_at_5pct_known", "mean"),
            mean_recall_at_5pct_known=("recall_at_5pct_known", "mean"),
            n_features=("n_features", "first"),
            mean_fit_predict_seconds=("fit_predict_seconds", "mean"),
        )
        .sort_values("mean_ap", ascending=False)
    )
    baseline_mean = summary.loc[
        summary.variant == "A0_original_165", "mean_ap"
    ].iloc[0]
    summary["mean_delta_ap_vs_original"] = summary.mean_ap - baseline_mean
    summary.to_csv(OUT / "neighborhood_model_metrics_summary.csv", index=False)

    delta = pd.DataFrame(baseline_delta_rows)
    delta.to_csv(OUT / "paired_ap_deltas_by_fold.csv", index=False)
    time_metrics = pd.DataFrame(time_rows)
    time_metrics.to_csv(OUT / "neighborhood_model_by_time_step.csv", index=False)
    baseline_by_step = time_metrics.loc[
        time_metrics.variant == "A0_original_165",
        ["fold", "time_step", "ap", "roc_auc"],
    ].rename(columns={"ap": "baseline_ap", "roc_auc": "baseline_roc_auc"})
    time_delta = time_metrics.merge(
        baseline_by_step, on=["fold", "time_step"],
        how="left", validate="many_to_one"
    )
    time_delta["paired_delta_ap"] = time_delta["ap"] - time_delta["baseline_ap"]
    time_delta["paired_delta_roc_auc"] = time_delta["roc_auc"] - time_delta["baseline_roc_auc"]
    time_delta.to_csv(OUT / "paired_deltas_by_time_step.csv", index=False)
    step_summary = (
        time_delta.groupby("variant", as_index=False)
        .agg(
            n_validation_time_steps=("paired_delta_ap", "count"),
            n_steps_ap_improved=("paired_delta_ap", lambda x: int((x > 0).sum())),
            n_steps_ap_worsened=("paired_delta_ap", lambda x: int((x < 0).sum())),
            median_per_step_delta_ap=("paired_delta_ap", "median"),
            mean_per_step_delta_ap=("paired_delta_ap", "mean"),
        )
    )
    step_summary.to_csv(OUT / "temporal_robustness_summary.csv", index=False)
    pd.DataFrame(recovery_rows).to_csv(OUT / "xgb_baseline_false_negative_recovery.csv", index=False)
    pd.DataFrame(all_topk_rows).to_csv(OUT / "topk_all_validation_nodes_label_coverage.csv", index=False)
    pd.DataFrame(baseline_checks).to_csv(OUT / "baseline_reproduction_check.csv", index=False)

    importance = pd.DataFrame(importance_rows)
    importance.to_csv(OUT / "feature_importance_by_fold.csv", index=False)
    group_imp = (
        importance.groupby(["fold", "variant", "block"], as_index=False)
        .agg(
            n_features=("feature", "size"),
            total_normalized_gain_importance=("normalized_gain_importance", "sum"),
        )
    )
    group_imp.to_csv(OUT / "feature_group_importance.csv", index=False)

    pd.concat(score_frames, ignore_index=True).to_csv(
        OUT / "validation_scores_all_nodes.csv.gz", index=False, compression="gzip"
    )

    for fold, rows in metrics.groupby("fold"):
        rows = rows.sort_values("ap")
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.barh(rows["variant"], rows["ap"])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Average Precision on known-label validation nodes")
        ax.set_title(f"Phase 1.9B — {fold}: XGBoost view ablation")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / f"ap_comparison_{fold}.png", dpi=160)
        plt.close(fig)

    manifest = {
        "phase": "1.9B",
        "development_time_steps": [1, 34],
        "final_test_rows": "Never used for modeling or scoring; discarded during streamed canonical reads",
        "folds": FOLDS,
        "feature_input": "f_001-f_093 local only; original 165 unchanged (includes prior aggregate 72)",
        "view_specs": VIEW_SPECS,
        "hyperparameters_common_to_all_variants": XGB_PARAMS,
        "scale_pos_weight": "training fold known negatives / known positives",
        "model_fit_labels": "1 illicit, 2 licit; Unknown excluded",
        "unknown_nodes": "included for graph aggregations, scored post-hoc; never treated as class 2",
        "all_class_labels_used_for_neighbor_aggregation": False,
        "validation_labels_used_for_feature_selection_or_tuning": False,
        "chosen_eval_threshold": "fixed score >=0.5, not calibrated",
        "primary_metric": "average_precision on known validation nodes",
        "paired_metric": "difference in AP on exact same validation known nodes",
        "top_k_known": "top 5% among known labels (evaluation-only ranking)",
        "top_k_all": "top 1% and 5% among all validation nodes; observed label coverage post hoc",
        "transductive_note": "Entire within-timestep topology and all unlabeled neighbor feature vectors are visible; not strict online inference",
        "two_hop_note": "Random-walk mean over neighbors-of-neighbors, not exact set of distinct 2-hop nodes",
        "upstream_note": "Original features were standardized upstream, potentially using global statistics",
        "interpretation_limits": [
            "Two validation folds share earlier training history and are not independent trials.",
            "Known-label evaluations are subject to nonrandom label missingness.",
            "Small AP differences must not be claimed significant without further testing.",
            "Gain feature importances are descriptive and unstable among correlated features.",
        ],
    }
    (OUT / "neighborhood_experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("\nPhase 1.9B complete. Summary across rolling folds:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Outputs: {OUT}")
    print("Final test steps 35-49 were not trained/scored/evaluated.")


if __name__ == "__main__":
    main()
