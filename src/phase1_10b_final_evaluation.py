"""Frozen, one-shot final temporal evaluation for Elliptic (steps 35-49).

Preflight (NO test labels accessed):
    python -m src.phase1_10b_final_evaluation --preflight

Once ready, reveal and evaluate the held-out test exactly once:
    python -m src.phase1_10b_final_evaluation --run-final

The final period is evaluated only after all models produce scores. The
FINAL_TEST_STARTED.lock sentinel prevents accidental re-evaluation, even if
an error occurs after the gate. Never delete/override it just to improve
results; document technical failures separately.

Frozen candidates:
- Primary: A0, released original 165 features, seed 42.
- Graph comparator: A3, original 165 + log1p degree/walk counts (4) +
  inbound/outbound 1-hop local-feature means (93 each), seed 42.
- Same XGBoost settings as Phase 1.9B/1.9C; class imbalance weight computed
  from labeled development rows 1-34 only. Fixed threshold 0.50.

No test labels, including Unknown, are used for training, feature generation,
threshold choice, hyperparameter choice, or model selection. All-node Top-K
statistics are explicitly observed-label counts, NOT precision over all nodes.

Graph-based features use full within-time-step snapshots, so this remains a
transductive snapshot benchmark, not event-by-event online fraud detection.
"""

from pathlib import Path
import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix,
)
from xgboost import XGBClassifier

from src import phase1_9b_neighborhood_predictive_validation as phase19b

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1_10"
PROTOCOL_FILE = ROOT / "final_protocol_frozen.json"
LOCK = OUT / "FINAL_TEST_STARTED.lock"
NEIGHBOR_MANIFEST = OUT / "final_neighborhood_manifest.json"
NODES = DATA / "nodes.csv.gz"
DEV_NEIGHBOR = DATA / "directed_neighborhood_features_dev.csv.gz"
TEST_NEIGHBOR = DATA / "directed_neighborhood_features_final_test.csv.gz"

FEATURES = phase19b.FEAT
LOCAL = phase19b.LOCAL
COUNTS = phase19b.COUNTS
IN1 = phase19b.HOP_NAMES["in1"]
OUT1 = phase19b.HOP_NAMES["out1"]
NB_COLUMNS = ["node_idx", "time_step", *COUNTS, *IN1, *OUT1]

MODEL_NAMES = ("A0_original_165", "A3_original_directed_1hop")
BLOCK_NAMES = {
    "A0_original_165": ["original"],
    "A3_original_directed_1hop": ["original", "degree4", "in1", "out1"],
}


def file_sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def canonical_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def load_and_verify_protocol():
    if not PROTOCOL_FILE.exists():
        raise FileNotFoundError(
            f"Missing frozen protocol: {PROTOCOL_FILE}. "
            "Copy final_protocol_frozen.json from the ZIP to project root."
        )
    doc = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    design = doc.get("design")
    expected = doc.get("design_sha256")
    calculated = hashlib.sha256(canonical_json(design).encode("utf-8")).hexdigest()
    if calculated != expected:
        raise ValueError("Frozen protocol hash mismatch. Restore original protocol file.")
    required = {
        "train_time_steps": [1, 34],
        "test_time_steps": [35, 49],
        "seed": 42,
        "threshold": 0.5,
        "models": list(MODEL_NAMES),
        "top_k_fractions": [0.01, 0.05],
        "time_block_bootstrap_repetitions": 500,
        "time_block_bootstrap_seed": 2026,
        "test_data_policy": "one_shot_locked; unknown never treated as negative",
        "model_parameter_source": "Phase1.9B exact XGB_PARAMS, with train-only scale_pos_weight",
    }
    for k, value in required.items():
        if design.get(k) != value:
            raise ValueError(f"Frozen protocol disagreement for {k}: {design.get(k)!r}")
    if design.get("xgboost_params") != phase19b.XGB_PARAMS:
        raise ValueError("Current Phase 1.9B model parameters differ from frozen protocol")
    if design.get("feature_blocks") != BLOCK_NAMES:
        raise ValueError("Frozen feature definition differs from this script")
    return doc


def read_columns_and_counts():
    for p in (NODES, DEV_NEIGHBOR, TEST_NEIGHBOR, NEIGHBOR_MANIFEST):
        if not p.exists():
            raise FileNotFoundError(f"Missing input: {p}")
    node_header = set(pd.read_csv(NODES, compression="gzip", nrows=0).columns)
    if not {"node_idx", "time_step", "class", *FEATURES}.issubset(node_header):
        raise ValueError("Canonical node column schema differs from Phase 1.9B")
    expected_nb = set(NB_COLUMNS)
    for p in (DEV_NEIGHBOR, TEST_NEIGHBOR):
        cols = set(pd.read_csv(p, compression="gzip", nrows=0).columns)
        if not expected_nb.issubset(cols):
            raise ValueError(f"Neighborhood table missing expected columns: {p}")
    manifest = json.loads(NEIGHBOR_MANIFEST.read_text(encoding="utf-8"))
    if (manifest.get("labels_read") is not False or
        manifest.get("time_steps") != [35, 49] or
        manifest.get("n_features") != 376):
        raise ValueError("Final label-blind neighborhood manifest inconsistent")
    if manifest.get("output_sha256") != file_sha256(TEST_NEIGHBOR):
        raise ValueError("Final neighborhood file SHA256 differs from its manifest")
    return manifest


def preflight():
    protocol = load_and_verify_protocol()
    manifest = read_columns_and_counts()
    if LOCK.exists():
        raise FileExistsError(
            f"Final-test gate already opened: {LOCK}. "
            "Do NOT rerun or delete this lock to reselect a model."
        )
    print("PRE-FLIGHT PASSED (no held-out class values read).")
    print("  frozen models: A0 Original 165 (primary), A3 Directed 1-hop (comparator)")
    print("  XGBoost seed 42, fixed threshold 0.5, two all-node Top-K budgets")
    print("  fit: labeled nodes in steps 1-34; evaluate: labeled nodes in steps 35-49")
    print(f"  test neighbor nodes: {manifest['n_nodes']:,} (class labels not read)")
    print("  NOTE: use --run-final ONCE when ready; doing so opens the test set.")
    return protocol, manifest


def load_original_features_without_labels():
    """Load f_001-f_165 for 1-49 without requesting `class` at all."""
    pieces = []
    cols = ["node_idx", "time_step", *FEATURES]
    for chunk in pd.read_csv(
        NODES, compression="gzip", usecols=cols, chunksize=50_000,
    ):
        if chunk["time_step"].between(1, 49).any():
            pieces.append(chunk.loc[chunk["time_step"].between(1, 49)].copy())
    nodes = pd.concat(pieces, ignore_index=True)
    if nodes["node_idx"].duplicated().any():
        raise ValueError("Duplicate original feature node_idx")
    nodes[FEATURES] = nodes[FEATURES].astype(np.float32)
    if not np.isfinite(nodes[FEATURES].to_numpy()).all():
        raise ValueError("Nonfinite released original features")
    return nodes


def read_labels_by_range(lo, hi):
    """Only retain and examine label values AFTER filtering to requested steps.

    The CSV reader necessarily parses the full input stream, but test label
    values are not inspected, transformed, or retained on the training call.
    """
    items = []
    for chunk in pd.read_csv(
        NODES, compression="gzip", usecols=["node_idx", "time_step", "class"],
        chunksize=50_000,
    ):
        mask = chunk["time_step"].between(lo, hi)
        if mask.any():
            items.append(chunk.loc[mask].copy())
    if not items:
        raise ValueError(f"No labels in time steps {lo}-{hi}")
    labels = pd.concat(items, ignore_index=True)
    labels["class"] = labels["class"].astype(str).str.strip().str.lower()
    if not labels["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Unrecognized label values")
    if labels["node_idx"].duplicated().any():
        raise ValueError("Duplicate label node_idx")
    return labels


def read_neighborhood(path, lo, hi):
    chunks = []
    for chunk in pd.read_csv(
        path, compression="gzip", usecols=NB_COLUMNS, chunksize=50_000,
    ):
        keep = chunk["time_step"].between(lo, hi)
        if keep.any():
            chunks.append(chunk.loc[keep].copy())
    if not chunks:
        raise ValueError(f"No neighbor features for steps {lo}-{hi}: {path}")
    table = pd.concat(chunks, ignore_index=True)
    table[NB_COLUMNS[2:]] = table[NB_COLUMNS[2:]].astype(np.float32)
    if table["node_idx"].duplicated().any():
        raise ValueError("Duplicate neighborhood feature node ID")
    if not np.isfinite(table[NB_COLUMNS[2:]].to_numpy()).all():
        raise ValueError("Nonfinite neighborhood feature values")
    return table


def merge_selected_neighborhood(nodes, neighbors, role):
    """One-to-one merge with full node- and time-step-identity checks."""
    result = nodes.merge(
        neighbors, on="node_idx", how="left", validate="one_to_one",
        suffixes=("", "_neighbor"), indicator=True,
    )
    if len(result) != len(nodes) or not (result["_merge"] == "both").all():
        raise ValueError(f"Missing/extra neighbor rows for {role}")
    if not (result["time_step"] == result["time_step_neighbor"]).all():
        raise ValueError(f"Time-step mismatch in {role} neighbor merge")
    return result.drop(columns=["time_step_neighbor", "_merge"])


def add_neighbors_to_labeled_training(train_nodes, labels):
    labeled = labels[labels["class"].isin(["1", "2"])][["node_idx", "class"]]
    combined = train_nodes.merge(
        labeled, on="node_idx", how="inner", validate="one_to_one"
    )
    if len(combined) != len(labeled):
        raise ValueError("Not all labeled development rows have features")
    return combined


def model_arrays(frame, model_name):
    original = frame[FEATURES].to_numpy(dtype=np.float32)
    if model_name == "A0_original_165":
        names = list(FEATURES)
        return original, names
    if model_name != "A3_original_directed_1hop":
        raise ValueError(model_name)
    counts = frame[list(COUNTS)].to_numpy(dtype=np.float32)
    if (counts < 0).any():
        raise ValueError("Negative graph degree/walk count")
    degree = np.log1p(counts)
    inbound = frame[IN1].to_numpy(dtype=np.float32)
    outbound = frame[OUT1].to_numpy(dtype=np.float32)
    matrix = np.concatenate((original, degree, inbound, outbound), axis=1)
    names = [*FEATURES, *[f"log1p_{x}" for x in COUNTS], *IN1, *OUT1]
    if matrix.shape[1] != 355 or len(set(names)) != len(names):
        raise AssertionError("Final A3 feature order/count does not match Phase 1.9B")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite A3 feature matrix")
    return matrix, names


def classification_metrics(y, scores, threshold):
    y = np.asarray(y, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if len(set(y.tolist())) != 2:
        raise ValueError("Both known classes are required in the held-out set")
    binary = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, binary, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision_illicit_at_0_5": float(precision_score(y, binary, zero_division=0)),
        "recall_illicit_at_0_5": float(recall_score(y, binary, zero_division=0)),
        "macro_f1_at_0_5": float(f1_score(y, binary, average="macro", zero_division=0)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def top_k_all_node_counts(meta, score, fraction):
    n = len(meta)
    k = max(1, math.ceil(n * fraction))
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    chosen = meta.iloc[order[:k]]["class"].to_numpy()
    known_illicit = int((chosen == "1").sum())
    known_licit = int((chosen == "2").sum())
    unknown = int((chosen == "unknown").sum())
    return {
        "fraction": fraction, "n_reviewed_all_nodes": k,
        "known_illicit_hits": known_illicit,
        "known_licit_hits": known_licit, "unknown_count": unknown,
        "known_label_coverage": float((known_illicit + known_licit) / k),
        "illicit_fraction_among_known_reviewed": (
            float(known_illicit / (known_illicit + known_licit))
            if known_illicit + known_licit > 0 else np.nan
        ),
        "boundary_tie": bool(
            k < n and score[order[k-1]] == score[order[k]]
        ),
    }


def top_k_known_only(y, scores, fraction):
    """Descriptive, not a feasible all-node deployment metric."""
    n = len(y)
    k = max(1, math.ceil(n * fraction))
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    hits = int(np.asarray(y)[order[:k]].sum())
    return {
        "fraction": fraction, "n_reviewed_known_only": k,
        "illicit_hits": hits, "precision_known_only": float(hits / k),
        "recall_known_illicit": float(hits / np.sum(y)),
        "boundary_tie": bool(k < n and scores[order[k-1]] == scores[order[k]]),
    }


def time_block_bootstrap(y, a0, a3, time_steps, repetitions, seed):
    """Paired, nonparametric timestep-block bootstrap for descriptive intervals."""
    unique_steps = sorted(np.unique(time_steps).tolist())
    groups = [np.flatnonzero(time_steps == step) for step in unique_steps]
    rng = np.random.default_rng(seed)
    records = []
    for rep in range(repetitions):
        weights_by_step = np.bincount(
            rng.integers(0, len(unique_steps), size=len(unique_steps)),
            minlength=len(unique_steps),
        )
        weights = np.zeros(len(y), dtype=np.float64)
        for idx, rows in enumerate(groups):
            weights[rows] = weights_by_step[idx]
        if not (np.sum(weights[y == 1]) and np.sum(weights[y == 0])):
            continue
        ap0 = float(average_precision_score(y, a0, sample_weight=weights))
        ap3 = float(average_precision_score(y, a3, sample_weight=weights))
        records.append({
            "replicate": rep, "a0_ap": ap0, "a3_ap": ap3,
            "paired_delta_ap": ap3 - ap0,
        })
    if not records:
        raise ValueError("No valid timestep block bootstrap replicates")
    bootstrap = pd.DataFrame(records)
    ci = {
        metric: {
            "q025": float(bootstrap[metric].quantile(.025)),
            "median": float(bootstrap[metric].median()),
            "q975": float(bootstrap[metric].quantile(.975)),
        }
        for metric in ("a0_ap", "a3_ap", "paired_delta_ap")
    }
    return bootstrap, ci


def create_one_shot_lock(protocol):
    OUT.mkdir(parents=True, exist_ok=True)
    # Opening in exclusive-creation mode is atomic even if two runs overlap.
    payload = {
        "status": "final_test_started; do_not_reopen_for_model_selection",
        "utc_started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol_sha256": protocol["design_sha256"],
        "one_shot": True,
    }
    with open(LOCK, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_final():
    protocol, manifest = preflight()
    design = protocol["design"]
    print("\nPreparing original and graph features, without using test class labels...")
    start = time.perf_counter()
    nodes = load_original_features_without_labels()
    dev = nodes[nodes["time_step"].between(1, 34)].copy()
    test = nodes[nodes["time_step"].between(35, 49)].copy()
    if len(test) != manifest["n_nodes"]:
        raise ValueError("Test feature table has unexpected number of nodes")
    print(f"  development nodes={len(dev):,}, test nodes={len(test):,}")
    train_labels = read_labels_by_range(1, 34)
    train = add_neighbors_to_labeled_training(dev, train_labels)
    if len(train) < 100:
        raise ValueError("Too few labeled development training rows")
    y_train = (train["class"] == "1").astype(np.int8).to_numpy()
    n_pos, n_neg = int(y_train.sum()), int((1-y_train).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training data missing one of the known classes")

    dev_nb = read_neighborhood(DEV_NEIGHBOR, 1, 34)
    # The dev neighbor feature file must cover all development nodes.
    if len(dev_nb) != len(dev) or set(dev_nb.node_idx) != set(dev.node_idx):
        raise ValueError("Dev neighbor file coverage mismatch; regenerate Phase 1.9A")
    train = merge_selected_neighborhood(train, dev_nb, "development train")
    test_nb = read_neighborhood(TEST_NEIGHBOR, 35, 49)
    if len(test_nb) != len(test) or set(test_nb.node_idx) != set(test.node_idx):
        raise ValueError("Final test neighbor file coverage mismatch")
    test = merge_selected_neighborhood(test, test_nb, "final test")

    # Exact feature construction is now fixed. If anything fails above,
    # the one-shot gate remains unopened and no held-out label was used.
    if not train["time_step"].between(1, 34).all():
        raise AssertionError("Non-development row entered training")
    if not test["time_step"].between(35, 49).all():
        raise AssertionError("Non-test row entered test scoring")
    if test["node_idx"].duplicated().any():
        raise ValueError("Duplicate test node index")

    train_counts = {
        "n_labeled_development_train": int(len(train)),
        "train_illicit": n_pos, "train_licit": n_neg,
        "train_illicit_prevalence": n_pos / len(train),
    }
    ratio = n_neg / n_pos
    print(f"  labeled train={len(train):,} ({n_pos:,} illicit, {n_neg:,} licit)")
    print(f"  class weight from training labels ONLY: {ratio:.6f}")

    # Create irreversible run marker BEFORE held-out evaluation, to prevent
    # accidental reselection/repeated test after model outputs are available.
    create_one_shot_lock(protocol)
    print(f"ONE-SHOT GATE OPENED: {LOCK}")

    model_rows = []
    gain_rows = []
    prediction = test[["node_idx", "time_step"]].copy()
    for variant in design["models"]:
        Xt, colnames = model_arrays(train, variant)
        Xv, colnames_val = model_arrays(test, variant)
        if colnames != colnames_val:
            raise AssertionError("Training/test feature ordering mismatch")
        params = dict(design["xgboost_params"])
        params["random_state"] = design["seed"]
        model = XGBClassifier(**params, scale_pos_weight=ratio)
        fit_start = time.perf_counter()
        model.fit(Xt, y_train)
        score = model.predict_proba(Xv)[:, 1].astype(np.float32)
        elapsed = time.perf_counter() - fit_start
        if not np.isfinite(score).all() or not ((score >= 0).all() and (score <= 1).all()):
            raise ValueError("Invalid predicted score")
        prediction[variant] = score
        model_rows.append({
            "model": variant, "n_features": int(Xt.shape[1]),
            "fit_predict_seconds": float(elapsed),
            "train_n": int(len(y_train)), "test_all_n": int(len(test)),
            "random_seed": int(design["seed"]),
        })
        gain = model.feature_importances_
        if len(gain) != len(colnames):
            raise ValueError("Feature importance shape mismatch")
        block_slices = {
            "A0_original_165": [("original", 0, 165)],
            "A3_original_directed_1hop": [
                ("original", 0, 165), ("degree4", 165, 169),
                ("in1", 169, 262), ("out1", 262, 355),
            ],
        }
        for block, lo, hi in block_slices[variant]:
            gain_rows.append({
                "model": variant, "feature_block": block,
                "n_features": hi - lo,
                "sum_normalized_gain": float(gain[lo:hi].sum()),
            })
        print(f"  {variant}: {Xt.shape[1]} features; scored {len(score):,} test nodes")
        del model, Xt, Xv

    # Save label-blind predictions to an audit artifact first. Only *after*
    # both frozen models are trained/scored will test class values be exposed.
    label_blind_predictions = OUT / "final_predictions_before_label_reveal.csv.gz"
    prediction.to_csv(label_blind_predictions, index=False, compression="gzip")
    print("Both frozen models scored. Now opening held-out labels ONCE for evaluation...")
    test_labels = read_labels_by_range(35, 49)
    prediction = prediction.merge(
        test_labels, on=["node_idx", "time_step"], how="left",
        validate="one_to_one", indicator=True,
    )
    if len(prediction) != len(test) or not (prediction["_merge"] == "both").all():
        raise ValueError("Unexpected test label node coverage")
    prediction = prediction.drop(columns=["_merge"])
    if not prediction["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Invalid test label")
    mask = prediction["class"].isin(["1", "2"]).to_numpy()
    y = (prediction.loc[mask, "class"] == "1").astype(np.int8).to_numpy()
    times = prediction.loc[mask, "time_step"].to_numpy(dtype=np.int16)
    if len(y) < 10 or len(np.unique(y)) != 2:
        raise ValueError("Unexpected test labeled sample size or classes")

    results = []
    topall = []
    topknown = []
    time_metrics = []
    scores = {}
    for variant in design["models"]:
        all_scores = prediction[variant].to_numpy(dtype=np.float64)
        known_scores = all_scores[mask]
        scores[variant] = known_scores
        metric = classification_metrics(y, known_scores, design["threshold"])
        results.append({
            "model": variant, "role": "primary" if variant == MODEL_NAMES[0] else "comparator",
            "n_test_all": int(len(prediction)), "n_test_known": int(len(y)),
            "n_test_illicit": int(y.sum()), "n_test_licit": int(len(y)-y.sum()),
            "n_test_unknown": int((~mask).sum()),
            "test_illicit_prevalence_known": float(y.mean()),
            "threshold_fixed_before_test": design["threshold"],
            **metric,
        })
        for fraction in design["top_k_fractions"]:
            topall.append({
                "model": variant, **top_k_all_node_counts(prediction, all_scores, fraction)
            })
            topknown.append({
                "model": variant, **top_k_known_only(y, known_scores, fraction)
            })
        for step, group in prediction[mask].groupby("time_step", sort=True):
            yt = (group["class"] == "1").astype(np.int8).to_numpy()
            st = group[variant].to_numpy(dtype=np.float64)
            if len(np.unique(yt)) < 2:
                ap, auc = np.nan, np.nan
            else:
                ap = float(average_precision_score(yt, st))
                auc = float(roc_auc_score(yt, st))
            time_metrics.append({
                "model": variant, "time_step": int(step),
                "n_known": int(len(yt)), "n_illicit": int(yt.sum()),
                "known_illicit_fraction": float(yt.mean()),
                "average_precision": ap, "roc_auc": auc,
            })

    base = scores[MODEL_NAMES[0]]
    compare = scores[MODEL_NAMES[1]]
    positive = y == 1
    a0_pred = base >= design["threshold"]
    a3_pred = compare >= design["threshold"]
    recovered = int((positive & ~a0_pred & a3_pred).sum())
    newly_missed = int((positive & a0_pred & ~a3_pred).sum())
    delta_ap = results[1]["average_precision"] - results[0]["average_precision"]
    paired = {
        "primary": MODEL_NAMES[0], "comparator": MODEL_NAMES[1],
        "delta_ap_comparator_minus_primary": float(delta_ap),
        "delta_roc_auc": float(results[1]["roc_auc"] - results[0]["roc_auc"]),
        "recovered_illicit_false_negatives_at_0_5": recovered,
        "newly_missed_illicit_at_0_5": newly_missed,
        "net_reduction_of_illicit_false_negatives": recovered - newly_missed,
    }
    top_all_df = pd.DataFrame(topall)
    for fraction in design["top_k_fractions"]:
        t = top_all_df[top_all_df.fraction == fraction].set_index("model")
        paired[f"top{int(100 * fraction)}pct_allnode_delta_known_illicit_hits"] = int(
            t.loc[MODEL_NAMES[1], "known_illicit_hits"] -
            t.loc[MODEL_NAMES[0], "known_illicit_hits"]
        )
        paired[f"top{int(100 * fraction)}pct_allnode_delta_unknown_count"] = int(
            t.loc[MODEL_NAMES[1], "unknown_count"] -
            t.loc[MODEL_NAMES[0], "unknown_count"]
        )

    boot, ci = time_block_bootstrap(
        y, base, compare, times,
        design["time_block_bootstrap_repetitions"],
        design["time_block_bootstrap_seed"],
    )

    pd.DataFrame(results).to_csv(OUT / "final_test_model_metrics.csv", index=False)
    pd.DataFrame(model_rows).to_csv(OUT / "final_model_costs.csv", index=False)
    pd.DataFrame(gain_rows).to_csv(OUT / "final_feature_block_importance.csv", index=False)
    top_all_df.to_csv(OUT / "final_all_node_topk_observed_labels.csv", index=False)
    pd.DataFrame(topknown).to_csv(OUT / "final_known_only_topk_diagnostic.csv", index=False)
    pd.DataFrame(time_metrics).to_csv(OUT / "final_test_metrics_by_time_step.csv", index=False)
    pd.DataFrame([paired]).to_csv(OUT / "final_paired_comparison.csv", index=False)
    boot.to_csv(OUT / "final_time_block_bootstrap_replicates.csv", index=False)
    prediction.to_csv(OUT / "final_scored_nodes_with_labels.csv.gz", index=False, compression="gzip")

    completed = {
        "status": "final_test_completed; locked_no_reuse",
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol_design_sha256": protocol["design_sha256"],
        "input_sha256": {
            "canonical_nodes": file_sha256(NODES),
            "dev_neighborhood": file_sha256(DEV_NEIGHBOR),
            "final_test_neighborhood": file_sha256(TEST_NEIGHBOR),
        },
        "training_counts": train_counts,
        "final_counts": {
            "n_all": int(len(prediction)), "n_known": int(len(y)),
            "n_illicit_known": int(y.sum()), "n_licit_known": int(len(y)-y.sum()),
            "n_unknown": int((~mask).sum()),
        },
        "primary_model": MODEL_NAMES[0],
        "comparator_model": MODEL_NAMES[1],
        "single_fixed_seed": design["seed"],
        "no_model_reselection_on_test": True,
        "time_block_bootstrap_ci_descriptive_only": ci,
        "caveats": [
            "Test labels are incomplete and potentially not missing at random.",
            "Graph features use full within-time-step snapshots (transductive).",
            "Original released features appear standardized upstream across data.",
            "A0 is frozen as primary even if A3 performs better on test.",
            "No threshold, model, or feature search is permitted after final evaluation.",
        ],
        "runtime_seconds": round(time.perf_counter() - start, 3),
    }
    (OUT / "final_run_manifest.json").write_text(
        json.dumps(completed, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\nFINAL TEST RESULTS (once only):")
    print(pd.DataFrame(results)[[
        "model", "n_test_known", "n_test_illicit", "average_precision",
        "roc_auc", "precision_illicit_at_0_5", "recall_illicit_at_0_5",
        "macro_f1_at_0_5",
    ]].to_string(index=False))
    print("A3 minus A0 AP:", f"{delta_ap:+.6f}")
    print("Bootstrap paired AP-delta interval (descriptive):", ci["paired_delta_ap"])
    print(f"Saved to: {OUT}")
    print("Final period 35-49 is now CONSUMED. Do not rerun or tune on it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Verify files/protocol without reading test labels")
    mode.add_argument("--run-final", action="store_true", help="Open one-shot final evaluation gate")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        run_final()


if __name__ == "__main__":
    main()
