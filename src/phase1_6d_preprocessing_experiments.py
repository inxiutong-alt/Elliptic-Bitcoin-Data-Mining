"""
Phase 1.6D — Controlled preprocessing and feature-selection experiments.

Purpose
-------
Compare seven preprocessing / feature-selection strategies on the original
165 transaction features, using the exact Phase 1.5 rolling-validation splits.

Experiments
-----------
P0: Original 165 features.
P1: RobustScaler (fit on the training fold only).
P2: Yeo-Johnson PowerTransformer (fit on the training fold only).
P3: Training-fold correlation filter, |Pearson r| >= 0.99.
P4: Training-fold correlation filter, |Pearson r| >= 0.95.
P5: Training-fold Mutual Information top 20.
P6: Training-fold Mutual Information top 50.

Models
------
- Logistic Regression: class_weight='balanced'.
- XGBoost: same core hyperparameters as Phase 2 baseline, with
  scale_pos_weight calculated from the training fold.

Leakage safeguards
------------------
- Reads only the canonical nodes.csv.gz and Phase 1.5 node_idx split files.
- Correlation filtering and MI ranking are fitted separately within each
  training fold. Validation labels are never used for feature selection.
- Scalers / power transforms are fitted on training data only.
- The final test split (time steps 35-49) is never loaded or evaluated.
- No automatic outlier deletion or winsorization is performed.

Correlation-filter policy
-------------------------
For P3/P4, features are ordered by training-fold Mutual Information (highest
first). A greedy filter keeps a feature only if its absolute Pearson
correlation with every already-kept feature is below the chosen threshold.
This makes the representative-feature choice reproducible and label-informed,
but all calculations use training data only.

Interpretation notes
-------------------
- The Elliptic release appears to have already standardized all 165 features
  using dataset-level statistics. This script cannot undo that historical
  preprocessing. The limitation should be disclosed in the report.
- Scaling is generally not required by tree models. P1/P2 are included as
  controlled comparisons, not because XGBoost requires scaling.
- Two rolling validation folds are not independent external test sets.
  Report fold-wise results and treat mean / SD as descriptive.
"""

from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler, PowerTransformer, StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_DIR = PROJECT_ROOT / "outputs" / "phase1_5"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase1_6d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NODES_FILE = DATA_DIR / "nodes.csv.gz"

FEATURE_COLS = [f"f_{i:03d}" for i in range(1, 166)]
FOLDS = {
    "fold1": ("fold1_train_node_idx.csv", "fold1_validation_node_idx.csv"),
    "fold2": ("fold2_train_node_idx.csv", "fold2_validation_node_idx.csv"),
}

EXPERIMENTS = [
    ("P0_original", "Original 165 features"),
    ("P1_robust_scaler", "RobustScaler"),
    ("P2_yeo_johnson", "Yeo-Johnson"),
    ("P3_corr_099", "Correlation filter |r|<0.99"),
    ("P4_corr_095", "Correlation filter |r|<0.95"),
    ("P5_mi_top20", "Mutual Information Top 20"),
    ("P6_mi_top50", "Mutual Information Top 50"),
]


def load_nodes():
    if not NODES_FILE.exists():
        raise FileNotFoundError(
            f"Missing {NODES_FILE}. Run Phase 1.5 first to create nodes.csv.gz."
        )

    df = pd.read_csv(NODES_FILE, compression="gzip")
    required = {"node_idx", "class", *FEATURE_COLS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"nodes.csv.gz is missing columns: {sorted(missing)}")

    if df["node_idx"].duplicated().any():
        raise ValueError("node_idx is not unique in nodes.csv.gz.")

    df["node_idx"] = df["node_idx"].astype("int64")
    df["class"] = df["class"].astype(str).str.strip().str.lower()
    return df.set_index("node_idx", drop=False)


def read_split_ids(filename):
    path = SPLIT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing split file: {path}. Run Phase 1.5 first."
        )
    ids = pd.read_csv(path)["node_idx"].astype("int64").to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate node_idx values in {path.name}.")
    return ids


def prepare_fold(df, train_file, validation_file):
    train_ids = read_split_ids(train_file)
    validation_ids = read_split_ids(validation_file)

    missing_train = np.setdiff1d(train_ids, df.index.to_numpy())
    missing_validation = np.setdiff1d(validation_ids, df.index.to_numpy())
    if len(missing_train) or len(missing_validation):
        raise ValueError(
            f"Split IDs missing from canonical nodes: "
            f"train={len(missing_train)}, validation={len(missing_validation)}"
        )

    train = df.loc[train_ids]
    validation = df.loc[validation_ids]

    # The Phase 1.5 split files should already contain only labeled nodes.
    train = train[train["class"].isin(["1", "2"])]
    validation = validation[validation["class"].isin(["1", "2"])]

    X_train = train[FEATURE_COLS].to_numpy(dtype=np.float64)
    X_validation = validation[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_train = (train["class"] == "1").astype(np.int8).to_numpy()
    y_validation = (validation["class"] == "1").astype(np.int8).to_numpy()

    if len(np.unique(y_train)) != 2 or len(np.unique(y_validation)) != 2:
        raise ValueError("Both classes must be present in train and validation.")

    if not np.isfinite(X_train).all() or not np.isfinite(X_validation).all():
        raise ValueError("Non-finite values found in original feature matrix.")

    return X_train, y_train, X_validation, y_validation, len(train), len(validation)


def calculate_mi_ranking(X_train, y_train):
    """Return feature indices sorted by descending training-only MI."""
    mi = mutual_info_classif(
        X_train,
        y_train,
        random_state=42,
        n_neighbors=3,
    )
    order = np.argsort(-mi, kind="stable")
    return mi, order


def greedy_correlation_filter(X_train, mi_order, threshold):
    """
    Keep MI-ranked representatives with pairwise |Pearson r| < threshold.

    Correlation is computed only on the current training fold.
    """
    corr = np.corrcoef(X_train, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.abs(corr)

    selected = []
    for idx in mi_order:
        if not selected:
            selected.append(int(idx))
            continue
        if np.all(corr[int(idx), np.asarray(selected, dtype=int)] < threshold):
            selected.append(int(idx))

    if not selected:
        raise RuntimeError("Correlation filter unexpectedly selected no features.")

    return np.asarray(selected, dtype=int)


def build_experiment_matrices(X_train, y_train):
    """
    Create each experiment's selected raw columns and train-fitted transformer.

    Returns a mapping:
      experiment -> (selected_feature_indices, transformer_name, transformer)
    """
    mi, mi_order = calculate_mi_ranking(X_train, y_train)
    all_idx = np.arange(X_train.shape[1], dtype=int)

    corr_099_idx = greedy_correlation_filter(X_train, mi_order, 0.99)
    corr_095_idx = greedy_correlation_filter(X_train, mi_order, 0.95)
    top20_idx = mi_order[:20]
    top50_idx = mi_order[:50]

    return {
        "P0_original": (all_idx, "standard", None),
        "P1_robust_scaler": (all_idx, "robust", RobustScaler()),
        "P2_yeo_johnson": (
            all_idx,
            "yeo_johnson",
            PowerTransformer(method="yeo-johnson", standardize=True),
        ),
        "P3_corr_099": (corr_099_idx, "standard", None),
        "P4_corr_095": (corr_095_idx, "standard", None),
        "P5_mi_top20": (top20_idx, "standard", None),
        "P6_mi_top50": (top50_idx, "standard", None),
    }, mi


def transform_for_model(
    X_train,
    X_validation,
    selected_idx,
    transformer_name,
    transformer,
    model_name,
):
    """Fit all learned transforms on training data only."""
    Xtr = X_train[:, selected_idx]
    Xva = X_validation[:, selected_idx]

    if transformer_name == "robust":
        fitted = transformer.fit(Xtr)
        return fitted.transform(Xtr), fitted.transform(Xva)

    if transformer_name == "yeo_johnson":
        fitted = transformer.fit(Xtr)
        return fitted.transform(Xtr), fitted.transform(Xva)

    # Match the Phase 2 Logistic Regression baseline, which used a
    # StandardScaler fitted on the training fold. Tree models use raw values.
    if model_name == "LogisticRegression":
        scaler = StandardScaler()
        return scaler.fit_transform(Xtr), scaler.transform(Xva)

    return Xtr, Xva


def make_models(y_train):
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())

    lr = LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        solver="lbfgs",
    )

    xgb = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=3,
        scale_pos_weight=neg / max(pos, 1),
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=4,
        random_state=42,
    )
    return {"LogisticRegression": lr, "XGBoost": xgb}


def evaluate_model(model, X_train, y_train, X_validation, y_validation):
    start = time.time()
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_validation)[:, 1]
    prediction = (probability >= 0.5).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_validation, prediction, labels=[0, 1]
    ).ravel()

    result = {
        "average_precision": float(
            average_precision_score(y_validation, probability)
        ),
        "roc_auc": float(roc_auc_score(y_validation, probability)),
        "illicit_precision_at_0_5": float(
            precision_score(y_validation, prediction, zero_division=0)
        ),
        "illicit_recall_at_0_5": float(
            recall_score(y_validation, prediction, zero_division=0)
        ),
        "illicit_f1_at_0_5": float(
            f1_score(y_validation, prediction, zero_division=0)
        ),
        "macro_f1_at_0_5": float(
            f1_score(
                y_validation,
                prediction,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(y_validation, prediction)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fit_predict_seconds": round(time.time() - start, 2),
    }
    return result


def main():
    print("Loading canonical nodes and Phase 1.5 split files...")
    df = load_nodes()
    print(f"Canonical nodes: {len(df):,}")

    result_rows = []
    selected_feature_rows = []

    for fold_name, (train_file, validation_file) in FOLDS.items():
        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            n_train,
            n_validation,
        ) = prepare_fold(df, train_file, validation_file)

        print(
            f"\n{fold_name}: train={n_train:,}, "
            f"validation={n_validation:,}, "
            f"train illicit={y_train.mean():.4f}, "
            f"validation illicit={y_validation.mean():.4f}"
        )

        experiment_specs, mi = build_experiment_matrices(X_train, y_train)
        models = make_models(y_train)

        for experiment_name, (selected_idx, transformer_name, transformer) in experiment_specs.items():
            selected_names = [FEATURE_COLS[i] for i in selected_idx]

            for rank, feature_name in enumerate(selected_names, start=1):
                selected_feature_rows.append({
                    "fold": fold_name,
                    "experiment": experiment_name,
                    "selected_rank": rank,
                    "feature": feature_name,
                    "training_mutual_information": float(
                        mi[FEATURE_COLS.index(feature_name)]
                    ),
                })

            for model_name, model in models.items():
                Xtr, Xva = transform_for_model(
                    X_train,
                    X_validation,
                    selected_idx,
                    transformer_name,
                    transformer,
                    model_name,
                )

                # A fresh model instance is required for each experiment.
                if model_name == "LogisticRegression":
                    model = LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        solver="lbfgs",
                    )
                else:
                    neg = int((y_train == 0).sum())
                    pos = int((y_train == 1).sum())
                    model = XGBClassifier(
                        n_estimators=350,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        min_child_weight=3,
                        scale_pos_weight=neg / max(pos, 1),
                        objective="binary:logistic",
                        eval_metric="aucpr",
                        tree_method="hist",
                        n_jobs=4,
                        random_state=42,
                    )

                metrics = evaluate_model(
                    model, Xtr, y_train, Xva, y_validation
                )

                result_rows.append({
                    "fold": fold_name,
                    "experiment": experiment_name,
                    "experiment_description": dict(EXPERIMENTS)[experiment_name],
                    "model": model_name,
                    "n_features": int(len(selected_idx)),
                    "n_train": int(n_train),
                    "n_validation": int(n_validation),
                    "train_illicit_prevalence": float(y_train.mean()),
                    "validation_illicit_prevalence": float(y_validation.mean()),
                    "transform": (
                        "train_fitted_robust_scaler"
                        if transformer_name == "robust"
                        else "train_fitted_yeo_johnson"
                        if transformer_name == "yeo_johnson"
                        else "train_fitted_standard_scaler_for_LR"
                        if model_name == "LogisticRegression"
                        else "none"
                    ),
                    **metrics,
                })

                print(
                    f"  {experiment_name:20s} | {model_name:20s} "
                    f"| n={len(selected_idx):3d} "
                    f"| AP={metrics['average_precision']:.4f} "
                    f"| ROC-AUC={metrics['roc_auc']:.4f}"
                )

    results = pd.DataFrame(result_rows)
    results.to_csv(OUT_DIR / "preprocessing_experiments_by_fold.csv", index=False)

    summary = (
        results.groupby(["experiment", "experiment_description", "model"])
        .agg(
            average_precision_mean=("average_precision", "mean"),
            average_precision_sd=("average_precision", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            illicit_precision_mean=("illicit_precision_at_0_5", "mean"),
            illicit_recall_mean=("illicit_recall_at_0_5", "mean"),
            macro_f1_mean=("macro_f1_at_0_5", "mean"),
            balanced_accuracy_mean=("balanced_accuracy_at_0_5", "mean"),
            n_features=("n_features", "first"),
            mean_fit_predict_seconds=("fit_predict_seconds", "mean"),
        )
        .reset_index()
        .sort_values(
            ["model", "average_precision_mean"],
            ascending=[True, False],
        )
    )
    summary.to_csv(
        OUT_DIR / "preprocessing_experiments_summary.csv", index=False
    )

    pd.DataFrame(selected_feature_rows).to_csv(
        OUT_DIR / "selected_features_by_fold.csv", index=False
    )

    config = {
        "phase": "1.6D",
        "purpose": "controlled preprocessing and feature-selection comparison",
        "experiments": {
            "P0_original": "Original 165 features",
            "P1_robust_scaler": "RobustScaler fitted on training fold only",
            "P2_yeo_johnson": "Yeo-Johnson fitted on training fold only",
            "P3_corr_099": "Greedy MI-ranked correlation filter, abs Pearson r threshold 0.99",
            "P4_corr_095": "Greedy MI-ranked correlation filter, abs Pearson r threshold 0.95",
            "P5_mi_top20": "Top 20 features by training-fold Mutual Information",
            "P6_mi_top50": "Top 50 features by training-fold Mutual Information",
        },
        "models": ["LogisticRegression", "XGBoost"],
        "folds": {
            "fold1": "train time steps 1-16; validation time steps 17-24",
            "fold2": "train time steps 1-24; validation time steps 25-34",
        },
        "primary_metric": "average_precision",
        "threshold_for_classification_metrics": 0.5,
        "final_test_time_steps_35_49_used": False,
        "feature_selection_fit_on_training_fold_only": True,
        "preprocessing_fit_on_training_fold_only": True,
        "outlier_policy": "No automatic deletion or winsorization",
        "known_dataset_limitation": (
            "The released 165 features appear to have been standardized using "
            "dataset-level statistics before this project. This script cannot "
            "reverse that upstream preprocessing."
        ),
        "correlation_filter_policy": (
            "Features are ranked by training-fold MI. Greedily retain a feature "
            "only when its absolute Pearson correlation with every retained "
            "feature is below the selected threshold."
        ),
    }
    (OUT_DIR / "preprocessing_experiment_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    # Plot AP by experiment and model, with fold means shown in the summary.
    plot_df = summary.copy()
    for model_name in ["LogisticRegression", "XGBoost"]:
        subset = plot_df[plot_df["model"] == model_name].sort_values(
            "average_precision_mean"
        )
        if subset.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(
            subset["experiment"],
            subset["average_precision_mean"],
            xerr=subset["average_precision_sd"].fillna(0),
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel("Mean Average Precision (two rolling folds)")
        ax.set_title(f"Phase 1.6D — {model_name}")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            OUT_DIR / f"preprocessing_ap_{model_name.lower()}.png",
            dpi=180,
        )
        plt.close(fig)

    print("\nPreprocessing experiment summary:")
    print(summary.to_string(index=False))
    print(f"\nResults saved to: {OUT_DIR}")
    print("Final test time steps 35-49 were not loaded or evaluated.")


if __name__ == "__main__":
    main()
