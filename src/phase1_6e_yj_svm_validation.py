"""
Phase 1.6E — Validate Yeo-Johnson and extend linear / nonlinear classifiers.

E1: Logistic Regression with Yeo-Johnson, tuning C.
    Includes raw-feature Logistic Regression controls with the same C values.
E2: Linear SVM (LinearSVC) with Yeo-Johnson, tuning C.
E3: RBF-SVM using a Nyström approximation of the RBF kernel, after Yeo-Johnson.
E4: Linear SVM (LinearSVC) on raw features, tuning C.
E5: Train-fitted Yeo-Johnson distribution diagnostics.

All transformations and models are fitted on the Phase 1.5 training fold only.
The validation folds are used for model comparison; the final test period
(time steps 35-49) is never loaded or evaluated.

Practical note:
Exact RBF SVC training can be very expensive for 16k-24k rows. E3 therefore
uses sklearn's Nyström approximation to the RBF kernel followed by LinearSVC.
This is an approximate kernel SVM, and must be described as such in the report.
"""

from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_DIR = PROJECT_ROOT / "outputs" / "phase1_5"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase1_6e"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NODES_FILE = DATA_DIR / "nodes.csv.gz"
FEATURE_COLS = [f"f_{i:03d}" for i in range(1, 166)]

FOLDS = {
    "fold1": ("fold1_train_node_idx.csv", "fold1_validation_node_idx.csv"),
    "fold2": ("fold2_train_node_idx.csv", "fold2_validation_node_idx.csv"),
}

LR_C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
LINEAR_SVM_C_VALUES = [0.01, 0.1, 1.0, 10.0]
RBF_SVM_C_VALUES = [0.1, 1.0, 10.0]
RBF_GAMMA_MULTIPLIERS = [0.25, 1.0, 4.0]
NYSTROEM_COMPONENTS = 500
RANDOM_STATE = 42


def load_nodes():
    if not NODES_FILE.exists():
        raise FileNotFoundError(
            f"Missing {NODES_FILE}. Run Phase 1.5 first."
        )

    df = pd.read_csv(NODES_FILE, compression="gzip")
    required = {"node_idx", "class", *FEATURE_COLS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"nodes.csv.gz is missing columns: {sorted(missing)}")
    if df["node_idx"].duplicated().any():
        raise ValueError("node_idx must be unique.")

    df["node_idx"] = df["node_idx"].astype("int64")
    df["class"] = df["class"].astype(str).str.strip().str.lower()
    return df.set_index("node_idx", drop=False)


def read_ids(filename):
    path = SPLIT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}. Run Phase 1.5 first.")
    ids = pd.read_csv(path)["node_idx"].astype("int64").to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate node_idx values in {path.name}.")
    return ids


def load_fold(df, train_file, validation_file):
    train_ids = read_ids(train_file)
    val_ids = read_ids(validation_file)

    missing_train = np.setdiff1d(train_ids, df.index.to_numpy())
    missing_val = np.setdiff1d(val_ids, df.index.to_numpy())
    if len(missing_train) or len(missing_val):
        raise ValueError(
            f"Split IDs missing: train={len(missing_train)}, validation={len(missing_val)}"
        )

    train = df.loc[train_ids]
    val = df.loc[val_ids]

    train = train[train["class"].isin(["1", "2"])]
    val = val[val["class"].isin(["1", "2"])]

    X_train = train[FEATURE_COLS].to_numpy(dtype=np.float64)
    X_val = val[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_train = (train["class"] == "1").astype(np.int8).to_numpy()
    y_val = (val["class"] == "1").astype(np.int8).to_numpy()

    if len(np.unique(y_train)) != 2 or len(np.unique(y_val)) != 2:
        raise ValueError("Both classes must occur in train and validation.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Non-finite feature values found.")

    return X_train, y_train, X_val, y_val, len(train), len(val)


def transform_features(X_train, X_val):
    """Fit both transforms on training rows only."""
    yj = PowerTransformer(method="yeo-johnson", standardize=True)
    X_train_yj = yj.fit_transform(X_train)
    X_val_yj = yj.transform(X_val)

    raw_scaler = StandardScaler()
    X_train_raw_scaled = raw_scaler.fit_transform(X_train)
    X_val_raw_scaled = raw_scaler.transform(X_val)

    return {
        "yj": (X_train_yj, X_val_yj, yj),
        "raw_scaled": (X_train_raw_scaled, X_val_raw_scaled, raw_scaler),
    }


def evaluate_scores(y_true, scores, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "illicit_precision": float(precision_score(y_true, predictions, zero_division=0)),
        "illicit_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "illicit_f1": float(f1_score(y_true, predictions, zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fit_and_evaluate(model, X_train, y_train, X_val, y_val):
    start = time.time()
    caught = []
    with warnings.catch_warnings(record=True) as warning_list:
        warnings.simplefilter("always")
        model.fit(X_train, y_train)
        caught = [str(w.message) for w in warning_list]

    scores = model.decision_function(X_val)
    predictions = (scores >= 0).astype(np.int8)

    result = evaluate_scores(y_val, scores, predictions)
    result["fit_seconds"] = round(time.time() - start, 3)
    result["n_iter"] = (
        int(np.max(model.n_iter_))
        if hasattr(model, "n_iter_")
        else np.nan
    )
    result["convergence_warning"] = bool(caught)
    result["warning_message"] = " | ".join(caught)
    return result


def distribution_diagnostics(
    fold_name, X_train, X_val, X_train_yj, X_val_yj, transformer
):
    def skew_series(matrix):
        return pd.DataFrame(matrix, columns=FEATURE_COLS).skew(axis=0)

    raw_train_skew = skew_series(X_train)
    yj_train_skew = skew_series(X_train_yj)
    raw_val_skew = skew_series(X_val)
    yj_val_skew = skew_series(X_val_yj)

    rows = []
    for i, feature in enumerate(FEATURE_COLS):
        rows.append({
            "fold": fold_name,
            "feature": feature,
            "lambda": float(transformer.lambdas_[i]),
            "raw_train_skew": float(raw_train_skew.iloc[i]),
            "yj_train_skew": float(yj_train_skew.iloc[i]),
            "raw_validation_skew": float(raw_val_skew.iloc[i]),
            "yj_validation_skew": float(yj_val_skew.iloc[i]),
            "absolute_train_skew_reduction": (
                abs(float(raw_train_skew.iloc[i])) -
                abs(float(yj_train_skew.iloc[i]))
            ),
        })

    return rows


def distribution_summary(diag_df):
    rows = []
    for fold, part in diag_df.groupby("fold"):
        for split in ["train", "validation"]:
            raw = part[f"raw_{split}_skew"].abs()
            transformed = part[f"yj_{split}_skew"].abs()
            rows.append({
                "fold": fold,
                "dataset": split,
                "n_features": len(part),
                "raw_features_abs_skew_gt_2": int((raw > 2).sum()),
                "yj_features_abs_skew_gt_2": int((transformed > 2).sum()),
                "raw_median_abs_skew": float(raw.median()),
                "yj_median_abs_skew": float(transformed.median()),
                "raw_mean_abs_skew": float(raw.mean()),
                "yj_mean_abs_skew": float(transformed.mean()),
                "raw_max_abs_skew": float(raw.max()),
                "yj_max_abs_skew": float(transformed.max()),
            })
    return pd.DataFrame(rows)


def append_result(
    rows, fold, experiment, model_name, C, gamma_multiplier,
    n_train, n_val, y_train, y_val, n_features, result
):
    rows.append({
        "fold": fold,
        "experiment": experiment,
        "model": model_name,
        "C": float(C),
        "gamma_multiplier": (
            float(gamma_multiplier) if gamma_multiplier is not None else np.nan
        ),
        "n_features": int(n_features),
        "n_train": int(n_train),
        "n_validation": int(n_val),
        "train_illicit_prevalence": float(y_train.mean()),
        "validation_illicit_prevalence": float(y_val.mean()),
        **result,
    })


def main():
    print("Loading canonical nodes and Phase 1.5 splits...")
    df = load_nodes()
    print(f"Canonical nodes: {len(df):,}")

    result_rows = []
    diagnostic_rows = []

    for fold_name, (train_file, val_file) in FOLDS.items():
        (
            X_train, y_train, X_val, y_val, n_train, n_val
        ) = load_fold(df, train_file, val_file)

        transformed = transform_features(X_train, X_val)
        X_train_yj, X_val_yj, yj_transformer = transformed["yj"]
        X_train_raw, X_val_raw, _ = transformed["raw_scaled"]

        print(
            f"\n{fold_name}: train={n_train:,}, validation={n_val:,}, "
            f"train illicit={y_train.mean():.4f}, "
            f"validation illicit={y_val.mean():.4f}"
        )

        diagnostic_rows.extend(distribution_diagnostics(
            fold_name, X_train, X_val, X_train_yj, X_val_yj, yj_transformer
        ))

        # E1: Logistic Regression; raw controls and Yeo-Johnson, same C grid.
        for representation, Xtr, Xva in [
            ("raw_standardized", X_train_raw, X_val_raw),
            ("yeo_johnson", X_train_yj, X_val_yj),
        ]:
            for C in LR_C_VALUES:
                model = LogisticRegression(
                    C=C,
                    max_iter=5000,
                    tol=1e-4,
                    class_weight="balanced",
                    solver="lbfgs",
                )
                result = fit_and_evaluate(model, Xtr, y_train, Xva, y_val)
                experiment = (
                    "E1_LR_YeoJohnson" if representation == "yeo_johnson"
                    else "E1_LR_RawControl"
                )
                append_result(
                    result_rows, fold_name, experiment, "LogisticRegression",
                    C, None, n_train, n_val, y_train, y_val, Xtr.shape[1], result
                )
                print(
                    f"  {experiment:23s} C={C:<6g} "
                    f"AP={result['average_precision']:.4f} "
                    f"ROC-AUC={result['roc_auc']:.4f} "
                    f"convergence_warning={result['convergence_warning']}"
                )

        # E2: Linear SVM with Yeo-Johnson.
        for C in LINEAR_SVM_C_VALUES:
            model = LinearSVC(
                C=C,
                class_weight="balanced",
                dual="auto",
                max_iter=20000,
                random_state=RANDOM_STATE,
            )
            result = fit_and_evaluate(
                model, X_train_yj, y_train, X_val_yj, y_val
            )
            append_result(
                result_rows, fold_name, "E2_LinearSVM_YeoJohnson",
                "LinearSVC", C, None, n_train, n_val, y_train, y_val,
                X_train_yj.shape[1], result
            )
            print(
                f"  {'E2_LinearSVM_YeoJohnson':23s} C={C:<6g} "
                f"AP={result['average_precision']:.4f} "
                f"ROC-AUC={result['roc_auc']:.4f} "
                f"convergence_warning={result['convergence_warning']}"
            )

        # E4: Linear SVM on raw features with train-fitted StandardScaler.
        for C in LINEAR_SVM_C_VALUES:
            model = LinearSVC(
                C=C,
                class_weight="balanced",
                dual="auto",
                max_iter=20000,
                random_state=RANDOM_STATE,
            )
            result = fit_and_evaluate(
                model, X_train_raw, y_train, X_val_raw, y_val
            )
            append_result(
                result_rows, fold_name, "E4_LinearSVM_Raw",
                "LinearSVC", C, None, n_train, n_val, y_train, y_val,
                X_train_raw.shape[1], result
            )
            print(
                f"  {'E4_LinearSVM_Raw':23s} C={C:<6g} "
                f"AP={result['average_precision']:.4f} "
                f"ROC-AUC={result['roc_auc']:.4f} "
                f"convergence_warning={result['convergence_warning']}"
            )

        # E3: RBF kernel SVM approximation via Nyström features.
        # gamma='scale' analogue, then test multipliers around that reference.
        variance = float(np.var(X_train_yj))
        gamma_base = 1.0 / (X_train_yj.shape[1] * variance) if variance > 0 else 1.0
        n_components = min(NYSTROEM_COMPONENTS, len(X_train_yj))

        for gamma_multiplier in RBF_GAMMA_MULTIPLIERS:
            gamma = gamma_base * gamma_multiplier
            feature_map = Nystroem(
                kernel="rbf",
                gamma=gamma,
                n_components=n_components,
                random_state=RANDOM_STATE,
            )
            map_start = time.time()
            Z_train = feature_map.fit_transform(X_train_yj)
            Z_val = feature_map.transform(X_val_yj)
            map_seconds = round(time.time() - map_start, 3)

            for C in RBF_SVM_C_VALUES:
                model = LinearSVC(
                    C=C,
                    class_weight="balanced",
                    dual="auto",
                    max_iter=20000,
                    random_state=RANDOM_STATE,
                )
                result = fit_and_evaluate(
                    model, Z_train, y_train, Z_val, y_val
                )
                result["kernel_map_fit_transform_seconds"] = map_seconds
                append_result(
                    result_rows, fold_name,
                    "E3_RBF_SVM_YeoJohnson_Nystroem",
                    "RBF_SVM_Nystroem_LinearSVC", C, gamma_multiplier,
                    n_train, n_val, y_train, y_val, n_components, result
                )
                print(
                    f"  {'E3_RBF_SVM_Nystroem':23s} "
                    f"gamma_mult={gamma_multiplier:<4g} C={C:<5g} "
                    f"AP={result['average_precision']:.4f} "
                    f"ROC-AUC={result['roc_auc']:.4f} "
                    f"convergence_warning={result['convergence_warning']}"
                )

    results = pd.DataFrame(result_rows)
    results.to_csv(OUT_DIR / "phase1_6e_model_results_by_fold.csv", index=False)

    summary = (
        results.groupby(
            ["experiment", "model", "C", "gamma_multiplier"],
            dropna=False,
        )
        .agg(
            average_precision_mean=("average_precision", "mean"),
            average_precision_sd=("average_precision", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            illicit_precision_mean=("illicit_precision", "mean"),
            illicit_recall_mean=("illicit_recall", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            n_features=("n_features", "first"),
            mean_fit_seconds=("fit_seconds", "mean"),
            any_convergence_warning=("convergence_warning", "max"),
        )
        .reset_index()
        .sort_values(["experiment", "average_precision_mean"], ascending=[True, False])
    )
    summary.to_csv(OUT_DIR / "phase1_6e_model_results_summary.csv", index=False)

    # Best validation configuration per experiment; this is for development
    # only and must not be presented as an unbiased final-test estimate.
    best = (
        summary.sort_values("average_precision_mean", ascending=False)
        .groupby("experiment", as_index=False, sort=False)
        .head(1)
        .reset_index(drop=True)
    )
    best.to_csv(OUT_DIR / "phase1_6e_best_configurations.csv", index=False)

    diagnostics = pd.DataFrame(diagnostic_rows)
    diagnostics.to_csv(
        OUT_DIR / "phase1_6e_yeojohnson_distribution_by_fold.csv", index=False
    )
    dist_summary = distribution_summary(diagnostics)
    dist_summary.to_csv(
        OUT_DIR / "phase1_6e_yeojohnson_distribution_summary.csv", index=False
    )

    config = {
        "phase": "1.6E",
        "folds": {
            "fold1": "train time steps 1-16; validation time steps 17-24",
            "fold2": "train time steps 1-24; validation time steps 25-34",
        },
        "experiments": {
            "E1_LR_YeoJohnson": {
                "description": "Logistic Regression after train-fitted Yeo-Johnson",
                "C_values": LR_C_VALUES,
            },
            "E1_LR_RawControl": {
                "description": "Raw features with train-fitted StandardScaler control",
                "C_values": LR_C_VALUES,
            },
            "E2_LinearSVM_YeoJohnson": {
                "description": "LinearSVC after train-fitted Yeo-Johnson",
                "C_values": LINEAR_SVM_C_VALUES,
            },
            "E3_RBF_SVM_YeoJohnson_Nystroem": {
                "description": "RBF kernel approximation via Nyström + LinearSVC",
                "C_values": RBF_SVM_C_VALUES,
                "gamma_multipliers": RBF_GAMMA_MULTIPLIERS,
                "nystroem_components": NYSTROEM_COMPONENTS,
            },
            "E4_LinearSVM_Raw": {
                "description": "LinearSVC on raw features with train-fitted StandardScaler",
                "C_values": LINEAR_SVM_C_VALUES,
            },
            "E5_Distribution_Diagnostics": {
                "description": "Train-fitted Yeo-Johnson skewness and lambda diagnostics"
            },
        },
        "class_imbalance": "class_weight='balanced'",
        "primary_metric": "average_precision",
        "ranking_metrics_use": "decision_function scores",
        "classification_metrics_use": "decision score >= 0",
        "all_transformers_fit_on_training_fold_only": True,
        "validation_used_for_model_comparison": True,
        "final_test_time_steps_35_49_loaded_or_evaluated": False,
        "rbf_note": (
            "E3 uses a Nyström approximation of the RBF kernel followed by "
            "LinearSVC. It is not an exact full-kernel SVC fit."
        ),
        "dataset_note": (
            "The released Elliptic features appear to have been standardized "
            "upstream using dataset-level statistics. This script cannot undo "
            "that prior preprocessing."
        ),
    }
    (OUT_DIR / "phase1_6e_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    # Plot the best mean AP per experiment.
    plot_data = best.sort_values("average_precision_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    labels = [
        f"{r.experiment} | C={r.C:g}" +
        (f" | gamma×{r.gamma_multiplier:g}" if pd.notna(r.gamma_multiplier) else "")
        for r in plot_data.itertuples()
    ]
    ax.barh(labels, plot_data["average_precision_mean"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean Average Precision (two rolling validation folds)")
    ax.set_title("Phase 1.6E — Best validation AP by experiment")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase1_6e_best_validation_ap.png", dpi=180)
    plt.close(fig)

    print("\nBest validation configurations (development comparison only):")
    display_cols = [
        "experiment", "model", "C", "gamma_multiplier",
        "average_precision_mean", "average_precision_sd",
        "roc_auc_mean", "n_features",
    ]
    print(best[display_cols].to_string(index=False))
    print("\nYeo-Johnson distribution summary:")
    print(dist_summary.to_string(index=False))
    print(f"\nResults saved to: {OUT_DIR}")
    print("Final test time steps 35-49 were not loaded or evaluated.")


if __name__ == "__main__":
    main()
