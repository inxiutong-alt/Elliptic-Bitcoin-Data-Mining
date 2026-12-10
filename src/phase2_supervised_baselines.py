from pathlib import Path
import zipfile
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score, confusion_matrix
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_ZIP = RAW_DIR / "elliptic_txs_features.csv.zip"
CLASSES_ZIP = RAW_DIR / "elliptic_txs_classes.csv.zip"

def read_single_csv_from_zip(path, **kwargs):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV in {path.name}; found {members}")
        with zf.open(members[0]) as f:
            return pd.read_csv(f, **kwargs)

def evaluate(model, X_train, y_train, X_val, y_val, scale=False):
    start = time.time()
    if scale:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train)
        Xva = scaler.transform(X_val)
    else:
        Xtr, Xva = X_train, X_val

    model.fit(Xtr, y_train)
    prob = model.predict_proba(Xva)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
    return {
        "PR_AUC_AP": float(average_precision_score(y_val, prob)),
        "ROC_AUC": float(roc_auc_score(y_val, prob)),
        "Illicit_Precision_at_0.5": float(precision_score(y_val, pred, zero_division=0)),
        "Illicit_Recall_at_0.5": float(recall_score(y_val, pred, zero_division=0)),
        "Illicit_F1_at_0.5": float(f1_score(y_val, pred, zero_division=0)),
        "Macro_F1_at_0.5": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "Balanced_Accuracy_at_0.5": float(balanced_accuracy_score(y_val, pred)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "fit_predict_seconds": round(time.time() - start, 2)
    }

def main():
    print("Loading feature and class files...")
    features = read_single_csv_from_zip(FEATURES_ZIP, header=None)
    classes = read_single_csv_from_zip(CLASSES_ZIP)
    if features.shape[1] != 167:
        raise ValueError(f"Expected 167 columns, got {features.shape[1]}")
    features.columns = ["txId", "time_step"] + [f"f_{i:03d}" for i in range(1, 166)]
    features["txId"] = pd.to_numeric(features.txId, errors="raise").astype("int64")
    classes["txId"] = pd.to_numeric(classes.txId, errors="raise").astype("int64")
    classes["class"] = classes["class"].astype(str).str.strip().str.lower()
    df = features.merge(classes, on="txId", validate="one_to_one")

    all_cols = [f"f_{i:03d}" for i in range(1, 166)]
    local_cols = [f"f_{i:03d}" for i in range(1, 94)]
    agg_cols = [f"f_{i:03d}" for i in range(94, 166)]
    folds = {
        "fold1": {"train": (1, 16), "validation": (17, 24)},
        "fold2": {"train": (1, 24), "validation": (25, 34)}
    }

    results = []
    for fold_name, spec in folds.items():
        tr = spec["train"]
        va = spec["validation"]
        train = df[df.time_step.between(*tr) & df["class"].isin(["1", "2"])]
        val = df[df.time_step.between(*va) & df["class"].isin(["1", "2"])]
        y_train = (train["class"] == "1").astype(int).to_numpy()
        y_val = (val["class"] == "1").astype(int).to_numpy()

        print(f"\\n{fold_name}: train={len(train):,} (Illicit={y_train.sum():,}), "
              f"validation={len(val):,} (Illicit={y_val.sum():,})")

        def add_result(model_name, feature_set, result):
            results.append({
                "fold": fold_name, "model": model_name, "feature_set": feature_set,
                "n_train": len(train), "n_validation": len(val),
                "train_illicit_prevalence": float(y_train.mean()),
                "validation_illicit_prevalence": float(y_val.mean()),
                **result
            })

        Xtr = train[all_cols].to_numpy(dtype=np.float32)
        Xva = val[all_cols].to_numpy(dtype=np.float32)

        lr = LogisticRegression(max_iter=1500, class_weight="balanced", solver="lbfgs")
        add_result("LogisticRegression", "all_165",
                   evaluate(lr, Xtr, y_train, Xva, y_val, scale=True))

        dt = DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, class_weight="balanced", random_state=42
        )
        add_result("DecisionTree", "all_165",
                   evaluate(dt, Xtr, y_train, Xva, y_val, scale=False))

        neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
        xgb_params = dict(
            n_estimators=350, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            min_child_weight=3, scale_pos_weight=neg / pos,
            objective="binary:logistic", eval_metric="aucpr",
            tree_method="hist", n_jobs=4, random_state=42
        )

        xgb_all = XGBClassifier(**xgb_params)
        add_result("XGBoost", "all_165",
                   evaluate(xgb_all, Xtr, y_train, Xva, y_val, scale=False))

        for group_name, cols in [("local_93", local_cols), ("aggregated_72", agg_cols)]:
            xgb_group = XGBClassifier(**xgb_params)
            add_result(
                "XGBoost", group_name,
                evaluate(
                    xgb_group,
                    train[cols].to_numpy(dtype=np.float32), y_train,
                    val[cols].to_numpy(dtype=np.float32), y_val,
                    scale=False
                )
            )

    metrics = pd.DataFrame(results)
    metrics.to_csv(OUT_DIR / "baseline_metrics_by_fold.csv", index=False)

    summary = (metrics.groupby(["model", "feature_set"])
               .agg(PR_AUC_mean=("PR_AUC_AP", "mean"),
                    PR_AUC_sd=("PR_AUC_AP", "std"),
                    ROC_AUC_mean=("ROC_AUC", "mean"),
                    Illicit_Recall_mean=("Illicit_Recall_at_0.5", "mean"),
                    Macro_F1_mean=("Macro_F1_at_0.5", "mean"),
                    Balanced_Accuracy_mean=("Balanced_Accuracy_at_0.5", "mean"))
               .reset_index()
               .sort_values("PR_AUC_mean", ascending=False))
    summary.to_csv(OUT_DIR / "baseline_summary.csv", index=False)

    plot_df = summary.copy()
    plot_df["label"] = plot_df["model"] + " / " + plot_df["feature_set"]
    plot_df = plot_df.sort_values("PR_AUC_mean")
    ax = plot_df.plot(
        x="label", y="PR_AUC_mean", kind="barh", legend=False, figsize=(9, 5),
        xerr=plot_df["PR_AUC_sd"]
    )
    ax.set_xlabel("Mean Average Precision (PR-AUC)")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    ax.set_title("Temporal validation baseline results")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "baseline_pr_auc.png", dpi=180)
    plt.close()

    print("\\nValidation summary (mean across two folds):")
    print(summary.to_string(index=False))
    print(f"\\nResults saved to: {OUT_DIR}")
    print("NOTE: final test time steps 35–49 were not evaluated.")

if __name__ == "__main__":
    main()
