"""
Phase 1.6C — Feature-group ablation with fold-specific feature selection.

Uses the canonical Phase 1.5 node_idx split files (not fresh time filtering).
All feature selection is fitted on the corresponding training fold only.
The final test split (time steps 35-49) is not loaded or evaluated.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, balanced_accuracy_score
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
SPLIT_DIR = ROOT / "outputs" / "phase1_5"
OUT_DIR = ROOT / "outputs" / "phase1_6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NODES_FILE = DATA_DIR / "nodes.csv.gz"
STAT_FILE = DATA_DIR / "statistical_features.csv.gz"
GRAPH_FILE = DATA_DIR / "graph_features.csv.gz"

ALL_COLS = [f"f_{i:03d}" for i in range(1, 166)]
LOCAL_COLS = [f"f_{i:03d}" for i in range(1, 94)]
AGG_COLS = [f"f_{i:03d}" for i in range(94, 166)]
FOLDS = {
    "fold1": ("fold1_train_node_idx.csv", "fold1_validation_node_idx.csv"),
    "fold2": ("fold2_train_node_idx.csv", "fold2_validation_node_idx.csv"),
}

def read_ids(filename):
    path = SPLIT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run Phase 1.5 first.")
    return pd.read_csv(path)["node_idx"].astype("int64").to_numpy()

def load_merged_features():
    for p in [NODES_FILE, STAT_FILE, GRAPH_FILE]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run Phase 1.6A and 1.6B first.")
    nodes = pd.read_csv(NODES_FILE, compression="gzip")
    stat = pd.read_csv(STAT_FILE, compression="gzip")
    graph = pd.read_csv(GRAPH_FILE, compression="gzip")
    df = nodes.merge(stat, on="node_idx", validate="one_to_one")
    df = df.merge(graph.drop(columns=["time_step"]), on="node_idx", validate="one_to_one")
    return df.set_index("node_idx", drop=False)

def metrics_at_default_threshold(y, p):
    pred = (p >= 0.5).astype(int)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "illicit_precision_at_0_5": float(precision_score(y, pred, zero_division=0)),
        "illicit_recall_at_0_5": float(recall_score(y, pred, zero_division=0)),
        "illicit_f1_at_0_5": float(f1_score(y, pred, zero_division=0)),
        "macro_f1_at_0_5": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, pred))
    }

def main():
    df = load_merged_features()
    graph_cols = [c for c in df.columns if c.startswith("graph_")]
    stat_cols = [c for c in df.columns if c.startswith("stat_")]
    feature_sets = {
        "original_all_165": ALL_COLS,
        "local_93": LOCAL_COLS,
        "aggregated_72": AGG_COLS,
        "graph_only": graph_cols,
        "original_plus_graph": ALL_COLS + graph_cols,
        "original_plus_statistical": ALL_COLS + stat_cols,
        "all_views": ALL_COLS + stat_cols + graph_cols,
    }

    rows = []
    selected_rows = []
    for fold, (train_file, val_file) in FOLDS.items():
        train_ids, val_ids = read_ids(train_file), read_ids(val_file)
        train = df.loc[train_ids]
        val = df.loc[val_ids]
        train = train[train["class"].isin(["1", "2"])]
        val = val[val["class"].isin(["1", "2"])]

        y_train = (train["class"] == "1").astype(int).to_numpy()
        y_val = (val["class"] == "1").astype(int).to_numpy()
        neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
        params = dict(
            n_estimators=350, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            min_child_weight=3, scale_pos_weight=neg / max(pos, 1),
            objective="binary:logistic", eval_metric="aucpr",
            tree_method="hist", n_jobs=4, random_state=42
        )

        print(f"\n{fold}: train={len(train):,}, validation={len(val):,}, "
              f"train illicit={y_train.mean():.3f}, validation illicit={y_val.mean():.3f}")

        for set_name, cols in feature_sets.items():
            X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float32)
            X_val = val[cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float32)
            model = XGBClassifier(**params)
            start = time.time()
            model.fit(X_train, y_train)
            prob = model.predict_proba(X_val)[:, 1]
            rows.append({
                "fold": fold, "feature_set": set_name, "n_features": len(cols),
                "n_train": len(train), "n_validation": len(val),
                "train_illicit_prevalence": float(y_train.mean()),
                "validation_illicit_prevalence": float(y_val.mean()),
                **metrics_at_default_threshold(y_val, prob),
                "fit_predict_seconds": round(time.time() - start, 2)
            })
            print(f"  {set_name:28s} AP={rows[-1]['average_precision']:.4f}")

        # Fold-specific supervised feature selection: MI is fitted on training only.
        candidate_cols = ALL_COLS + stat_cols + graph_cols
        X_mi = train[candidate_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float32)
        mi = mutual_info_classif(X_mi, y_train, random_state=42, n_neighbors=3)
        ranking = pd.DataFrame({"fold": fold, "feature": candidate_cols, "mutual_information": mi})
        ranking = ranking.sort_values("mutual_information", ascending=False).reset_index(drop=True)
        ranking["rank"] = np.arange(1, len(ranking) + 1)
        selected_rows.append(ranking)
        top_cols = ranking.head(min(50, len(ranking)))["feature"].tolist()

        X_train = train[top_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float32)
        X_val = val[top_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(dtype=np.float32)
        selected_model = XGBClassifier(**params)
        start = time.time()
        selected_model.fit(X_train, y_train)
        prob = selected_model.predict_proba(X_val)[:, 1]
        rows.append({
            "fold": fold, "feature_set": "top50_MI_train_only", "n_features": len(top_cols),
            "n_train": len(train), "n_validation": len(val),
            "train_illicit_prevalence": float(y_train.mean()),
            "validation_illicit_prevalence": float(y_val.mean()),
            **metrics_at_default_threshold(y_val, prob),
            "fit_predict_seconds": round(time.time() - start, 2)
        })
        print(f"  {'top50_MI_train_only':28s} AP={rows[-1]['average_precision']:.4f}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_DIR / "feature_ablation_by_fold.csv", index=False)
    summary = (metrics.groupby("feature_set")
               .agg(average_precision_mean=("average_precision", "mean"),
                    average_precision_sd=("average_precision", "std"),
                    roc_auc_mean=("roc_auc", "mean"),
                    illicit_recall_mean=("illicit_recall_at_0_5", "mean"),
                    macro_f1_mean=("macro_f1_at_0_5", "mean"),
                    n_features=("n_features", "first"))
               .reset_index()
               .sort_values("average_precision_mean", ascending=False))
    summary.to_csv(OUT_DIR / "feature_ablation_summary.csv", index=False)
    pd.concat(selected_rows, ignore_index=True).to_csv(
        OUT_DIR / "mutual_information_ranking_engineered_by_fold.csv", index=False
    )
    print("\nFeature ablation summary:")
    print(summary.to_string(index=False))
    print("\nFinal test time steps 35-49 were not loaded or evaluated.")

if __name__ == "__main__":
    main()
