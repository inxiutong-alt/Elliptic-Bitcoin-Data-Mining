"""
Phase 1.6A — Preprocessing diagnostics and statistical feature engineering.

Important:
- Does NOT delete outliers.
- Does NOT fit transformations on validation/test data.
- The released Elliptic features appear already globally standardized; this script
  audits that property and documents it rather than blindly scaling again.
- Statistical features below are deterministic row-wise summaries. They do not
  use labels or information from other time steps.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
SPLIT_DIR = ROOT / "outputs" / "phase1_5"
OUT_DIR = ROOT / "outputs" / "phase1_6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NODES_FILE = DATA_DIR / "nodes.csv.gz"
FEATURE_COLS = [f"f_{i:03d}" for i in range(1, 166)]
LOCAL_COLS = [f"f_{i:03d}" for i in range(1, 94)]
AGG_COLS = [f"f_{i:03d}" for i in range(94, 166)]
FOLDS = {
    "fold1": ("fold1_train_node_idx.csv", "fold1_validation_node_idx.csv"),
    "fold2": ("fold2_train_node_idx.csv", "fold2_validation_node_idx.csv"),
}

def load_nodes():
    if not NODES_FILE.exists():
        raise FileNotFoundError(
            f"{NODES_FILE} not found. Run Phase 1.5 first."
        )
    df = pd.read_csv(NODES_FILE, compression="gzip")
    required = {"node_idx", "txId", "time_step", "class", *FEATURE_COLS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"nodes.csv.gz is missing columns: {sorted(missing)}")
    df["node_idx"] = df["node_idx"].astype("int64")
    df["class"] = df["class"].astype(str).str.lower().str.strip()
    return df

def make_statistical_features(df):
    """Create interpretable, row-wise summaries from the two supplied feature groups."""
    x_local = df[LOCAL_COLS].to_numpy(dtype=np.float32)
    x_agg = df[AGG_COLS].to_numpy(dtype=np.float32)
    eps = 1e-6
    out = pd.DataFrame({
        "stat_local_mean": np.mean(x_local, axis=1),
        "stat_local_std": np.std(x_local, axis=1),
        "stat_local_mean_abs": np.mean(np.abs(x_local), axis=1),
        "stat_local_positive_fraction": np.mean(x_local > 0, axis=1),
        "stat_local_extreme_fraction_abs_gt3": np.mean(np.abs(x_local) > 3, axis=1),
        "stat_agg_mean": np.mean(x_agg, axis=1),
        "stat_agg_std": np.std(x_agg, axis=1),
        "stat_agg_mean_abs": np.mean(np.abs(x_agg), axis=1),
        "stat_agg_positive_fraction": np.mean(x_agg > 0, axis=1),
        "stat_agg_extreme_fraction_abs_gt3": np.mean(np.abs(x_agg) > 3, axis=1),
        "stat_local_agg_mean_gap": np.mean(x_local, axis=1) - np.mean(x_agg, axis=1),
        "stat_local_to_agg_abs_mean_ratio": (
            np.mean(np.abs(x_local), axis=1) / (np.mean(np.abs(x_agg), axis=1) + eps)
        ),
    }, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)

def read_node_indices(filename):
    path = SPLIT_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}. Run Phase 1.5 first.")
    return pd.read_csv(path)["node_idx"].astype("int64").to_numpy()

def main():
    print("Loading canonical nodes...")
    df = load_nodes()
    print(f"Loaded {len(df):,} nodes.")

    # Check original feature scaling; this is descriptive only.
    x = df[FEATURE_COLS]
    scaling = pd.DataFrame({
        "mean": x.mean(),
        "std": x.std(),
        "min": x.min(),
        "q01": x.quantile(0.01),
        "median": x.median(),
        "q99": x.quantile(0.99),
        "max": x.max(),
        "skew": x.skew(),
        "n_unique": x.nunique()
    })
    scaling.to_csv(OUT_DIR / "original_feature_distribution.csv")
    scaling_summary = {
        "n_features": len(FEATURE_COLS),
        "features_mean_abs_lt_0_01": int((scaling["mean"].abs() < 0.01).sum()),
        "features_std_between_0_98_1_02": int(scaling["std"].between(0.98, 1.02).sum()),
        "features_abs_skew_gt_2": int((scaling["skew"].abs() > 2).sum()),
        "interpretation": (
            "The released features appear standardized. Do not assume this is "
            "train-only scaling; document this dataset-level preprocessing limitation."
        )
    }
    (OUT_DIR / "scaling_audit.json").write_text(json.dumps(scaling_summary, indent=2))

    # Outlier diagnostics use training rows only in each fold; no automatic deletion.
    outlier_rows = []
    for fold, (train_file, _) in FOLDS.items():
        train_ids = read_node_indices(train_file)
        train = df.set_index("node_idx").loc[train_ids]
        for col in FEATURE_COLS:
            s = train[col].astype(float)
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_rows.append({
                "fold": fold, "feature": col, "train_n": len(s),
                "q01": s.quantile(0.01), "q99": s.quantile(0.99),
                "iqr_lower_fence": lower, "iqr_upper_fence": upper,
                "outside_iqr_fence_fraction": float(((s < lower) | (s > upper)).mean()),
                "outside_abs3_fraction": float((s.abs() > 3).mean())
            })
    pd.DataFrame(outlier_rows).to_csv(OUT_DIR / "outlier_diagnostics_by_fold.csv", index=False)

    # Correlation diagnostics: sample training observations only, separately by fold.
    corr_rows = []
    for fold, (train_file, _) in FOLDS.items():
        train_ids = read_node_indices(train_file)
        train = df.set_index("node_idx").loc[train_ids]
        sample = train[FEATURE_COLS].sample(n=min(20000, len(train)), random_state=42)
        corr = sample.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = upper.stack().rename("abs_correlation").reset_index()
        pairs.columns = ["feature_1", "feature_2", "abs_correlation"]
        pairs = pairs[pairs["abs_correlation"] >= 0.90].sort_values(
            "abs_correlation", ascending=False
        )
        pairs.insert(0, "fold", fold)
        corr_rows.append(pairs)
    if corr_rows:
        pd.concat(corr_rows, ignore_index=True).to_csv(
            OUT_DIR / "high_correlation_pairs_by_fold.csv", index=False
        )

    # Deterministic row-wise engineered features; labels are not used.
    print("Creating row-wise statistical features...")
    stat = make_statistical_features(df)
    stat.insert(0, "node_idx", df["node_idx"].to_numpy())
    stat.to_csv(
        DATA_DIR / "statistical_features.csv.gz",
        index=False, compression="gzip"
    )

    # Mutual-information ranking is supervised feature selection.
    # Fit separately on each training fold only; never use validation/test labels.
    mi_rows = []
    for fold, (train_file, _) in FOLDS.items():
        train_ids = read_node_indices(train_file)
        train = df.set_index("node_idx").loc[train_ids]
        labeled = train[train["class"].isin(["1", "2"])]
        y = (labeled["class"] == "1").astype(int).to_numpy()
        X = labeled[FEATURE_COLS].to_numpy(dtype=np.float32)
        mi = mutual_info_classif(X, y, random_state=42, n_neighbors=3)
        ranking = pd.DataFrame({
            "fold": fold, "feature": FEATURE_COLS, "mutual_information": mi
        }).sort_values("mutual_information", ascending=False)
        ranking["rank"] = np.arange(1, len(ranking) + 1)
        mi_rows.append(ranking)
    pd.concat(mi_rows, ignore_index=True).to_csv(
        OUT_DIR / "mutual_information_ranking_by_fold.csv", index=False
    )

    print("Phase 1.6A complete.")
    print(f"Statistical features: {stat.shape[1]} columns (excluding node_idx).")
    print(f"Outputs: {OUT_DIR}")
    print(f"Generated feature file: {DATA_DIR / 'statistical_features.csv.gz'}")

if __name__ == "__main__":
    main()
