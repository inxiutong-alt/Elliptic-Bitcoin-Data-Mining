from pathlib import Path
import zipfile
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase1_5"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_ZIP = RAW_DIR / "elliptic_txs_features.csv.zip"
CLASSES_ZIP = RAW_DIR / "elliptic_txs_classes.csv.zip"
EDGES_ZIP = RAW_DIR / "elliptic_txs_edgelist.csv.zip"

def read_single_csv_from_zip(path, **kwargs):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV in {path.name}; found {members}")
        with zf.open(members[0]) as f:
            return pd.read_csv(f, **kwargs)

def main():
    print("Loading three source files...")
    features = read_single_csv_from_zip(FEATURES_ZIP, header=None)
    classes = read_single_csv_from_zip(CLASSES_ZIP)
    edges = read_single_csv_from_zip(EDGES_ZIP)

    if features.shape[1] != 167:
        raise ValueError(f"Expected 167 columns; found {features.shape[1]}")
    features.columns = ["txId", "time_step"] + [f"f_{i:03d}" for i in range(1, 166)]

    features["txId"] = pd.to_numeric(features.txId, errors="raise").astype("int64")
    classes["txId"] = pd.to_numeric(classes.txId, errors="raise").astype("int64")
    edges["txId1"] = pd.to_numeric(edges.txId1, errors="raise").astype("int64")
    edges["txId2"] = pd.to_numeric(edges.txId2, errors="raise").astype("int64")
    features["time_step"] = pd.to_numeric(features.time_step, errors="raise").astype("int64")
    classes["class"] = classes["class"].astype(str).str.strip().str.lower()

    feature_cols = [f"f_{i:03d}" for i in range(1, 166)]
    local_cols = [f"f_{i:03d}" for i in range(1, 94)]
    agg_cols = [f"f_{i:03d}" for i in range(94, 166)]

    feature_ids, class_ids = set(features.txId), set(classes.txId)
    assert features.txId.is_unique and classes.txId.is_unique
    assert feature_ids == class_ids, "Features and classes IDs differ."
    assert not edges.duplicated(["txId1", "txId2"]).any()
    assert not (edges.txId1 == edges.txId2).any()
    assert set(edges.txId1).issubset(feature_ids)
    assert set(edges.txId2).issubset(feature_ids)
    assert set(classes["class"].unique()).issubset({"1", "2", "unknown"})

    # Stable mapping sorted by txId. Use this mapping everywhere in the project.
    node_table = features[["txId", "time_step"]].sort_values("txId").reset_index(drop=True)
    node_table.insert(0, "node_idx", np.arange(len(node_table), dtype=np.int64))
    node_table = node_table.merge(classes, on="txId", how="left", validate="one_to_one")
    assert node_table["class"].notna().all()

    tx_to_idx = dict(zip(node_table.txId, node_table.node_idx))
    edge_idx = edges.copy()
    edge_idx["src_idx"] = edge_idx.txId1.map(tx_to_idx)
    edge_idx["dst_idx"] = edge_idx.txId2.map(tx_to_idx)
    assert edge_idx[["src_idx", "dst_idx"]].notna().all().all()
    edge_idx[["src_idx", "dst_idx"]] = edge_idx[["src_idx", "dst_idx"]].astype("int64")

    # Attach features in exactly the same order as node_table.
    feat_by_id = features.set_index("txId")[feature_cols]
    canonical = node_table.join(feat_by_id, on="txId", validate="one_to_one")
    assert canonical[feature_cols].notna().all().all()

    # Save portable compressed CSV outputs.
    canonical.to_csv(PROCESSED_DIR / "nodes.csv.gz", index=False, compression="gzip")
    edge_idx[["src_idx", "dst_idx"]].to_csv(
        PROCESSED_DIR / "edges.csv.gz", index=False, compression="gzip"
    )
    node_table[["node_idx", "txId", "time_step", "class"]].to_csv(
        OUT_DIR / "node_index_mapping.csv.gz", index=False, compression="gzip"
    )

    # Candidate splits: all supervised splits exclude Unknown.
    ranges = {
        "fold1_train": (1, 16),
        "fold1_validation": (17, 24),
        "fold2_train": (1, 24),
        "fold2_validation": (25, 34),
        "final_train": (1, 34),
        "final_test": (35, 49)
    }
    split_rows = []
    for name, (lo, hi) in ranges.items():
        mask_all = node_table.time_step.between(lo, hi)
        mask_lab = mask_all & node_table["class"].isin(["1", "2"])
        ids = node_table.loc[mask_lab, "node_idx"].to_numpy(dtype=np.int64)
        pd.Series(ids, name="node_idx").to_csv(OUT_DIR / f"{name}_node_idx.csv", index=False)
        part = node_table.loc[mask_lab]
        n_illicit = int((part["class"] == "1").sum())
        n_licit = int((part["class"] == "2").sum())
        n_labeled = n_illicit + n_licit
        split_rows.append({
            "split": name, "time_steps": f"{lo}-{hi}",
            "all_nodes": int(mask_all.sum()), "n_labeled": n_labeled,
            "illicit": n_illicit, "licit": n_licit,
            "unknown_excluded": int(mask_all.sum() - n_labeled),
            "illicit_prevalence_among_labeled": n_illicit / n_labeled if n_labeled else np.nan
        })

    split_summary = pd.DataFrame(split_rows)
    split_summary.to_csv(OUT_DIR / "split_summary.csv", index=False)

    config = {
        "supervised_task": "binary_illicit_vs_licit",
        "label_mapping": {"1": 1, "2": 0},
        "unknown_policy": "exclude_from_supervised_training_and_evaluation",
        "identifier_policy": "txId is key only; never a predictor",
        "time_step_policy": "metadata; excluded from default feature matrix",
        "feature_groups": {"all": feature_cols, "local": local_cols, "aggregated": agg_cols},
        "splits": {name: {"time_steps": list(rng)} for name, rng in ranges.items()},
        "metrics_primary": ["average_precision", "illicit_recall", "macro_f1"],
        "preprocessing_policy": "fit learned preprocessing on training fold only",
        "graph_policy": "preserve directed edges; inspect time-slice subgraphs"
    }
    (OUT_DIR / "experiment_config.json").write_text(json.dumps(config, indent=2))
    print(split_summary.to_string(index=False))
    print(f"Canonical nodes: {len(canonical):,}; directed edges: {len(edge_idx):,}")
    print(f"Phase 1.5 outputs saved to: {OUT_DIR}")
    print(f"Processed tables saved to: {PROCESSED_DIR}")

if __name__ == "__main__":
    main()
