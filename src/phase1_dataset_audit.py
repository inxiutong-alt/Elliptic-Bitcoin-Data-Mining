from pathlib import Path
import zipfile
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_ZIP = RAW_DIR / "elliptic_txs_features.csv.zip"
CLASSES_ZIP = RAW_DIR / "elliptic_txs_classes.csv.zip"
EDGES_ZIP = RAW_DIR / "elliptic_txs_edgelist.csv.zip"

def read_single_csv_from_zip(path, **kwargs):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with zipfile.ZipFile(path) as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise ValueError(f"Expected exactly one CSV in {path.name}; found {csv_members}")
        with zf.open(csv_members[0]) as f:
            return pd.read_csv(f, **kwargs)

def main():
    print("Loading source archives...")
    features = read_single_csv_from_zip(FEATURES_ZIP, header=None)
    classes = read_single_csv_from_zip(CLASSES_ZIP)
    edges = read_single_csv_from_zip(EDGES_ZIP)

    if features.shape[1] != 167:
        raise ValueError(f"Expected 167 columns (txId, time_step, 165 features), got {features.shape[1]}")
    features.columns = ["txId", "time_step"] + [f"f_{i:03d}" for i in range(1, 166)]

    for c in ["txId"]:
        features[c] = pd.to_numeric(features[c], errors="raise").astype("int64")
        classes[c] = pd.to_numeric(classes[c], errors="raise").astype("int64")
    for c in ["txId1", "txId2"]:
        edges[c] = pd.to_numeric(edges[c], errors="raise").astype("int64")
    features["time_step"] = pd.to_numeric(features["time_step"], errors="raise").astype("int64")
    classes["class"] = classes["class"].astype(str).str.strip().str.lower()

    feat_cols = [f"f_{i:03d}" for i in range(1, 166)]
    local_cols = [f"f_{i:03d}" for i in range(1, 94)]
    agg_cols = [f"f_{i:03d}" for i in range(94, 166)]

    feature_ids, class_ids = set(features.txId), set(classes.txId)
    edge_sources, edge_targets = set(edges.txId1), set(edges.txId2)
    audit = {
        "n_transactions": int(len(features)),
        "n_numeric_features": len(feat_cols),
        "n_time_steps": int(features.time_step.nunique()),
        "time_step_min": int(features.time_step.min()),
        "time_step_max": int(features.time_step.max()),
        "n_class_rows": int(len(classes)),
        "n_directed_edges": int(len(edges)),
        "duplicate_feature_txId": int(features.txId.duplicated().sum()),
        "duplicate_class_txId": int(classes.txId.duplicated().sum()),
        "duplicate_directed_edges": int(edges.duplicated(["txId1", "txId2"]).sum()),
        "self_loops": int((edges.txId1 == edges.txId2).sum()),
        "feature_ids_missing_from_classes": int(len(feature_ids - class_ids)),
        "class_ids_missing_from_features": int(len(class_ids - feature_ids)),
        "edge_sources_missing_from_features": int(len(edge_sources - feature_ids)),
        "edge_targets_missing_from_features": int(len(edge_targets - feature_ids)),
        "missing_numeric_values": int(features[feat_cols].isna().sum().sum()),
        "infinite_numeric_values": int(np.isinf(features[feat_cols].to_numpy()).sum()),
        "constant_numeric_features": int((features[feat_cols].nunique(dropna=False) <= 1).sum())
    }
    (OUT_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

    # Assert file integrity before proceeding.
    assert audit["duplicate_feature_txId"] == 0
    assert audit["duplicate_class_txId"] == 0
    assert audit["duplicate_directed_edges"] == 0
    assert audit["self_loops"] == 0
    assert audit["feature_ids_missing_from_classes"] == 0
    assert audit["class_ids_missing_from_features"] == 0
    assert audit["edge_sources_missing_from_features"] == 0
    assert audit["edge_targets_missing_from_features"] == 0
    assert audit["missing_numeric_values"] == 0
    assert audit["infinite_numeric_values"] == 0

    data = features.merge(classes, on="txId", how="left", validate="one_to_one")
    label_map = {"1": "Illicit", "2": "Licit", "unknown": "Unknown"}
    data["label_name"] = data["class"].map(label_map)
    if data["label_name"].isna().any():
        raise ValueError("Unexpected class values detected.")

    label_counts = data.label_name.value_counts().reindex(["Illicit", "Licit", "Unknown"])
    label_summary = pd.DataFrame({
        "count": label_counts,
        "share_all_nodes": label_counts / len(data)
    })
    label_summary.to_csv(OUT_DIR / "label_summary.csv")
    ax = label_counts.plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_title("Elliptic label distribution")
    ax.set_ylabel("Number of transactions")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "label_distribution.png", dpi=180)
    plt.close()

    time_counts = (data.groupby(["time_step", "label_name"]).size()
                   .unstack(fill_value=0)
                   .reindex(columns=["Illicit", "Licit", "Unknown"], fill_value=0))
    time_counts["labeled_n"] = time_counts["Illicit"] + time_counts["Licit"]
    time_counts["illicit_share_labeled"] = (
        time_counts["Illicit"] / time_counts["labeled_n"].replace(0, np.nan)
    )
    time_counts.to_csv(OUT_DIR / "time_label_counts.csv")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    time_counts[["Illicit", "Licit", "Unknown"]].plot(kind="bar", stacked=True, ax=axes[0], width=0.9)
    axes[0].set_title("Transactions per time step by label")
    axes[0].set_ylabel("Transactions")
    time_counts["illicit_share_labeled"].plot(kind="line", marker="o", ax=axes[1])
    axes[1].set_title("Illicit prevalence among labeled transactions")
    axes[1].set_ylabel("Illicit share")
    axes[1].set_xlabel("Time step")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "temporal_label_distribution.png", dpi=180)
    plt.close()

    X = data[feat_cols]
    fsummary = pd.DataFrame({
        "mean": X.mean(), "std": X.std(), "min": X.min(),
        "q01": X.quantile(.01), "median": X.median(),
        "q99": X.quantile(.99), "max": X.max(),
        "skew": X.skew(), "n_unique": X.nunique()
    })
    fsummary.to_csv(OUT_DIR / "feature_summary.csv")
    print("Features with |mean| < 0.01:", int((fsummary["mean"].abs() < .01).sum()), "/", len(feat_cols))
    print("Features with std in [0.98, 1.02]:", int(fsummary["std"].between(.98, 1.02).sum()), "/", len(feat_cols))
    print("Features with |skew| > 2:", int((fsummary["skew"].abs() > 2).sum()), "/", len(feat_cols))

    group_summary = pd.DataFrame({
        "group": ["Local (93)", "Aggregated (72)"],
        "n_features": [len(local_cols), len(agg_cols)],
        "mean_abs_feature_mean": [X[local_cols].mean().abs().mean(), X[agg_cols].mean().abs().mean()],
        "median_feature_std": [X[local_cols].std().median(), X[agg_cols].std().median()],
        "median_abs_skew": [X[local_cols].skew().abs().median(), X[agg_cols].skew().abs().median()]
    })
    group_summary.to_csv(OUT_DIR / "local_vs_aggregated_summary.csv", index=False)

    sample_X = X.sample(n=min(30000, len(X)), random_state=42)
    corr = sample_X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr = upper.stack().rename("abs_corr").reset_index()
    high_corr.columns = ["feature_1", "feature_2", "abs_corr"]
    high_corr = high_corr[high_corr.abs_corr >= .95].sort_values("abs_corr", ascending=False)
    high_corr.to_csv(OUT_DIR / "high_correlation_pairs_sample.csv", index=False)

    # Directed graph diagnostics; per-time-step subgraphs are examined.
    tx_to_time = dict(zip(features.txId, features.time_step))
    G = nx.DiGraph()
    G.add_nodes_from(features.txId.tolist())
    G.add_edges_from(edges[["txId1", "txId2"]].itertuples(index=False, name=None))
    edge_time_consistent = all(tx_to_time[u] == tx_to_time[v] for u, v in G.edges())
    graph_rows = []
    for t in sorted(features.time_step.unique()):
        nodes_t = features.loc[features.time_step == t, "txId"].tolist()
        H = G.subgraph(nodes_t)
        graph_rows.append({
            "time_step": int(t),
            "nodes": H.number_of_nodes(),
            "edges": H.number_of_edges(),
            "weakly_connected_components": nx.number_weakly_connected_components(H),
            "strongly_connected_components": nx.number_strongly_connected_components(H),
            "is_dag": nx.is_directed_acyclic_graph(H),
            "isolates": len(list(nx.isolates(H)))
        })
    pd.DataFrame(graph_rows).to_csv(OUT_DIR / "graph_structure_by_time.csv", index=False)
    degree = pd.DataFrame({
        "txId": list(G.nodes()),
        "in_degree": [d for _, d in G.in_degree()],
        "out_degree": [d for _, d in G.out_degree()]
    })
    degree.to_csv(OUT_DIR / "node_degrees.csv.gz", index=False, compression="gzip")

    print("All edge endpoints same time_step:", edge_time_consistent)
    print("Graph nodes / edges:", G.number_of_nodes(), G.number_of_edges())
    print(f"Phase 1 outputs saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
