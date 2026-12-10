"""
Phase 1.6B — Directed graph structural feature engineering.

Features are computed independently within each time-step graph slice because
the source edge list has already been audited as same-time-step edges only.
The graph features use unlabeled topology, not transaction class labels.

Important assumption:
- This is a transductive, within-time-step setting: all observed edges in a
  time-step slice are used to characterize nodes in that slice.
- The dataset does not provide within-step event timestamps, so this script
  cannot enforce a finer event-by-event "only past edges" constraint.
- No labels (including neighbor labels) are used.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs" / "phase1_6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NODES_FILE = DATA_DIR / "nodes.csv.gz"
EDGES_FILE = DATA_DIR / "edges.csv.gz"
OUTPUT_FILE = DATA_DIR / "graph_features.csv.gz"

def main():
    if not NODES_FILE.exists() or not EDGES_FILE.exists():
        raise FileNotFoundError("Run Phase 1.5 first to create nodes.csv.gz and edges.csv.gz.")

    nodes = pd.read_csv(NODES_FILE, compression="gzip", usecols=["node_idx", "time_step"])
    edges = pd.read_csv(EDGES_FILE, compression="gzip")
    nodes["node_idx"] = nodes["node_idx"].astype("int64")
    edges["src_idx"] = edges["src_idx"].astype("int64")
    edges["dst_idx"] = edges["dst_idx"].astype("int64")

    n = len(nodes)
    if nodes["node_idx"].min() != 0 or nodes["node_idx"].max() != n - 1:
        raise ValueError("node_idx must be a contiguous 0..N-1 mapping from Phase 1.5.")

    # Fast lookup: node_idx -> time_step.
    time_by_idx = np.empty(n, dtype=np.int16)
    time_by_idx[nodes["node_idx"].to_numpy()] = nodes["time_step"].to_numpy(dtype=np.int16)
    edge_time_src = time_by_idx[edges["src_idx"].to_numpy()]
    edge_time_dst = time_by_idx[edges["dst_idx"].to_numpy()]
    if not np.array_equal(edge_time_src, edge_time_dst):
        raise ValueError("Found cross-time-step edges; this script assumes within-slice edges.")

    result_parts = []
    for t in sorted(nodes["time_step"].unique()):
        node_ids = nodes.loc[nodes["time_step"] == t, "node_idx"].to_numpy(dtype=np.int64)
        # Map global node_idx to compact local index for this slice.
        local_of_global = np.full(n, -1, dtype=np.int64)
        local_of_global[node_ids] = np.arange(len(node_ids), dtype=np.int64)

        e = edges[
            (time_by_idx[edges["src_idx"].to_numpy()] == t)
        ]
        src = local_of_global[e["src_idx"].to_numpy()]
        dst = local_of_global[e["dst_idx"].to_numpy()]
        valid = (src >= 0) & (dst >= 0)
        src, dst = src[valid], dst[valid]

        m = len(node_ids)
        out_deg = np.bincount(src, minlength=m).astype(np.float64)
        in_deg = np.bincount(dst, minlength=m).astype(np.float64)
        total_deg = in_deg + out_deg

        # Neighbor degree aggregates (direction-aware).
        out_neighbor_total = np.zeros(m, dtype=np.float64)
        out_neighbor_in = np.zeros(m, dtype=np.float64)
        out_neighbor_out = np.zeros(m, dtype=np.float64)
        in_neighbor_total = np.zeros(m, dtype=np.float64)
        in_neighbor_in = np.zeros(m, dtype=np.float64)
        in_neighbor_out = np.zeros(m, dtype=np.float64)

        if len(src):
            np.add.at(out_neighbor_total, src, total_deg[dst])
            np.add.at(out_neighbor_in, src, in_deg[dst])
            np.add.at(out_neighbor_out, src, out_deg[dst])
            np.add.at(in_neighbor_total, dst, total_deg[src])
            np.add.at(in_neighbor_in, dst, in_deg[src])
            np.add.at(in_neighbor_out, dst, out_deg[src])

        out_mean = np.divide(out_neighbor_total, out_deg, out=np.zeros(m), where=out_deg > 0)
        out_in_mean = np.divide(out_neighbor_in, out_deg, out=np.zeros(m), where=out_deg > 0)
        out_out_mean = np.divide(out_neighbor_out, out_deg, out=np.zeros(m), where=out_deg > 0)
        in_mean = np.divide(in_neighbor_total, in_deg, out=np.zeros(m), where=in_deg > 0)
        in_in_mean = np.divide(in_neighbor_in, in_deg, out=np.zeros(m), where=in_deg > 0)
        in_out_mean = np.divide(in_neighbor_out, in_deg, out=np.zeros(m), where=in_deg > 0)

        # Mean squared deviation of neighbor total degree, computed without Python loops.
        out_neighbor_sq = np.zeros(m, dtype=np.float64)
        in_neighbor_sq = np.zeros(m, dtype=np.float64)
        if len(src):
            np.add.at(out_neighbor_sq, src, total_deg[dst] ** 2)
            np.add.at(in_neighbor_sq, dst, total_deg[src] ** 2)
        out_var = np.maximum(
            np.divide(out_neighbor_sq, out_deg, out=np.zeros(m), where=out_deg > 0) - out_mean**2, 0
        )
        in_var = np.maximum(
            np.divide(in_neighbor_sq, in_deg, out=np.zeros(m), where=in_deg > 0) - in_mean**2, 0
        )

        # Number of directed length-2 walks through each node (not unique 2-hop nodes).
        out_two_hop_walks = np.zeros(m, dtype=np.float64)
        in_two_hop_walks = np.zeros(m, dtype=np.float64)
        if len(src):
            np.add.at(out_two_hop_walks, src, out_deg[dst])
            np.add.at(in_two_hop_walks, dst, in_deg[src])

        # Reciprocal directed edges: u->v and v->u both exist.
        edge_codes = set(zip(src.tolist(), dst.tolist()))
        reciprocal_out = np.zeros(m, dtype=np.float64)
        for u, v in edge_codes:
            if (v, u) in edge_codes:
                reciprocal_out[u] += 1.0

        out = pd.DataFrame({
            "node_idx": node_ids,
            "graph_in_degree": in_deg,
            "graph_out_degree": out_deg,
            "graph_total_degree": total_deg,
            "graph_out_neighbor_mean_total_degree": out_mean,
            "graph_out_neighbor_mean_in_degree": out_in_mean,
            "graph_out_neighbor_mean_out_degree": out_out_mean,
            "graph_in_neighbor_mean_total_degree": in_mean,
            "graph_in_neighbor_mean_in_degree": in_in_mean,
            "graph_in_neighbor_mean_out_degree": in_out_mean,
            "graph_out_neighbor_total_degree_std": np.sqrt(out_var),
            "graph_in_neighbor_total_degree_std": np.sqrt(in_var),
            "graph_out_2hop_walk_count": out_two_hop_walks,
            "graph_in_2hop_walk_count": in_two_hop_walks,
            "graph_reciprocal_out_edge_count": reciprocal_out,
            "graph_out_reciprocity_ratio": np.divide(
                reciprocal_out, out_deg, out=np.zeros(m), where=out_deg > 0
            ),
            "graph_is_isolate": ((in_deg + out_deg) == 0).astype(np.int8),
            "time_step": int(t)
        })
        result_parts.append(out)
        print(f"time_step={t:02d}: nodes={m:,}, edges={len(src):,}")

    graph_features = pd.concat(result_parts, ignore_index=True).sort_values("node_idx")
    if graph_features["node_idx"].duplicated().any() or len(graph_features) != n:
        raise RuntimeError("Graph feature output does not contain exactly one row per node.")
    graph_features.to_csv(OUTPUT_FILE, index=False, compression="gzip")
    graph_features.drop(columns=["node_idx", "time_step"]).describe().T.to_csv(
        OUT_DIR / "graph_feature_summary.csv"
    )
    print(f"Phase 1.6B complete: {OUTPUT_FILE}")
    print(f"Rows={len(graph_features):,}; graph features={graph_features.shape[1]-2}")

if __name__ == "__main__":
    main()
