"""Phase 1.9A: label-free directed neighborhood features (development only).

    python -m src.phase1_9a_directed_neighborhood_features

Constructs one- and two-hop feature averages separately for predecessors and
successors from the Elliptic within-time-step transaction graph. Local f_001-
f_093 features are the neighborhood signals; f_094-f_165 already contain
aggregated information and are retained unchanged in the downstream baseline.

Definition, A[u,v] = 1 if u -> v:
  predecessor mean (in1)[v] = sum_{u:u->v} X[u] / in_degree[v]
  successor mean   (out1)[u] = sum_{v:u->v} X[v] / out_degree[u]
  in2 = mean over immediate predecessors' in1 vectors
  out2 = mean over immediate successors' out1 vectors

The two-hop terms are *averages of one-hop averages* (directed two-step random
walk means), NOT unique two-hop-neighbor averages or sums over paths. Nodes
without applicable neighbors receive zero plus an explicit zero-degree/count
signal. All Unknown nodes contribute feature vectors. NO class labels are read.

IMPORTANT: Full within-time-step topology is assumed available. This is a
transductive snapshot experiment, not an event-by-event real-time predictor.
Development time steps 1-34 only; 35-49 never contribute to any features.
"""
from pathlib import Path
import gzip
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1_9a"
OUT.mkdir(parents=True, exist_ok=True)
NODES = DATA / "nodes.csv.gz"
EDGES = DATA / "edges.csv.gz"
OUTPUT = DATA / "directed_neighborhood_features_dev.csv.gz"
LOCAL = [f"f_{i:03d}" for i in range(1, 94)]
DIRECTIONS = ("in1", "out1", "in2", "out2")
DEGREES = (
    "nb_in_degree", "nb_out_degree",
    "nb_in_2hop_walk_count", "nb_out_2hop_walk_count",
)
FEATURE_NAMES = [f"nb_{hop}_{feat}" for hop in DIRECTIONS for feat in LOCAL]
ALL_OUT_COLS = ["node_idx", "time_step", *DEGREES, *FEATURE_NAMES]


def read_development_nodes():
    if not NODES.is_file():
        raise FileNotFoundError(f"Missing {NODES}; run Phase 1.5 first.")
    chunks = []
    usecols = ["node_idx", "time_step", *LOCAL]
    dtypes = {"node_idx": "int64", "time_step": "int16", **{f: "float32" for f in LOCAL}}
    for part in pd.read_csv(
        NODES, compression="gzip", usecols=usecols, dtype=dtypes, chunksize=50_000
    ):
        # Canonical CSV contains all 49 steps. We encounter test rows when
        # streaming but discard them before concatenation or computation.
        development = part.loc[part["time_step"].between(1, 34)]
        if len(development):
            chunks.append(development.copy())
    if not chunks:
        raise ValueError("No development rows found (time steps 1-34).")
    nodes = pd.concat(chunks, ignore_index=True)
    if not nodes.node_idx.is_unique:
        raise ValueError("Duplicate node_idx in canonical nodes.")
    if not np.isfinite(nodes[LOCAL].to_numpy()).all():
        raise ValueError("Nonfinite original local features.")
    return nodes


def read_development_edges(nodes):
    if not EDGES.is_file():
        raise FileNotFoundError(f"Missing {EDGES}; run Phase 1.5 first.")
    valid_ids = pd.Index(nodes["node_idx"])
    edge_parts = []
    for part in pd.read_csv(EDGES, compression="gzip", chunksize=50_000):
        if not {"src_idx", "dst_idx"}.issubset(part.columns):
            raise ValueError("Expected src_idx,dst_idx in edges.csv.gz.")
        keep = part["src_idx"].isin(valid_ids) & part["dst_idx"].isin(valid_ids)
        if keep.any():
            edge_parts.append(part.loc[keep, ["src_idx", "dst_idx"]].copy())
    edges = (
        pd.concat(edge_parts, ignore_index=True)
        if edge_parts
        else pd.DataFrame(columns=["src_idx", "dst_idx"])
    )
    if edges.duplicated(["src_idx", "dst_idx"]).any():
        raise ValueError("Duplicate directed edges found; expected unique edges.")
    if (edges.src_idx == edges.dst_idx).any():
        raise ValueError("Self-loops found; inspect before aggregating.")
    time_map = nodes.set_index("node_idx")["time_step"]
    edges["time_step"] = time_map.reindex(edges.src_idx).to_numpy(dtype=np.int16)
    dest_time = time_map.reindex(edges.dst_idx).to_numpy(dtype=np.int16)
    if not np.array_equal(edges.time_step.to_numpy(), dest_time):
        raise ValueError("Found cross-timestep edges in the development graph.")
    return edges


def compute_one_step(node_ids, X, src_global, dst_global):
    """Build A and compute directed 1-hop / 2-hop local-feature aggregates."""
    n = len(node_ids)
    index = pd.Index(node_ids)
    src = index.get_indexer(np.asarray(src_global, dtype=np.int64))
    dst = index.get_indexer(np.asarray(dst_global, dtype=np.int64))
    if (src < 0).any() or (dst < 0).any():
        raise ValueError("Edge endpoints do not belong to the timestep node set.")

    A = csr_matrix(
        (np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n)
    )
    outdeg = np.asarray(A.sum(axis=1), dtype=np.float32).reshape(-1)
    indeg = np.asarray(A.sum(axis=0), dtype=np.float32).reshape(-1)
    AT = A.transpose().tocsr()

    X = np.asarray(X, dtype=np.float32, order="C")
    in1 = AT @ X
    out1 = A @ X
    np.divide(in1, indeg[:, None], out=in1, where=indeg[:, None] > 0)
    np.divide(out1, outdeg[:, None], out=out1, where=outdeg[:, None] > 0)

    in2 = AT @ in1
    out2 = A @ out1
    np.divide(in2, indeg[:, None], out=in2, where=indeg[:, None] > 0)
    np.divide(out2, outdeg[:, None], out=out2, where=outdeg[:, None] > 0)

    # True number of length-2 directed walks, rather than unique 2-hop nodes.
    in2_walks = np.asarray(AT @ indeg, dtype=np.float32)
    out2_walks = np.asarray(A @ outdeg, dtype=np.float32)

    combined = np.concatenate([in1, out1, in2, out2], axis=1)
    if not np.isfinite(combined).all():
        raise ValueError("Nonfinite neighborhood features.")
    counts = np.column_stack([indeg, outdeg, in2_walks, out2_walks])
    return counts, combined


def main():
    started = time.perf_counter()
    print("Phase 1.9A: directed 1-hop / 2-hop neighborhood features")
    print("Loading canonical development nodes (1-34) and directed edges...")
    nodes = read_development_nodes()
    edges = read_development_edges(nodes)
    print(f"Development nodes={len(nodes):,}; edges={len(edges):,}")
    groups = {int(t): g for t, g in edges.groupby("time_step", sort=False)}
    stats = []
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUTPUT, mode="wt", encoding="utf-8", newline="") as target:
        for i, (t, part) in enumerate(nodes.groupby("time_step", sort=True)):
            t = int(t)
            ep = groups.get(t)
            if ep is None:
                src = dst = np.empty(0, dtype=np.int64)
            else:
                src = ep["src_idx"].to_numpy(dtype=np.int64)
                dst = ep["dst_idx"].to_numpy(dtype=np.int64)
            node_ids = part["node_idx"].to_numpy(dtype=np.int64)
            X = part[LOCAL].to_numpy(dtype=np.float32)
            counts, embeddings = compute_one_step(node_ids, X, src, dst)
            frame = pd.DataFrame(embeddings, columns=FEATURE_NAMES, copy=False)
            for j, name in enumerate(DEGREES):
                frame.insert(j, name, counts[:, j])
            frame.insert(0, "time_step", t)
            frame.insert(0, "node_idx", node_ids)
            frame = frame[ALL_OUT_COLS]
            frame.to_csv(target, index=False, header=(i == 0), float_format="%.8g")
            stats.append({
                "time_step": t, "n_nodes": len(part), "n_edges": len(src),
                "in_degree_zero_fraction": float(np.mean(counts[:, 0] == 0)),
                "out_degree_zero_fraction": float(np.mean(counts[:, 1] == 0)),
                "in_2hop_zero_fraction": float(np.mean(counts[:, 2] == 0)),
                "out_2hop_zero_fraction": float(np.mean(counts[:, 3] == 0)),
                "mean_in_degree": float(np.mean(counts[:, 0])),
                "mean_out_degree": float(np.mean(counts[:, 1])),
                "mean_in_2hop_walks": float(np.mean(counts[:, 2])),
                "mean_out_2hop_walks": float(np.mean(counts[:, 3])),
            })
            print(
                f"  step {t:02d} n={len(part):,} e={len(src):,} | "
                f"zero-in={stats[-1]['in_degree_zero_fraction']:.3f} "
                f"zero-out={stats[-1]['out_degree_zero_fraction']:.3f}"
            )

    pd.DataFrame(stats).to_csv(OUT / "neighborhood_snapshot_summary.csv", index=False)
    manifest = {
        "phase": "1.9A",
        "development_time_steps": [1, 34],
        "final_test_rows": "Encountered only during streaming canonical input and discarded immediately; none used in features",
        "labels_read": False,
        "within_time_step_transductive": True,
        "graph_direction": "A[u,v]=1 for u->v",
        "neighbor_input_features": "93 original local features f_001-f_093",
        "n_local_features": len(LOCAL),
        "n_neighbor_feature_columns": len(FEATURE_NAMES),
        "n_degree_count_columns": len(DEGREES),
        "n_feature_columns_total": len(FEATURE_NAMES) + len(DEGREES),
        "in1": "A.T@X / in_degree, zero when in_degree=0",
        "out1": "A@X / out_degree, zero when out_degree=0",
        "in2": "A.T@in1 / in_degree; directed 2-step random-walk mean, not unique neighbors",
        "out2": "A@out1 / out_degree; directed 2-step random-walk mean, not unique neighbors",
        "in2_count": "A.T@in_degree: number of inbound two-hop walks",
        "out2_count": "A@out_degree: number of outbound two-hop walks",
        "zeros": "No valid neighbors -> zero aggregate; degree/count features disambiguate",
        "n_nodes": len(nodes),
        "n_directed_edges": len(edges),
        "output": str(OUTPUT.relative_to(ROOT)),
        "feature_precision": "float32, CSV written with 8 significant digits",
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "caveats": [
            "Full within-time-step adjacency is observed; not a real-time causal deployment evaluation.",
            "Original f_094-f_165 already include upstream aggregated features; incremental signal may be redundant.",
            "Original feature release appears globally standardized upstream; cannot undo that preprocessing.",
        ],
    }
    (OUT / "neighborhood_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"\nPhase 1.9A complete. {len(FEATURE_NAMES) + len(DEGREES)} "
        f"new features for {len(nodes):,} nodes."
    )
    print(f"Output: {OUTPUT}")
    print(f"Runtime: {manifest['runtime_seconds']}s")
    print("Final time steps 35-49 did not contribute to any calculation.")


if __name__ == "__main__":
    main()
