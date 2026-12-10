"""Prepare label-blind held-out snapshot features for Elliptic steps 35-49.

Run after Phase 1.9A:
    python -m src.phase1_10a_prepare_final_neighborhood

Uses EXACT same compute_one_step() implementation/column names as Phase 1.9A.
Reads only node_idx, time_step, and the 93 local numerical features from the
canonical nodes table. Does NOT read the `class` column or any test labels.

The entire graph of each time step is observed (transductive snapshot).
No edges are permitted across time steps. This is not an online-prediction setup.
"""

from pathlib import Path
import hashlib
import gzip
import json
import time

import numpy as np
import pandas as pd

from src import phase1_9a_directed_neighborhood_features as phase19a

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1_10"
OUT.mkdir(parents=True, exist_ok=True)
NODES = DATA / "nodes.csv.gz"
EDGES = DATA / "edges.csv.gz"
OUTPUT = DATA / "directed_neighborhood_features_final_test.csv.gz"
MANIFEST = OUT / "final_neighborhood_manifest.json"
TEST_LO, TEST_HI = 35, 49


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_label_blind_test_nodes():
    if not NODES.exists():
        raise FileNotFoundError(f"Missing {NODES}")
    cols = ["node_idx", "time_step", *phase19a.LOCAL]
    dtypes = {
        "node_idx": "int64", "time_step": "int16",
        **{f: "float32" for f in phase19a.LOCAL},
    }
    pieces = []
    for chunk in pd.read_csv(
        NODES, compression="gzip", usecols=cols, dtype=dtypes,
        chunksize=50_000,
    ):
        keep = chunk["time_step"].between(TEST_LO, TEST_HI)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise ValueError("No held-out rows from time steps 35-49")
    nodes = pd.concat(pieces, ignore_index=True)
    if not nodes["node_idx"].is_unique:
        raise ValueError("Duplicate node_idx in test nodes")
    if not np.isfinite(nodes[phase19a.LOCAL].to_numpy()).all():
        raise ValueError("Nonfinite local feature values")
    found = sorted(nodes["time_step"].unique().tolist())
    if found != list(range(TEST_LO, TEST_HI + 1)):
        raise ValueError(f"Missing held-out steps: {found}")
    return nodes


def read_label_blind_test_edges(nodes):
    if not EDGES.exists():
        raise FileNotFoundError(f"Missing {EDGES}")
    node_ids = pd.Index(nodes["node_idx"])
    parts = []
    for chunk in pd.read_csv(
        EDGES, compression="gzip", usecols=["src_idx", "dst_idx"],
        chunksize=50_000,
    ):
        src_in = chunk["src_idx"].isin(node_ids)
        dst_in = chunk["dst_idx"].isin(node_ids)
        if (src_in ^ dst_in).any():
            raise ValueError(
                "Edge crosses the held-out 35-49 boundary. "
                "Do not silently drop an edge: inspect graph assumptions."
            )
        keep = src_in & dst_in
        if keep.any():
            parts.append(chunk.loc[keep, ["src_idx", "dst_idx"]].copy())
    if not parts:
        raise ValueError("No test-set edges found")
    edges = pd.concat(parts, ignore_index=True)
    if edges.duplicated(["src_idx", "dst_idx"]).any():
        raise ValueError("Duplicate test edges")
    if (edges["src_idx"] == edges["dst_idx"]).any():
        raise ValueError("Unexpected test self-loop")
    step_map = nodes.set_index("node_idx")["time_step"]
    edges["time_step"] = step_map.reindex(edges["src_idx"]).to_numpy(dtype="int16")
    dest_steps = step_map.reindex(edges["dst_idx"]).to_numpy(dtype="int16")
    if not np.array_equal(edges["time_step"].to_numpy(), dest_steps):
        raise ValueError("Cross-time-step test edge detected")
    return edges


def main():
    if OUTPUT.exists() or MANIFEST.exists():
        raise FileExistsError(
            f"Final feature output already exists ({OUTPUT} or {MANIFEST}). "
            "Do not overwrite a frozen feature snapshot without documenting it."
        )
    start = time.perf_counter()
    print("Phase 1.10A: label-blind final-test neighborhood preparation")
    print("Only f_001-f_093 / node IDs / time steps / edge endpoints are read; NO class labels.")
    nodes = read_label_blind_test_nodes()
    edges = read_label_blind_test_edges(nodes)
    print(f"Test snapshots: {len(nodes):,} nodes, {len(edges):,} directed edges")
    groups = {int(t): g for t, g in edges.groupby("time_step", sort=False)}
    stats = []
    temp = OUTPUT.with_name(OUTPUT.name + ".partial")
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="") as writer:
            for row_idx, (step, part) in enumerate(nodes.groupby("time_step", sort=True)):
                step = int(step)
                subset = groups.get(step)
                src = (subset["src_idx"].to_numpy(dtype="int64") if subset is not None
                       else np.empty(0, dtype="int64"))
                dst = (subset["dst_idx"].to_numpy(dtype="int64") if subset is not None
                       else np.empty(0, dtype="int64"))
                counts, aggregated = phase19a.compute_one_step(
                    part["node_idx"].to_numpy(dtype="int64"),
                    part[phase19a.LOCAL].to_numpy(dtype="float32"), src, dst,
                )
                frame = pd.DataFrame(aggregated, columns=phase19a.FEATURE_NAMES)
                for j, name in enumerate(phase19a.DEGREES):
                    frame.insert(j, name, counts[:, j])
                frame.insert(0, "time_step", step)
                frame.insert(0, "node_idx", part["node_idx"].to_numpy(dtype="int64"))
                frame = frame[phase19a.ALL_OUT_COLS]
                frame.to_csv(writer, index=False, header=(row_idx == 0), float_format="%.8g")
                stats.append({
                    "time_step": step, "n_nodes": len(part), "n_edges": len(src),
                    "zero_in_fraction": float((counts[:, 0] == 0).mean()),
                    "zero_out_fraction": float((counts[:, 1] == 0).mean()),
                })
                print(f"  step {step:02d}: nodes={len(part):,}, edges={len(src):,}")
        temp.replace(OUTPUT)
    finally:
        if temp.exists():
            temp.unlink()

    manifest = {
        "phase": "1.10A", "time_steps": [TEST_LO, TEST_HI],
        "labels_read": False,
        "snapshot_transductive": True,
        "reused_implementation": "src.phase1_9a_directed_neighborhood_features.compute_one_step",
        "n_nodes": int(len(nodes)), "n_edges": int(len(edges)),
        "n_features": len(phase19a.DEGREES) + len(phase19a.FEATURE_NAMES),
        "output_sha256": sha256_file(OUTPUT),
        "output_path": str(OUTPUT.relative_to(ROOT)),
        "runtime_seconds": round(time.perf_counter() - start, 3),
        "per_step": stats,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared test features: {OUTPUT}")
    print("No test label was accessed. Final evaluation has NOT run.")


if __name__ == "__main__":
    main()
