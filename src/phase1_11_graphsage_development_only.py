"""Phase 1.11: development-only, inductive-across-snapshots GraphSAGE audit.

    python -m src.phase1_11_graphsage_development_only
    python -m src.phase1_11_graphsage_development_only --smoke

Requires torch, numpy, scipy, pandas, scikit-learn. No torch_geometric.
Reads ONLY development time steps <=34; never scores final steps 35-49.
Training folds (1..16,1..24) and validation (17..24,25..34) are
DISJOINT graphs: validation nodes/features cannot influence training loss.
All unlabeled nodes in the train graphs contribute feature/topology information,
but ONLY known-class nodes contribute to BCE training loss. Validation uses
labeled nodes only for checkpoint selection and metrics. No pseudo labels.

Model: two directed mean-aggregation GraphSAGE layers:
  h_v = W_self*x_v + W_in*mean_{u->v}(x_u)
                    + W_out*mean_{v->w}(x_w).
A no-edge and a degree-preserving shuffled-edge control isolate graph signal.
Views: Local-93 versus All-165. Each fold fits its own StandardScaler on
training-snapshot nodes (known + Unknown), then applies it to validation.
No BatchNorm; no cross-time edges. Full within-snapshot topology visible.
This is NOT real-time event-by-event fraud detection.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit("Install PyTorch first: python -m pip install torch") from exc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
NODES = DATA / "nodes.csv.gz"
EDGES = DATA / "edges.csv.gz"
FEATURES = [f"f_{i:03d}" for i in range(1, 166)]
FOLDS = {
    "fold1": ((1, 16), (17, 24)),
    "fold2": ((1, 24), (25, 34)),
}
VIEWS = {"local93": FEATURES[:93], "all165": FEATURES}
STRUCTURES = ("directed", "no_edges", "shuffled_edges")
SEEDS = (42, 52, 62)


def load_development():
    if not NODES.exists() or not EDGES.exists():
        raise FileNotFoundError("Canonical nodes/edges missing: run Phase 1.5 first")
    frames = []
    required = ["node_idx", "time_step", "class", *FEATURES]
    # Canonical CSV spans all periods. Filter each chunk immediately and never
    # retain or process any final time step in downstream computations.
    for part in pd.read_csv(NODES, usecols=required, chunksize=30000):
        keep = part.loc[part.time_step.between(1, 34)].copy()
        if len(keep):
            frames.append(keep)
    nodes = pd.concat(frames, ignore_index=True)
    nodes["class"] = nodes["class"].astype(str).str.lower().str.strip()
    if not nodes["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Unexpected class labels")
    if nodes.node_idx.duplicated().any() or not nodes.time_step.between(1, 34).all():
        raise ValueError("Invalid development node table")
    X = nodes[FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("NaN or infinite values in original features")
    nodes = nodes[["node_idx", "time_step", "class"]].copy()
    nodes["node_idx"] = nodes.node_idx.astype(np.int64)
    nodes["time_step"] = nodes.time_step.astype(np.int16)
    dev_ids = pd.Index(nodes.node_idx)
    edge_parts = []
    for part in pd.read_csv(EDGES, usecols=["src_idx", "dst_idx"], chunksize=50000):
        sub = part.loc[part.src_idx.isin(dev_ids) & part.dst_idx.isin(dev_ids)]
        if len(sub):
            edge_parts.append(sub.copy())
    edges = pd.concat(edge_parts, ignore_index=True)
    t_map = nodes.set_index("node_idx").time_step
    edges["time_step"] = t_map.loc[edges.src_idx].to_numpy(dtype=np.int16)
    if not np.array_equal(edges.time_step.to_numpy(), t_map.loc[edges.dst_idx].to_numpy(dtype=np.int16)):
        raise ValueError("Cross-time-step development edges")
    if edges.duplicated(["src_idx", "dst_idx"]).any() or (edges.src_idx == edges.dst_idx).any():
        raise ValueError("Duplicate or self-loop edges detected")
    print(f"Dev: {len(nodes):,} nodes, {len(edges):,} edges; final steps 35-49 excluded")
    return nodes, X, edges


def slice_stage(nodes, X, edges, lo, hi):
    keep = nodes.time_step.between(lo, hi).to_numpy()
    stage_nodes = nodes.loc[keep].reset_index(drop=True)
    Xstage = X[keep]
    e = edges.loc[edges.time_step.between(lo, hi)].copy()
    lookup = pd.Index(stage_nodes.node_idx.to_numpy())
    src = lookup.get_indexer(e.src_idx.to_numpy(dtype=np.int64))
    dst = lookup.get_indexer(e.dst_idx.to_numpy(dtype=np.int64))
    if (src < 0).any() or (dst < 0).any():
        raise AssertionError("Edge endpoints missing from stage")
    times = stage_nodes.time_step.to_numpy(dtype=np.int16)
    if len(src) and not np.array_equal(times[src], times[dst]):
        raise AssertionError("Cross-time edges in stage")
    return stage_nodes, Xstage, src.astype(np.int64), dst.astype(np.int64), times


def shuffled_targets(src, dst, times, rng):
    out = dst.copy()
    for t in np.unique(times):
        pos = np.flatnonzero(times[src] == t)
        if len(pos):
            out[pos] = rng.permutation(out[pos])
    # Destination multiset and source multiset remain unchanged per snapshot.
    return out


def torch_sparse_mean_matrix(n, row, col):
    if not len(row):
        ix = torch.empty((2, 0), dtype=torch.long)
        values = torch.empty(0, dtype=torch.float32)
        return torch.sparse_coo_tensor(ix, values, (n, n)).coalesce()
    # Use scipy CSR to combine possible duplicated edges introduced by shuffle.
    a = sp.coo_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(n, n)).tocsr()
    degree = np.asarray(a.sum(axis=1), dtype=np.float32).ravel()
    inv = np.zeros_like(degree)
    np.divide(1.0, degree, out=inv, where=degree > 0)
    a = sp.diags(inv) @ a
    a = a.tocoo()
    indices = np.vstack([a.row, a.col]).astype(np.int64)
    return torch.sparse_coo_tensor(torch.from_numpy(indices), torch.from_numpy(a.data.astype(np.float32)), (n, n)).coalesce()


def adjacency_matrices(n, src, dst, times, structure, seed):
    if structure == "no_edges":
        src, dst = src[:0], dst[:0]
    elif structure == "shuffled_edges":
        dst = shuffled_targets(src, dst, times, np.random.default_rng(seed))
    elif structure != "directed":
        raise ValueError(structure)
    # edge src->dst. Incoming aggregation at dst; outgoing at src.
    return torch_sparse_mean_matrix(n, dst, src), torch_sparse_mean_matrix(n, src, dst)


class DirectedSAGELayer(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.self_linear = nn.Linear(din, dout)
        self.in_linear = nn.Linear(din, dout, bias=False)
        self.out_linear = nn.Linear(din, dout, bias=False)

    def forward(self, x, ain, aout):
        return (self.self_linear(x)
                + self.in_linear(torch.sparse.mm(ain, x))
                + self.out_linear(torch.sparse.mm(aout, x)))


class DirectedGraphSAGE(nn.Module):
    def __init__(self, din, hidden, dropout):
        super().__init__()
        self.layer1 = DirectedSAGELayer(din, hidden)
        self.layer2 = DirectedSAGELayer(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, ain, aout):
        h = F.relu(self.layer1(x, ain, aout))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.layer2(h, ain, aout))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(1)


def known_indices_and_labels(meta):
    known = meta["class"].isin(["1", "2"]).to_numpy()
    index = np.flatnonzero(known)
    y = (meta["class"].to_numpy()[index] == "1").astype(np.int64)
    return index, y


def model_score(y, probs):
    return dict(
        ap=float(average_precision_score(y, probs)),
        roc_auc=float(roc_auc_score(y, probs)),
        precision_0_5=float(precision_score(y, probs >= .5, zero_division=0)),
        recall_0_5=float(recall_score(y, probs >= .5, zero_division=0)),
        macro_f1_0_5=float(f1_score(y, probs >= .5, average="macro", zero_division=0)),
    )


def all_node_hits(classes, probs, fraction):
    n = max(1, math.ceil(fraction * len(probs)))
    idx = np.argsort(-probs, kind="stable")[:n]
    choices = classes[idx]
    return dict(k=n, known_illicit=int((choices == "1").sum()),
                known_licit=int((choices == "2").sum()),
                unknown=int((choices == "unknown").sum()))


def fit_gnn(Xtrain, Xvalid, mtr, mva, atr, ava, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    tr_idx, ytr = known_indices_and_labels(mtr)
    va_idx, yva = known_indices_and_labels(mva)
    if ytr.min() == ytr.max() or yva.min() == yva.max():
        raise ValueError("Need both known classes in train/validation")
    xtr = torch.from_numpy(Xtrain.copy())
    xva = torch.from_numpy(Xvalid.copy())
    tr_idx_tensor = torch.from_numpy(tr_idx.copy())
    ytr_tensor = torch.from_numpy(ytr.astype(np.float32))
    net = DirectedGraphSAGE(Xtrain.shape[1], cfg.hidden, cfg.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pw = torch.tensor(float((len(ytr) - ytr.sum()) / ytr.sum()), dtype=torch.float32)
    best_ap, best_epoch, best_weights = -1, 0, None
    stale = 0
    history = []
    fit_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        logits = net(xtr, *atr)
        loss = F.binary_cross_entropy_with_logits(logits[tr_idx_tensor], ytr_tensor, pos_weight=pw)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            va_scores = torch.sigmoid(net(xva, *ava)).numpy()
        ap = float(average_precision_score(yva, va_scores[va_idx]))
        history.append((epoch, float(loss.item()), ap))
        if ap > best_ap + cfg.min_delta:
            best_ap, best_epoch = ap, epoch
            best_weights = copy.deepcopy(net.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= cfg.patience:
            break
    net.load_state_dict(best_weights)
    net.eval()
    with torch.no_grad():
        scores = torch.sigmoid(net(xva, *ava)).numpy()
    return scores, best_epoch, best_ap, time.perf_counter() - fit_start, history


def run(cfg):
    out = ROOT / "outputs" / ("phase1_11_smoke" if cfg.smoke else "phase1_11")
    out.mkdir(parents=True, exist_ok=True)
    nodes, X, edges = load_development()
    fold_rows, pred_frames, history_rows, topk_rows, group_rows = [], [], [], [], []
    views = {"local93": VIEWS["local93"]} if cfg.smoke else VIEWS
    structures = ("directed", "no_edges") if cfg.smoke else STRUCTURES
    seeds = (42,) if cfg.smoke else SEEDS
    for fold, (trange, vrange) in FOLDS.items():
        mtr, fullxtr, srctr, dsttr, timetr = slice_stage(nodes, X, edges, *trange)
        mva, fullxva, srcva, dstva, timeva = slice_stage(nodes, X, edges, *vrange)
        if set(mtr.node_idx) & set(mva.node_idx):
            raise AssertionError("Overlapping train and val nodes")
        print(f"{fold}: train nodes {len(mtr):,}, validation nodes {len(mva):,}; all Unknown retained as context")
        for view, columns in views.items():
            indices = [FEATURES.index(c) for c in columns]
            # Train-only unlabeled feature normalization (never validation fit).
            scaler = StandardScaler()
            xtr = scaler.fit_transform(fullxtr[:, indices]).astype(np.float32)
            xva = scaler.transform(fullxva[:, indices]).astype(np.float32)
            if not np.isfinite(xtr).all() or not np.isfinite(xva).all():
                raise ValueError("Nonfinite standardized values")
            for structure in structures:
                for seed in seeds:
                    atr = adjacency_matrices(len(mtr), srctr, dsttr, timetr, structure, seed + 1000)
                    ava = adjacency_matrices(len(mva), srcva, dstva, timeva, structure, seed + 2000)
                    start = time.perf_counter()
                    scores, best_epoch, best_ap, cost, hist = fit_gnn(xtr, xva, mtr, mva, atr, ava, cfg, seed)
                    va_idx, yva = known_indices_and_labels(mva)
                    metric = model_score(yva, scores[va_idx])
                    fold_rows.append({"fold": fold, "view": view, "structure": structure,
                                      "seed": seed, "n_train_all": len(mtr),
                                      "n_train_known": len(known_indices_and_labels(mtr)[0]),
                                      "n_val_all": len(mva), "n_val_known": len(va_idx),
                                      "n_val_illicit": int(yva.sum()), "best_epoch": best_epoch,
                                      "seconds": cost, **metric})
                    print(f"  {fold}/{view}/{structure}/seed{seed}: AP={metric['ap']:.5f} AUROC={metric['roc_auc']:.5f} best_epoch={best_epoch} {cost:.1f}s")
                    for ep, loss, ap in hist:
                        history_rows.append({"fold":fold,"view":view,"structure":structure,"seed":seed,
                                             "epoch":ep,"train_bce":loss,"val_ap":ap})
                    for fraction in (.01, .05):
                        topk_rows.append({"fold":fold,"view":view,"structure":structure,"seed":seed,
                                          "fraction":fraction, **all_node_hits(mva["class"].to_numpy(), scores, fraction)})
                    pred_frames.append(pd.DataFrame({"node_idx":mva.node_idx.to_numpy(),
                        "time_step":mva.time_step.to_numpy(), "class":mva["class"].to_numpy(),
                        "fold":fold,"view":view,"structure":structure,"seed":seed,
                        "predicted_illicit_probability":scores}))
    results = pd.DataFrame(fold_rows)
    results.to_csv(out / "gnn_metrics_by_fold_seed.csv", index=False)
    pd.DataFrame(history_rows).to_csv(out / "gnn_training_curves.csv", index=False)
    pd.DataFrame(topk_rows).to_csv(out / "gnn_all_node_topk.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(out / "gnn_validation_scores_all_nodes.csv.gz", index=False, compression="gzip")
    summary = results.groupby(["view", "structure", "fold"], as_index=False).agg(
        mean_ap=("ap", "mean"), sd_ap=("ap", "std"), mean_roc_auc=("roc_auc", "mean"),
        mean_macro_f1=("macro_f1_0_5", "mean"), mean_runtime=("seconds", "mean"), n_seeds=("seed", "nunique"))
    summary.to_csv(out / "gnn_seed_summary.csv", index=False)
    # Compare to the *existing*, already-observed dev XGBoost results, never to the held-out final.
    xgb_metrics = ROOT / "outputs" / "phase1_9b" / "neighborhood_model_metrics_by_fold.csv"
    if xgb_metrics.exists():
        base = pd.read_csv(xgb_metrics)
        base = base.loc[base.variant.eq("A0_original_165"), ["fold", "ap"]].rename(columns={"ap":"xgb_a0_dev_ap"})
        comparison = summary.merge(base, on="fold", validate="many_to_one")
        comparison["delta_vs_xgb_a0_dev_ap"] = comparison.mean_ap - comparison.xgb_a0_dev_ap
        comparison.to_csv(out / "gnn_vs_prior_xgb_development.csv", index=False)
    manifest = {"phase":"1.11", "scope":"development_time_steps_1_to_34_only",
        "final_test_scored":False,"final_test_used_for_model_selection":False,
        "study_type":"supplementary development-stage analysis after prior final-test inspection",
        "train_label_policy":"known 1/2 only, Unknown graph nodes included without loss",
        "checkpoint_selection":"validation AP, never final-test AP",
        "transductive_within_snapshot":True,
        "inductive_across_time_steps":True,
        "architecture":"two-layer directed GraphSAGE separate inbound/outbound mean, ReLU, dropout",
        "controls":{"no_edges":"remove all edges", "shuffled_edges":"destination permutation within each time step, preserves in/out degrees as multiset, may produce duplicates/self-loops"},
        "scaling":"StandardScaler fitted only on training-period nodes, including unlabeled",
        "views":list(views),"structures":list(structures),"seeds":list(seeds),
        "epochs":cfg.epochs,"patience":cfg.patience,"hidden":cfg.hidden,"dropout":cfg.dropout,
        "lr":cfg.lr,"weight_decay":cfg.weight_decay,"min_delta":cfg.min_delta,
        "n_nodes_dev":len(nodes),"n_edges_dev":len(edges),
        "upstream_caveat":"Elliptic original features may have been standardized on the full dataset upstream"}
    (out / "gnn_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("\nPhase 1.11 completed. Outputs:",out)
    print(summary.to_string(index=False))
    print("Test steps 35-49 never used for training, scoring, or model selection.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Short functional check; outputs to phase1_11_smoke")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=.25)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    parser.add_argument("--min-delta", dest="min_delta", type=float, default=1e-5)
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 3
        args.patience = 3
    if args.epochs < 1 or args.hidden < 1:
        parser.error("epochs/hidden must be positive")
    run(args)

if __name__ == "__main__":
    main()
