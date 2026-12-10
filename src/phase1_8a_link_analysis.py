"""Phase 1.8A: Directed link analysis for Elliptic transaction graphs.

Inputs: data/processed/nodes.csv.gz and data/processed/edges.csv.gz.
Outputs: data/processed/link_features_dev.csv.gz, outputs/phase1_8a/*.csv/json.

* Analyzes development time steps 1-34 only; final 35-49 never contributes.
* Computes per-step PageRank and weakly connected components (WCC).
* Edges are directed and were audited to lie within time steps.
* No transaction class labels are used, including neighbor labels.
* All topology within a time step is observed (transductive snapshot setting).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / 'data' / 'processed' / 'nodes.csv.gz'
EDGES = ROOT / 'data' / 'processed' / 'edges.csv.gz'
OUTPUT = ROOT / 'data' / 'processed' / 'link_features_dev.csv.gz'
OUT = ROOT / 'outputs' / 'phase1_8a'
OUT.mkdir(parents=True, exist_ok=True)


def pagerank_from_edges(m, src, dst, damping=0.85, tol=1e-10, max_iter=200):
    """Normalized PageRank of a directed graph, dangling nodes redistributed."""
    if m == 0:
        return np.empty(0), 0
    outdeg = np.bincount(src, minlength=m)
    p = np.full(m, 1.0 / m, dtype=np.float64)
    for iteration in range(1, max_iter + 1):
        dangling = float(p[outdeg == 0].sum()) / m
        incoming = np.bincount(
            dst, weights=p[src] / outdeg[src], minlength=m
        ) if len(src) else np.zeros(m, dtype=np.float64)
        new = (1 - damping) / m + damping * (incoming + dangling)
        if np.abs(new - p).sum() < tol:
            return new / new.sum(), iteration
        p = new
    return p / p.sum(), max_iter


def compute_snapshot(node_ids, src_global, dst_global, t):
    """Compute strictly label-free graph metrics on one time-step snapshot."""
    n = len(node_ids)
    if n == 0:
        raise ValueError('Empty time-step node group')
    # Nodes can be unsorted; Index-based mapping avoids global-ID assumptions.
    loc = pd.Series(np.arange(n, dtype=np.int64), index=node_ids)
    src = loc.loc[src_global].to_numpy(dtype=np.int64)
    dst = loc.loc[dst_global].to_numpy(dtype=np.int64)
    indeg = np.bincount(dst, minlength=n)
    outdeg = np.bincount(src, minlength=n)
    adj = csr_matrix(
        (np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n)
    )
    num_comp, weak_id = connected_components(adj, directed=True, connection='weak')
    weak_size = np.bincount(weak_id, minlength=num_comp)
    comp_edge_count = np.bincount(weak_id[src], minlength=num_comp)
    n_pairs = np.maximum(weak_size * (weak_size - 1), 1)
    density = comp_edge_count / n_pairs
    pr, iterations = pagerank_from_edges(n, src, dst)

    frame = pd.DataFrame({
        'node_idx': node_ids.astype(np.int64),
        'time_step': np.full(n, int(t), dtype=np.int16),
        'link_pagerank_relative': pr * n,  # comparable scale between snapshots
        'link_weak_component_size': weak_size[weak_id],
        'link_weak_component_fraction': weak_size[weak_id] / n,
        'link_weak_component_density': density[weak_id],
        'link_is_source': ((indeg == 0) & (outdeg > 0)).astype(np.int8),
        'link_is_sink': ((outdeg == 0) & (indeg > 0)).astype(np.int8),
        'link_out_in_ratio': (outdeg + 1) / (indeg + 1),
    })
    stats = {
        'time_step': int(t), 'n_nodes': n, 'n_directed_edges': int(len(src)),
        'n_weak_components': int(num_comp),
        'largest_weak_component_fraction': float(weak_size.max() / n),
        'n_isolates': int(((outdeg + indeg) == 0).sum()),
        'n_sources': int(((indeg == 0) & (outdeg > 0)).sum()),
        'n_sinks': int(((outdeg == 0) & (indeg > 0)).sum()),
        'pagerank_iterations': int(iterations),
        'pagerank_sum': float(pr.sum()),
    }
    return frame, stats


def main():
    for p in [NODES, EDGES]:
        if not p.exists():
            raise FileNotFoundError(f'Missing {p}; run Phase 1.5 first.')

    # Filter before any graph calculations. No label column read.
    parts = []
    for ch in pd.read_csv(NODES, compression='gzip', usecols=['node_idx', 'time_step'], chunksize=50000):
        parts.append(ch[ch.time_step.between(1, 34)].copy())
    nodes = pd.concat(parts, ignore_index=True)
    nodes['node_idx'] = nodes.node_idx.astype('int64')
    if nodes.node_idx.duplicated().any():
        raise ValueError('Duplicate node_idx in canonical nodes.')
    dev_ids = set(nodes.node_idx.tolist())

    # Stream edge file: skip all edges not entirely within development nodes.
    eparts = []
    for ch in pd.read_csv(EDGES, compression='gzip', chunksize=50000):
        if not {'src_idx', 'dst_idx'}.issubset(ch.columns):
            raise ValueError('Expected columns src_idx,dst_idx from Phase 1.5.')
        keep = ch.src_idx.isin(dev_ids) & ch.dst_idx.isin(dev_ids)
        eparts.append(ch.loc[keep, ['src_idx','dst_idx']].copy())
    edges = pd.concat(eparts, ignore_index=True)

    t_by_idx = nodes.set_index('node_idx').time_step
    edges['time_step'] = t_by_idx.loc[edges.src_idx].to_numpy()
    dst_times = t_by_idx.loc[edges.dst_idx].to_numpy()
    if not np.array_equal(dst_times, edges.time_step.to_numpy()):
        raise ValueError('Cross-time-step edges encountered; stop to inspect.')

    by_step = {t: g for t, g in edges.groupby('time_step', sort=False)}
    results, stats_rows = [], []
    for t, part in nodes.groupby('time_step', sort=True):
        e = by_step.get(t)
        if e is None:
            src, dst = np.empty(0,dtype=np.int64), np.empty(0,dtype=np.int64)
        else:
            src = e.src_idx.to_numpy(dtype=np.int64)
            dst = e.dst_idx.to_numpy(dtype=np.int64)
        frame, stats = compute_snapshot(part.node_idx.to_numpy(dtype=np.int64), src, dst, t)
        results.append(frame)
        stats_rows.append(stats)
        print(f"step {int(t):02d}: nodes={stats['n_nodes']:,}, edges={stats['n_directed_edges']:,}, "
              f"weak_components={stats['n_weak_components']:,}, largest_WCC={stats['largest_weak_component_fraction']:.3f}")

    result = pd.concat(results, ignore_index=True).sort_values('node_idx')
    if len(result) != len(nodes) or not result.node_idx.is_unique:
        raise AssertionError('Link analysis output node coverage incorrect.')
    if not result.time_step.between(1, 34).all():
        raise AssertionError('Final test time steps appeared in development features!')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False, compression='gzip')
    pd.DataFrame(stats_rows).to_csv(OUT / 'link_snapshot_summary.csv', index=False)
    result.drop(columns=['node_idx','time_step']).describe().T.to_csv(OUT / 'link_feature_summary.csv')
    (OUT / 'link_analysis_config.json').write_text(json.dumps({
        'data_scope':'time_steps_1_to_34_only', 'final_test_evaluated':False,
        'labels_used':False, 'directional_graph':True,
        'within_time_step_transductive':True,
        'features':list(result.columns.drop(['node_idx','time_step'])),
        'pagerank_damping':0.85,
        'graph_note':'No within-time-step timestamps; full snapshot topology is used.',
        'known_upstream_caveat':'Released 165 features already standardized upstream.',
    }, indent=2), encoding='utf-8')
    print(f'\nPhase 1.8A complete. Development nodes={len(result):,}, edges={len(edges):,}; features=7')
    print(f'Link features: {OUTPUT}\nSummaries: {OUT}')

if __name__ == '__main__':
    main()
