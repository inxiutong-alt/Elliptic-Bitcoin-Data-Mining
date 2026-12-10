"""Read ONLY Elliptic development time steps 1..34 for follow-up audits.
No final-test scoring is implemented in Phase 1.12. Unknown != Licit.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / 'data' / 'processed' / 'nodes.csv.gz'
FEATURES = [f'f_{i:03d}' for i in range(1, 166)]
FOLDS = {'fold1': ((1, 16), (17, 24)), 'fold2': ((1, 24), (25, 34))}


def load_dev_nodes():
    if not NODES.is_file():
        raise FileNotFoundError(f'Missing canonical data: {NODES}')
    usecols = ['node_idx', 'time_step', 'class', *FEATURES]
    parts = []
    for chunk in pd.read_csv(NODES, usecols=usecols, chunksize=25000):
        part = chunk.loc[chunk.time_step.between(1, 34)].copy()
        if len(part):
            parts.append(part)
    if not parts:
        raise ValueError('No development-time nodes')
    df = pd.concat(parts, ignore_index=True)
    df['class'] = df['class'].astype(str).str.strip().str.lower()
    if not df['class'].isin(['1', '2', 'unknown']).all():
        raise ValueError('Unexpected class: Unknown is NOT a negative label.')
    if df.node_idx.duplicated().any():
        raise ValueError('Duplicate node ids')
    X = df[FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError('Non-finite numeric features')
    metadata = df[['node_idx', 'time_step', 'class']].copy()
    return metadata, X


def fold_data(meta, X, fold):
    train_range, val_range = FOLDS[fold]
    tr = meta.time_step.between(*train_range).to_numpy()
    va = meta.time_step.between(*val_range).to_numpy()
    mt, mv = meta.loc[tr].reset_index(drop=True), meta.loc[va].reset_index(drop=True)
    return mt, mv, X[tr], X[va]


def known_targets(meta):
    mask = meta['class'].isin(['1', '2']).to_numpy()
    return mask, (meta['class'].to_numpy()[mask] == '1').astype(np.int8)


def label_metrics(meta, all_node_scores):
    mask, y = known_targets(meta)
    scores = np.asarray(all_node_scores, dtype=np.float64)
    if len(scores) != len(meta) or not np.isfinite(scores).all():
        raise ValueError('Bad prediction vector')
    if len(np.unique(y)) != 2:
        raise ValueError('Need both Illicit and Licit in validation')
    score_known = scores[mask]
    return {
        'n_val_all': len(meta), 'n_val_known': int(mask.sum()),
        'n_val_illicit': int(y.sum()), 'known_illicit_rate': float(y.mean()),
        'ap_known': float(average_precision_score(y, score_known)),
        'roc_auc_known': float(roc_auc_score(y, score_known)),
    }


def topk_all(meta, score, fraction=0.01):
    k = max(1, int(np.ceil(len(meta)*fraction)))
    ids = np.argsort(-np.asarray(score), kind='stable')[:k]
    c = meta['class'].to_numpy()[ids]
    return {
        'top_k': k, 'top_k_illicit_known': int((c == '1').sum()),
        'top_k_licit_known': int((c == '2').sum()),
        'top_k_unknown': int((c == 'unknown').sum()),
    }
