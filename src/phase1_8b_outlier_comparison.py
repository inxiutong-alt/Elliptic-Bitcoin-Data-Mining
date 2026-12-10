"""Phase 1.8B: Temporal unsupervised anomaly and graph-signal comparison.

Before running:
    python -m src.phase1_8a_link_analysis
    python -m src.phase1_8b_outlier_comparison

Data/label rules
----------------
- Two expanding time folds: train 1-16 / validate 17-24;
  train 1-24 / validate 25-34.
- 35-49 never enter model fitting, scoring, or evaluation.
- Unknown nodes participate in unsupervised training and score calibration.
- Illicit/Licit labels are used ONLY for post-hoc score evaluation, apart
  from a separate supervised XGBoost positive-control model.
- No labels, neighbor labels, or validation labels enter anomaly fitting.
- Link features are transductive within each time-step snapshot because the
  source lacks within-step timestamps. Disclose this evaluation assumption.
- Validation AP/precision metrics concern known labels only, not the true
  illegality prevalence among the unknown transactions.
"""
from pathlib import Path
import json
import time
import warnings
import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'outputs' / 'phase1_8b'
OUT.mkdir(parents=True, exist_ok=True)

NODES = DATA / 'nodes.csv.gz'
GRAPH = DATA / 'graph_features.csv.gz'
LINK = DATA / 'link_features_dev.csv.gz'
EDGES = DATA / 'edges.csv.gz'
DBSCAN_ASSIGNMENTS = ROOT / 'outputs' / 'phase1_7' / 'cluster_assignments_by_fold.csv.gz'

FEAT = [f'f_{i:03d}' for i in range(1, 166)]
FOLDS = {
    'fold1': ((1,16), (17,24)),
    'fold2': ((1,24), (25,34)),
}
SEED = 42
PCA_COMPONENTS = 30
REFERENCE_SAMPLE = 12000
ISO_TREES = 250
ISO_MAX_SAMPLE = 25000
KNN_K = 20
LOF_NEIGHBORS = 35
TOP_FRACTIONS = [0.01, 0.05, 0.10]


def read_development(path, usecols=None):
    """Read only development time steps 1-34 into downstream dataframes."""
    if not path.exists():
        raise FileNotFoundError(f'Missing: {path}')
    parts = []
    for chunk in pd.read_csv(path, compression='gzip', usecols=usecols, chunksize=50000):
        if 'time_step' not in chunk.columns:
            raise ValueError(f'{path} is missing time_step.')
        filtered = chunk[chunk.time_step.between(1,34)]
        if len(filtered):
            parts.append(filtered.copy())
    if not parts:
        raise ValueError(f'No development rows found in {path}')
    return pd.concat(parts, ignore_index=True)


def load_data():
    for p in [NODES, GRAPH, LINK]:
        if not p.exists():
            raise FileNotFoundError(f'Missing {p}. Run Phase 1.5, 1.6B, and 1.8A first.')
    nodes = read_development(NODES, ['node_idx','time_step','class'] + FEAT)
    nodes['class'] = nodes['class'].astype(str).str.strip().str.lower()
    if not nodes['class'].isin(['1','2','unknown']).all():
        raise ValueError('Unexpected class values in canonical nodes.')
    if not nodes.node_idx.is_unique:
        raise ValueError('Duplicate node_idx in canonical nodes.')

    graph = read_development(GRAPH)
    links = read_development(LINK)
    cols_graph = [c for c in graph.columns if c.startswith('graph_')]
    cols_link = [c for c in links.columns if c.startswith('link_')]
    if len(cols_graph) != 16 or len(cols_link) != 7:
        raise ValueError(f'Expected 16 graph and 7 link features, got {len(cols_graph)}, {len(cols_link)}')
    if not graph.node_idx.is_unique or not links.node_idx.is_unique:
        raise ValueError('Duplicate node_idx in structural feature files.')
    for name, other in [('graph_features',graph),('link_features',links)]:
        if len(other) != len(nodes) or set(other.node_idx) != set(nodes.node_idx):
            raise ValueError(f'{name} has different development node coverage from canonical nodes.')

    # Verify snapshot time consistency when merging by node_idx.
    model = nodes.merge(graph[['node_idx','time_step']+cols_graph],on='node_idx',how='left',validate='one_to_one',suffixes=('','_graph'))
    model = model.merge(links[['node_idx','time_step']+cols_link],on='node_idx',how='left',validate='one_to_one',suffixes=('','_link'))
    if not (model.time_step == model.time_step_graph).all() or not (model.time_step == model.time_step_link).all():
        raise ValueError('time_step mismatch in node_idx feature joins.')
    model.drop(columns=['time_step_graph','time_step_link'],inplace=True)
    if model[FEAT+cols_graph+cols_link].isna().any().any():
        raise ValueError('Missing values in merged feature matrix.')
    if not np.isfinite(model[FEAT+cols_graph+cols_link].to_numpy(dtype=np.float64)).all():
        raise ValueError('Nonfinite values in merged feature matrix.')
    return model, cols_graph, cols_link


def sample_rows(n,k,seed=SEED):
    if n <= k:
        return np.arange(n,dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(n,size=k,replace=False))


def ecdf_train_calibrate(reference_scores, query_scores):
    """Training-derived percentile, label-free; score high means more unusual."""
    ref = np.sort(np.asarray(reference_scores,dtype=np.float64))
    query = np.asarray(query_scores,dtype=np.float64)
    return np.searchsorted(ref,query,side='right') / len(ref)


def topk_retrieval(y, score, fractions=TOP_FRACTIONS):
    """Evaluation on the *known-label* subset, without scoring unknown labels."""
    y = np.asarray(y)
    score = np.asarray(score)
    order = np.argsort(-score, kind='stable')
    total_pos = int(y.sum())
    result = {}
    for frac in fractions:
        k = max(1,int(np.ceil(len(y)*frac)))
        selected = y[order[:k]]
        hit = int(selected.sum())
        key=f'{int(frac*100)}pct'
        result[f'precision_at_{key}_known'] = hit/k
        result[f'recall_at_{key}_known'] = hit/total_pos if total_pos else np.nan
        result[f'n_hits_at_{key}_known'] = hit
        result[f'k_at_{key}_known'] = k
        result[f'boundary_tie_at_{key}_known'] = bool(k < len(score) and score[order[k-1]] == score[order[k]])
    return result


def all_node_topk(meta, scores, fraction):
    """Among the highest-ranked fraction of ALL nodes, report label coverage."""
    n=len(scores)
    k=max(1,int(np.ceil(n*fraction)))
    order=np.argsort(-scores,kind='stable')
    selected=order[:k]
    cl=meta['class'].to_numpy()[selected]
    illicit=int((cl=='1').sum())
    licit=int((cl=='2').sum())
    known=illicit+licit
    return {
        'k_all_nodes':k,'n_illicit_known':illicit,'n_licit_known':licit,
        'n_unknown':int((cl=='unknown').sum()),'n_labeled':known,
        'known_label_coverage':known/k,
        'illicit_fraction_among_labeled':illicit/known if known else np.nan,
        'boundary_tie_at_topk':bool(k < n and scores[order[k-1]] == scores[order[k]]),
    }


def score_summary(meta, raw_score, method, fold, family):
    known=meta['class'].isin(['1','2']).to_numpy()
    y=(meta.loc[known,'class']=='1').astype(int).to_numpy()
    scores=np.asarray(raw_score,dtype=float)
    if len(scores)!=len(meta) or not np.isfinite(scores).all():
        raise ValueError(f'Bad score array for {fold}/{method}')
    yscore=scores[known]
    if len(np.unique(y))!=2:
        raise ValueError('Need both known classes in each validation fold')
    row = {
        'fold':fold,'method':method,'family':family,'n_all_validation':len(meta),
        'n_labeled':int(known.sum()), 'n_unknown':int((~known).sum()),
        'illicit_prevalence_known':float(y.mean()),
        'average_precision_known':float(average_precision_score(y,yscore)),
        'roc_auc_known':float(roc_auc_score(y,yscore)),
        'mean_score_illicit':float(yscore[y==1].mean()),
        'mean_score_licit':float(yscore[y==0].mean()),
        **topk_retrieval(y,yscore),
    }
    return row


def log_graph_features(train, val):
    """Signed arcsinh handles counts, ratios, and signed values without clipping."""
    train_t=np.arcsinh(np.asarray(train,dtype=np.float64))
    val_t=np.arcsinh(np.asarray(val,dtype=np.float64))
    scaler=StandardScaler()
    return scaler.fit_transform(train_t),scaler.transform(val_t)


def link_tail(train_g, val_g, names):
    """Predeclared centrality high-tail score based on training distributions."""
    keys=['graph_in_degree','graph_out_degree','graph_out_2hop_walk_count',
          'graph_in_2hop_walk_count','link_pagerank_relative']
    idx=[names.index(k) for k in keys]
    train_parts=[];val_parts=[]
    for j in idx:
        train_parts.append(ecdf_train_calibrate(train_g[:,j],train_g[:,j]))
        val_parts.append(ecdf_train_calibrate(train_g[:,j],val_g[:,j]))
    # Maximum empirical percentile identifies unusually high structural activity.
    return np.maximum.reduce(train_parts),np.maximum.reduce(val_parts)


def fit_anomaly_models(train_tx, val_tx, train_g, val_g, train_g_original,
                       val_g_original, graph_names, fold, seed):
    """Unsupervised fits use every class including Unknown; return scores & timing."""
    times=[]; methods={}

    t0=time.perf_counter()
    # Yeo-Johnson and PCA are trained without labels, on the entire training window.
    yj=PowerTransformer(method='yeo-johnson',standardize=True)
    t_yj=yj.fit_transform(train_tx)
    v_yj=yj.transform(val_tx)
    pca=PCA(n_components=min(PCA_COMPONENTS,t_yj.shape[1]),svd_solver='randomized',whiten=True,random_state=seed)
    t_pca=pca.fit_transform(t_yj)
    v_pca=pca.transform(v_yj)
    times.append({'fold':fold,'stage':'YeoJohnson_PCA','seconds':time.perf_counter()-t0,
                  'n_train':len(train_tx),'n_validation':len(val_tx)})

    t0=time.perf_counter()
    i_tx=IsolationForest(n_estimators=ISO_TREES,max_samples=min(ISO_MAX_SAMPLE,len(t_pca)),
                         contamination='auto',n_jobs=4,random_state=seed)
    i_tx.fit(t_pca)
    t_i=-i_tx.score_samples(t_pca)
    v_i=-i_tx.score_samples(v_pca)
    methods['IF_transaction_PCA30']=(t_i,v_i)
    times.append({'fold':fold,'stage':'IF_transaction','seconds':time.perf_counter()-t0})

    ref_idx=sample_rows(len(t_pca),REFERENCE_SAMPLE,seed+17)
    t_ref=t_pca[ref_idx]
    t0=time.perf_counter()
    lof=LocalOutlierFactor(n_neighbors=min(LOF_NEIGHBORS,len(t_ref)-1),
                           novelty=True,n_jobs=4,metric='euclidean')
    lof.fit(t_ref)
    t_lof=-lof.score_samples(t_pca)
    v_lof=-lof.score_samples(v_pca)
    methods['LOF_transaction_PCA30']=(t_lof,v_lof)
    times.append({'fold':fold,'stage':'LOF_transaction','seconds':time.perf_counter()-t0})

    t0=time.perf_counter()
    nn=NearestNeighbors(n_neighbors=min(KNN_K+1,len(t_ref)),n_jobs=4,metric='euclidean')
    nn.fit(t_ref)
    # Exclude a self match when it occurs on reference rows; both train and
    # validation use nearest external neighbors at comparable effective k.
    # Train rows not in the reference set do not have self matches, so taking
    # k neighbors after a possible self-distance zero is approximate.
    dist_train=nn.kneighbors(t_pca,return_distance=True)[0]
    dist_val=nn.kneighbors(v_pca,return_distance=True)[0]
    k=min(KNN_K,dist_val.shape[1])
    # Use k nearest, including zero self-distance for sampled train reference.
    t_knn=dist_train[:,:k].mean(axis=1)
    v_knn=dist_val[:,:k].mean(axis=1)
    methods['KNN_distance_PCA30']=(t_knn,v_knn)
    times.append({'fold':fold,'stage':'KNN_transaction','seconds':time.perf_counter()-t0})

    t0=time.perf_counter()
    gt,gv=log_graph_features(train_g,val_g)
    i_graph=IsolationForest(n_estimators=ISO_TREES,max_samples=min(ISO_MAX_SAMPLE,len(gt)),
                            contamination='auto',n_jobs=4,random_state=seed+1)
    i_graph.fit(gt)
    t_g=-i_graph.score_samples(gt)
    v_g=-i_graph.score_samples(gv)
    methods['IF_graph_link']=(t_g,v_g)
    times.append({'fold':fold,'stage':'IF_graph_link','seconds':time.perf_counter()-t0})

    t0=time.perf_counter()
    t_tail,v_tail=link_tail(train_g_original,val_g_original,graph_names)
    methods['Link_high_centrality_tail']=(t_tail,v_tail)
    times.append({'fold':fold,'stage':'Link_tail_score','seconds':time.perf_counter()-t0})

    # Fixed, label-free equal-weight percentile score fusion. Training ECDF
    # calibration avoids scaling using validation labels or time-35+ data.
    t_tx_cal=ecdf_train_calibrate(t_i,t_i)
    v_tx_cal=ecdf_train_calibrate(t_i,v_i)
    t_g_cal=ecdf_train_calibrate(t_g,t_g)
    v_g_cal=ecdf_train_calibrate(t_g,v_g)
    t_tail_cal=ecdf_train_calibrate(t_tail,t_tail)
    v_tail_cal=ecdf_train_calibrate(t_tail,v_tail)
    methods['Fusion_IFtx_IFgraph_50_50']=(
        0.5*(t_tx_cal+t_g_cal), 0.5*(v_tx_cal+v_g_cal)
    )
    methods['Fusion_IFtx_linktail_50_50']=(
        0.5*(t_tx_cal+t_tail_cal), 0.5*(v_tx_cal+v_tail_cal)
    )
    return methods,times,{'pca_n_components':int(pca.n_components_),
                          'pca_variance_explained':float(pca.explained_variance_ratio_.sum()),
                          'lof_reference_sample':int(len(t_ref))}


def supervised_positive_control(train_meta,val_meta,train_tx,val_tx,fold,seed):
    """Supervised XGBoost is an explicit *comparison*, not an anomaly detector."""
    fit_mask=train_meta['class'].isin(['1','2']).to_numpy()
    y=(train_meta.loc[fit_mask,'class']=='1').astype(int).to_numpy()
    pos=int(y.sum());neg=int(len(y)-pos)
    if min(pos,neg)==0:
        raise ValueError('No positive or negative supervised examples')
    model=XGBClassifier(n_estimators=350,max_depth=5,learning_rate=0.05,
                        subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,
                        min_child_weight=3,scale_pos_weight=neg/pos,
                        objective='binary:logistic',eval_metric='aucpr',
                        tree_method='hist',n_jobs=4,random_state=seed)
    t0=time.perf_counter()
    model.fit(train_tx[fit_mask],y)
    prob=model.predict_proba(val_tx)[:,1]
    return prob,time.perf_counter()-t0


def read_dbscan_validation(fold, val_meta):
    """Read Phase 1.7 DBSCAN labels as a binary reference signal, if present."""
    if not DBSCAN_ASSIGNMENTS.exists():
        return None
    # The file contains only time steps 1-34 from the earlier experiment.
    original=pd.read_csv(DBSCAN_ASSIGNMENTS,compression='gzip',
                         usecols=['fold','split','algorithm','node_idx','cluster_id'])
    sub=original[(original.fold==fold)&(original.split=='validation')&
                 (original.algorithm=='DBSCAN')][['node_idx','cluster_id']]
    if not sub.node_idx.is_unique:
        raise ValueError('Duplicate Phase 1.7 DBSCAN node assignments')
    ordered=val_meta[['node_idx']].merge(sub,on='node_idx',how='left',validate='one_to_one')
    if ordered.cluster_id.isna().any():
        raise ValueError('Phase 1.7 DBSCAN assignments do not cover validation nodes')
    return (ordered.cluster_id.to_numpy()==-1).astype(float)


def link_role_enrichment(train, val, fold):
    """Post-hoc risk enrichment of predeclared directed graph roles."""
    thresholds={
        'high_in_degree_train95': ('graph_in_degree',0.95),
        'high_out_degree_train95': ('graph_out_degree',0.95),
        'high_total_degree_train95': ('graph_total_degree',0.95),
        'high_pagerank_train95': ('link_pagerank_relative',0.95),
        'large_weak_component_train90': ('link_weak_component_fraction',0.90),
    }
    masks={
        'source_only_role':val['link_is_source'].to_numpy()>0,
        'sink_only_role':val['link_is_sink'].to_numpy()>0,
        'isolate_role':val['graph_is_isolate'].to_numpy()>0,
    }
    limit_by_role={}
    for label,(col,quantile) in thresholds.items():
        cutoff=float(train[col].quantile(quantile))
        limit_by_role[label]={'feature':col,'train_quantile':quantile,'threshold':cutoff}
        # > threshold avoids all flagged when a discrete tail ties exactly.
        masks[label]=val[col].to_numpy()>cutoff

    known=val['class'].isin(['1','2']).to_numpy()
    illicit=(val['class']=='1').to_numpy()
    known_base=float(illicit[known].mean()) if known.any() else np.nan
    rows=[]
    for role, mask in masks.items():
        selected=val.loc[mask,'class']
        known_selected=selected.isin(['1','2'])
        n_known=int(known_selected.sum())
        n_illicit=int((selected=='1').sum())
        n_licit=int((selected=='2').sum())
        observed=n_illicit/n_known if n_known else np.nan
        outside=val.loc[~mask,'class']
        outside_known=outside.isin(['1','2'])
        outside_rate=float((outside.loc[outside_known]=='1').mean()) if outside_known.any() else np.nan
        rows.append({
            'fold':fold,'role':role,'feature':limit_by_role.get(role,{}).get('feature','binary_role'),
            'train_cutoff':limit_by_role.get(role,{}).get('threshold',np.nan),
            'n_nodes_flagged':int(mask.sum()),'n_labeled_flagged':n_known,
            'n_unknown_flagged':int((selected=='unknown').sum()),
            'known_label_coverage':n_known/int(mask.sum()) if mask.sum() else np.nan,
            'n_illicit_labeled_flagged':n_illicit,'n_licit_labeled_flagged':n_licit,
            'illicit_rate_flagged_labeled':observed,
            'illicit_rate_unflagged_labeled':outside_rate,
            'fold_illicit_rate_labeled':known_base,
            'illicit_lift_vs_fold_known':observed/known_base if n_known and known_base else np.nan,
            'note':'descriptive only; unknown labels may be missing non-randomly',
        })
    return rows


def edge_label_mixing_permutation(val, fold, n_permutations=199, seed=SEED):
    """Directed edge mixing; within-time label-shuffle as descriptive null.

    Validation labels are accessed only AFTER topology is fixed. The shuffle
    preserves per-step label counts and which endpoints have known labels, but
    does not preserve label-specific degree distributions. Interpret cautiously.
    """
    if not EDGES.exists():
        raise FileNotFoundError(f'Missing {EDGES}; run Phase 1.5 first.')
    node_idx=val['node_idx'].to_numpy(dtype=np.int64)
    idx=pd.Index(node_idx)
    valid_ids=set(node_idx.tolist())
    parts=[]
    for ch in pd.read_csv(EDGES,compression='gzip',chunksize=50000):
        take=ch.src_idx.isin(valid_ids)&ch.dst_idx.isin(valid_ids)
        if take.any():
            parts.append(ch.loc[take,['src_idx','dst_idx']].copy())
    if not parts:
        return [{'fold':fold,'n_directed_edges':0,'n_known_known_edges':0}]
    edges=pd.concat(parts,ignore_index=True)
    src=idx.get_indexer(edges.src_idx.to_numpy(dtype=np.int64))
    dst=idx.get_indexer(edges.dst_idx.to_numpy(dtype=np.int64))
    if (src<0).any() or (dst<0).any():
        raise ValueError('Missing endpoint in validation metadata.')
    time=val['time_step'].to_numpy()
    if not np.array_equal(time[src],time[dst]):
        raise ValueError('Edges span time steps unexpectedly.')

    cl=val['class'].astype(str).to_numpy()
    known=np.isin(cl,['1','2'])
    both=known[src]&known[dst]
    ss,dd=src[both],dst[both]
    y=(cl=='1')
    o11=int(np.sum(y[ss]&y[dd]))
    o12=int(np.sum(y[ss]&(~y[dd])))
    o21=int(np.sum((~y[ss])&y[dd]))
    o22=int(np.sum((~y[ss])&(~y[dd])))

    rng=np.random.default_rng(seed)
    strata=[np.flatnonzero((time==t)&known) for t in np.unique(time)]
    null=[]
    for _ in range(n_permutations):
        py=y.copy()
        for inds in strata:
            if len(inds)>1:
                py[inds]=rng.permutation(py[inds])
        null.append(int(np.sum(py[ss]&py[dd])))
    null=np.asarray(null,dtype=np.float64)
    p_high=(1+int((null>=o11).sum()))/(n_permutations+1)
    std=float(null.std(ddof=1)) if len(null)>1 else np.nan
    return [{
        'fold':fold,'n_validation_nodes':len(val),
        'n_directed_edges':int(len(edges)),'n_known_known_edges':int(len(ss)),
        'n_illicit_to_illicit_edges':o11,
        'n_illicit_to_licit_edges':o12,
        'n_licit_to_illicit_edges':o21,
        'n_licit_to_licit_edges':o22,
        'observed_illicit_to_illicit_fraction_of_known_edges':o11/len(ss) if len(ss) else np.nan,
        'permutations':n_permutations,
        'null_mean_illicit_to_illicit_edges':float(null.mean()),
        'null_sd_illicit_to_illicit_edges':std,
        'z_score_vs_time_stratified_label_shuffle':(o11-float(null.mean()))/std if std>0 else np.nan,
        'empirical_upper_tail_p_value':p_high,
        'null_interpretation':'shuffles known labels within time steps; preserves known-mask and counts but not degree-by-label',
    }]


def print_validation_metrics(metrics):
    cols=['method','average_precision_known','roc_auc_known','precision_at_5pct_known','recall_at_5pct_known']
    print(metrics[cols].sort_values('average_precision_known',ascending=False).to_string(
        index=False,float_format=lambda x:f'{x:.4f}'
    ))


def main():
    print('Loading canonical data, Phase 1.6B structural and Phase 1.8A link features...')
    df,graph_cols,link_cols=load_data()
    graph_names=graph_cols+link_cols
    print(f'Development nodes={len(df):,}; graph+link features={len(graph_names)}')
    fold_rows=[]; all_topk=[]; timings=[]; overlap_rows=[]; complement_rows=[]
    time_rows=[]; top_candidates=[]; details=[]; role_rows=[]; edge_rows=[]

    for fold_idx,(fold,(tr,va)) in enumerate(FOLDS.items(),start=1):
        train=df[df.time_step.between(*tr)].reset_index(drop=True)
        val=df[df.time_step.between(*va)].reset_index(drop=True)
        print(f'\n{fold}: train {tr[0]}-{tr[1]} n={len(train):,}; validation {va[0]}-{va[1]} n={len(val):,}')
        print('  Training unsupervised models uses known + unknown rows; no class labels.')

        Xtr=train[FEAT].to_numpy(dtype=np.float64)
        Xva=val[FEAT].to_numpy(dtype=np.float64)
        Gtr=train[graph_names].to_numpy(dtype=np.float64)
        Gva=val[graph_names].to_numpy(dtype=np.float64)
        seed=SEED+fold_idx
        role_rows.extend(link_role_enrichment(train,val,fold))
        edge_rows.extend(edge_label_mixing_permutation(val,fold,seed=seed))
        anomaly,times,meta=fit_anomaly_models(Xtr,Xva,Gtr,Gva,Gtr,Gva,graph_names,fold,seed)
        timings.extend(times)
        details.append({'fold':fold,'train_window':list(tr),'validation_window':list(va),
                        'n_train_all':len(train),'n_val_all':len(val),**meta})

        xgb_prob,sec=supervised_positive_control(train,val,Xtr,Xva,fold,seed)
        timings.append({'fold':fold,'stage':'supervised_XGBoost_positive_control','seconds':sec})
        scores={m:sv for m,(_,sv) in anomaly.items()}
        scores['XGBoost_supervised_reference']=xgb_prob
        dbscan=read_dbscan_validation(fold,val)
        if dbscan is not None:
            scores['DBSCAN_noise_binary_reference']=dbscan

        for method,score in scores.items():
            family=('supervised_reference' if method=='XGBoost_supervised_reference'
                    else 'binary_density_reference' if method=='DBSCAN_noise_binary_reference'
                    else 'unsupervised')
            summary_row=score_summary(val,score,method,fold,family)
            if family=='binary_density_reference':
                # AP/AUC are tie-aware; Precision@K/Recall@K are not
                # meaningful for a binary noise flag with huge tied groups.
                for key in list(summary_row):
                    if key.startswith(('precision_at_', 'recall_at_', 'n_hits_at_', 'k_at_', 'boundary_tie_at_')):
                        summary_row[key]=np.nan
            fold_rows.append(summary_row)
            if family=='binary_density_reference':
                continue
            for frac in TOP_FRACTIONS:
                all_topk.append({'fold':fold,'method':method,'fraction_all_nodes':frac,
                                 **all_node_topk(val,score,frac)})
            top=np.argsort(-score,kind='stable')[:min(100,len(score))]
            top_candidates.extend({
                'fold':fold,'method':method,'rank':i+1,
                'node_idx':int(val.node_idx.iloc[j]),
                'time_step':int(val.time_step.iloc[j]),
                'class_posthoc':str(val['class'].iloc[j]),
                'raw_score':float(score[j]),
            } for i,j in enumerate(top))

            # No time-step-specific tuning; summarize original score ranks.
            meta2=val[['time_step','class']].copy()
            meta2['score']=score
            known=meta2['class'].isin(['1','2'])
            for t,g in meta2.groupby('time_step',sort=True):
                labeled=g[g['class'].isin(['1','2'])]
                time_rows.append({
                    'fold':fold,'method':method,'time_step':int(t),
                    'n_all':int(len(g)),'n_labeled':int(len(labeled)),
                    'n_unknown':int((g['class']=='unknown').sum()),
                    'n_illicit_labeled':int((g['class']=='1').sum()),
                    'n_licit_labeled':int((g['class']=='2').sum()),
                    'illicit_rate_among_labeled':float((labeled['class']=='1').mean()) if len(labeled) else np.nan,
                    'median_anomaly_score_illicit':float(labeled.loc[labeled['class']=='1','score'].median()) if (labeled['class']=='1').any() else np.nan,
                    'median_anomaly_score_licit':float(labeled.loc[labeled['class']=='2','score'].median()) if (labeled['class']=='2').any() else np.nan,
                })

        # Top-5% overlap and score-rank correlation measured on all validation nodes.
        # Skip binary DBSCAN in top-K overlap: extensive ties make it arbitrary.
        keys=[key for key in scores if key!='DBSCAN_noise_binary_reference']
        top_maps={key:set(np.argsort(-np.asarray(scores[key]),kind='stable')[:max(1,int(np.ceil(.05*len(val))))].tolist())
                  for key in keys}
        for i, a in enumerate(keys):
            for b in keys[i+1:]:
                s1,s2=top_maps[a],top_maps[b]
                overlap_rows.append({
                    'fold':fold,'method_a':a,'method_b':b,
                    'top5pct_jaccard_all_nodes':len(s1&s2)/len(s1|s2),
                    'top5pct_overlap_count':len(s1&s2),
                    'spearman_score_correlation_all_nodes':float(spearmanr(scores[a],scores[b]).statistic),
                })

        # Does an anomaly score rank XGB's false negatives high? Purely descriptive.
        known=val['class'].isin(['1','2']).to_numpy()
        y=(val.loc[known,'class']=='1').astype(int).to_numpy()
        xgb_label=(xgb_prob[known]>=0.5)
        for name,score in scores.items():
            if name in ('XGBoost_supervised_reference','DBSCAN_noise_binary_reference'):
                continue
            threshold=np.quantile(score,0.95)
            flagged=np.asarray(score)[known]>=threshold
            fn=(y==1)&(~xgb_label)
            tp=(y==1)&(xgb_label)
            complement_rows.append({
                'fold':fold,'method':name,'n_xgb_false_negatives':int(fn.sum()),
                'n_xgb_true_positives':int(tp.sum()),
                'flag_fraction_xgb_false_negatives':float(flagged[fn].mean()) if fn.any() else np.nan,
                'flag_fraction_xgb_true_positives':float(flagged[tp].mean()) if tp.any() else np.nan,
                'n_xgb_false_negatives_flagged':int((fn&flagged).sum()),
                'threshold_source':'95th percentile of scores across all validation nodes; descriptive only',
            })

        frame=pd.DataFrame([row for row in fold_rows if row['fold']==fold])
        print_validation_metrics(frame)
        print(f"  XGB reference AP={frame.loc[frame.method=='XGBoost_supervised_reference','average_precision_known'].iloc[0]:.4f}; "
              f"known illicit fraction={float((val['class']=='1').sum()/known.sum()):.4f}")

    # Save all result tables. No final-test data is read in this script.
    pd.DataFrame(fold_rows).to_csv(OUT/'anomaly_metrics_by_fold.csv',index=False)
    summary=(pd.DataFrame(fold_rows)
             .groupby(['method','family'],as_index=False)
             .agg(mean_ap=('average_precision_known','mean'),
                  sd_ap=('average_precision_known','std'),
                  mean_roc_auc=('roc_auc_known','mean'),
                  mean_precision_at_5pct_known=('precision_at_5pct_known','mean'),
                  mean_recall_at_5pct_known=('recall_at_5pct_known','mean'))
             .sort_values('mean_ap',ascending=False))
    summary.to_csv(OUT/'anomaly_metrics_summary.csv',index=False)
    pd.DataFrame(all_topk).to_csv(OUT/'topk_all_nodes_label_coverage.csv',index=False)
    pd.DataFrame(overlap_rows).to_csv(OUT/'score_overlap_and_rank_correlation.csv',index=False)
    pd.DataFrame(complement_rows).to_csv(OUT/'xgb_false_negative_anomaly_diagnostics.csv',index=False)
    pd.DataFrame(time_rows).to_csv(OUT/'score_by_time_step.csv',index=False)
    pd.DataFrame(top_candidates).to_csv(OUT/'top_ranked_nodes_posthoc.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'runtime_by_fold.csv',index=False)
    pd.DataFrame(role_rows).to_csv(OUT/'link_role_illicit_enrichment.csv',index=False)
    pd.DataFrame(edge_rows).to_csv(OUT/'directed_edge_label_mixing_by_fold.csv',index=False)

    manifest={
        'phase':'1.8B','final_test_time_steps_used':False,
        'train_validate_folds':{f:{'train':list(t),'validation':list(v)} for f,(t,v) in FOLDS.items()},
        'unsupervised_train_includes_unknown':True,
        'labels_used_in_anomaly_fitting':False,
        'supervised_positive_control_XGBoost_labeled_train_only':True,
        'transductive_snapshot_graph':True,
        'known_label_selection_bias_warning':'Metrics are only for labeled nodes; high unknown fraction may cause selection bias.',
        'reported_ap':'sklearn average_precision_score on labeled validation nodes; not trapezoidal PR-AUC',
        'topk_known_definition':'Top k among known-labeled validation nodes (evaluation only).',
        'topk_all_definition':'Top k among all validation nodes; observed labels/coverage reported post hoc.',
        'score_direction':'higher_is_more_anomalous (XGB = higher supervised illicit probability)',
        'PCA_components_target':PCA_COMPONENTS,
        'LOF_novelty':True,'LOF_reference_sample':REFERENCE_SAMPLE,
        'IF_trees':ISO_TREES,'KNN_k':KNN_K,
        'fusion_weights':'equal 0.5/0.5 fixed before evaluation; train-ECDF normalized.',
        'graph_features_used':graph_names,
        'fold_details':details,
        'upstream_caveat':'Original public features appear standardized using global dataset statistics upstream.',
        'DBSCAN_reference':'Phase 1.7 binary noise labels; AP/AUC only, no top-K because of extensive ties.',
        'edge_label_shuffle':'Post-hoc time-stratified label permutation, non-causal; preserves label-missingness mask, not label-dependent degree.',
        'no_claim':'Statistical or structural anomaly does not establish illegal conduct.',
    }
    (OUT/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nPhase 1.8B complete. Validation summary (mean over 2 folds):')
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print(f'Outputs saved to: {OUT}')
    print('Final test time steps 35-49 were not scored or evaluated.')

if __name__=='__main__':
    main()
