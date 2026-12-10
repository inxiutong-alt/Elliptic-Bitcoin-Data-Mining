"""Phase 1.12A: How does Unknown composition change anomaly detection?

Development ONLY (steps 1-34); final test 35-49 is never loaded.

Important: this is a sensitivity experiment, not an estimation of the
true illicit prevalence among Unknown, which is not identifiable from the
available labels. Labels are used to choose known-only training cohorts and
to evaluate known-label validation transactions. No Unknown pseudo-labels.

Run:
  python -m src.phase1_12a_unknown_sensitivity --smoke
  python -m src.phase1_12a_unknown_sensitivity
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from src import phase1_12_common as common

SEEDS = (42, 52, 62)
N_PCS = 30
REFERENCE_SIZE = 5000
IF_TREES = 150
IF_MAX_SAMPLES = 8192
KNN_K = 20
LOF_NEIGHBORS = 35


def choose_cohort(classes, condition, seed):
    """Index selection is restricted to TRAIN time steps, never validation."""
    rng=np.random.default_rng(seed+229)
    classes=np.asarray(classes)
    known=np.flatnonzero((classes=='1')|(classes=='2'))
    unlabeled=np.flatnonzero(classes=='unknown')
    if not len(known) or not len(unlabeled):
        raise ValueError('Need both known and Unknown training rows')
    if condition=='all_nodes':
        selected=np.arange(len(classes))
    elif condition.startswith('retain_unknown_'):
        frac=float(condition[len('retain_unknown_'):])
        n=int(round(len(unlabeled)*frac))
        selected=np.r_[known, rng.choice(unlabeled,size=n,replace=False)]
    elif condition.startswith('matched_share_'):
        # Constant total cohort size = number of labeled train nodes.
        # Change the Unknown share while controlling the reference size.
        share=float(condition[len('matched_share_'):])
        n_total=len(known)
        n_u=int(round(n_total*share))
        n_k=n_total-n_u
        selected=np.r_[rng.choice(known,size=n_k,replace=False),
                       rng.choice(unlabeled,size=n_u,replace=False)]
    else:
        raise ValueError(f'Unknown cohort: {condition}')
    selected=np.sort(selected.astype(np.int64))
    return selected


def anomaly_methods(train_all, val_all, chosen_idx, seed, smoke=False):
    """All cohort fits share exactly the same (training-only) PCA space.

    train_all is transformed train coordinates. No validation points fit
    the PCA, the anomaly model, or the LOF/KNN reference neighbor index.
    """
    pool=train_all[chosen_idx]
    if not np.isfinite(pool).all() or not len(pool):
        raise ValueError('Bad cohort')
    t0=time.perf_counter()
    iso=IsolationForest(n_estimators=20 if smoke else IF_TREES,
                        max_samples=min(256 if smoke else IF_MAX_SAMPLES,len(pool)),
                        contamination='auto',n_jobs=4,random_state=seed)
    iso.fit(pool)
    if_score=-iso.score_samples(val_all)
    if_cost=time.perf_counter()-t0
    ref_size=min(400 if smoke else REFERENCE_SIZE,len(pool))
    rng=np.random.default_rng(seed+79)
    ref=pool[rng.choice(len(pool),size=ref_size,replace=False)]
    if len(ref)<=LOF_NEIGHBORS+1:
        raise ValueError('Too few reference points for LOF')
    t0=time.perf_counter()
    lof=LocalOutlierFactor(n_neighbors=LOF_NEIGHBORS,novelty=True,n_jobs=4)
    lof.fit(ref)
    lof_score=-lof.score_samples(val_all)
    lof_cost=time.perf_counter()-t0
    t0=time.perf_counter()
    nn=NearestNeighbors(n_neighbors=KNN_K,metric='euclidean',n_jobs=4)
    nn.fit(ref)
    knn_scores=nn.kneighbors(val_all,return_distance=True)[0].mean(axis=1)
    knn_cost=time.perf_counter()-t0
    return {
        'IsolationForest':(if_score,if_cost),
        'LOF_novelty':(lof_score,lof_cost),
        'KNN_mean_distance':(knn_scores,knn_cost)
    },ref_size


def run(args):
    out=common.ROOT/'outputs'/('phase1_12a_smoke' if args.smoke else 'phase1_12a')
    out.mkdir(parents=True,exist_ok=True)
    meta,X=common.load_dev_nodes()
    rows=[]; transform_rows=[]
    conditions=('all_nodes','retain_unknown_0.50','retain_unknown_0.25',
                'retain_unknown_0.00','matched_share_0.75',
                'matched_share_0.50','matched_share_0.25','matched_share_0.00')
    if args.smoke:
        conditions=('all_nodes','retain_unknown_0.00','matched_share_0.75')
    seeds=(42,) if args.smoke else SEEDS
    print('Phase 1.12A: Unknown sensitivity on dev folds ONLY')
    for fold in common.FOLDS:
        mt,mv,xt,xv=common.fold_data(meta,X,fold)
        # Fit preprocessing ON THE FULL TRAIN WINDOW, no validation rows.
        # Shared representation intentionally isolates anomaly reference
        # composition rather than confounding it with varying PCA axes.
        tic=time.perf_counter()
        transform=PowerTransformer(method='yeo-johnson',standardize=True)
        train_yj=transform.fit_transform(xt)
        val_yj=transform.transform(xv)
        reducer=PCA(n_components=N_PCS,svd_solver='randomized',whiten=True,random_state=42)
        train_pc=reducer.fit_transform(train_yj).astype(np.float32)
        val_pc=reducer.transform(val_yj).astype(np.float32)
        transform_rows.append({'fold':fold,'n_train_all':len(mt),
            'train_illicit':int((mt['class']=='1').sum()),
            'train_licit':int((mt['class']=='2').sum()),
            'train_unknown':int((mt['class']=='unknown').sum()),
            'pca_cumulative_variance_ratio':float(reducer.explained_variance_ratio_.sum()),
            'seconds':time.perf_counter()-tic})
        print(f'{fold}: {len(mt):,} training nodes -> common {N_PCS}-component space')
        for seed in seeds:
            for condition in conditions:
                chosen=choose_cohort(mt['class'].to_numpy(),condition,seed)
                n_unknown=int((mt['class'].to_numpy()[chosen]=='unknown').sum())
                scores,ref_n=anomaly_methods(train_pc,val_pc,chosen,seed,args.smoke)
                for method,(pred,seconds) in scores.items():
                    row={'fold':fold,'seed':seed,'training_cohort':condition,'method':method,
                         'n_train_reference':len(chosen),
                         'n_train_unknown':n_unknown,
                         'reference_unknown_share':n_unknown/len(chosen),
                         'n_reference_neighbors':ref_n,
                         'fit_score_seconds':seconds,
                         **common.label_metrics(mv,pred),
                         **common.topk_all(mv,pred,fraction=.01)}
                    rows.append(row)
                    print(f'  {fold} seed={seed} {condition:>22} {method:18} '
                          f'AP={row["ap_known"]:.4f} AUC={row["roc_auc_known"]:.4f}')
    res=pd.DataFrame(rows)
    res.to_csv(out/'unknown_sensitivity_by_fold_seed.csv',index=False)
    pd.DataFrame(transform_rows).to_csv(out/'shared_preprocessing_diagnostics.csv',index=False)
    summary=res.groupby(['training_cohort','method','fold'],as_index=False).agg(
        mean_ap=('ap_known','mean'),sd_ap=('ap_known','std'),
        mean_roc_auc=('roc_auc_known','mean'),
        mean_illicit_hit_top1pct=('top_k_illicit_known','mean'),
        mean_unknown_top1pct=('top_k_unknown','mean'),
        mean_train_reference=('n_train_reference','mean'),
        mean_train_unknown_share=('reference_unknown_share','mean'))
    summary.to_csv(out/'unknown_sensitivity_summary.csv',index=False)
    base=res[res.training_cohort=='all_nodes'][['fold','seed','method','ap_known']].rename(columns={'ap_known':'all_nodes_ap'})
    compared=res.merge(base,on=['fold','seed','method'],validate='many_to_one')
    compared['delta_ap_vs_all_nodes']=compared.ap_known-compared.all_nodes_ap
    compared.to_csv(out/'unknown_sensitivity_paired_deltas.csv',index=False)
    manifest={'phase':'1.12A','final_time_steps_used':False,
        'status':'post-final-test supplementary development-only study',
        'time_folds':common.FOLDS,
        'training_cohorts':list(conditions),'seeds':list(seeds),
        'methods':['IsolationForest','LOF_novelty','KNN_mean_distance'],
        'method_score_direction':'higher=more anomalous',
        'shared_preprocessing':'YeoJohnson + whitened PCA30 fit only on ALL training-window nodes; shared between training cohort variants',
        'training_labels':'Used to define known vs unknown reference cohorts, never as anomaly classification targets',
        'validation_labels':'Used for evaluation of known label subset only',
        'unlabeled_limit':'No real false-positive rate or accuracy can be measured for Unknown',
        'smoke':args.smoke}
    (out/'unknown_sensitivity_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Complete:',out)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    run(ap.parse_args())
