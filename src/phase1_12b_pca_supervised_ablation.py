"""Supplementary TRAIN-ONLY PCA vs original XGBoost ablation.
Run: python -m src.phase1_12b_pca_supervised_ablation
Quick verification: python -m src.phase1_12b_pca_supervised_ablation --smoke
Final test 35..49 is NEVER loaded or scored. No test-driven model choice.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src import phase1_12_common as common
from src.phase1_9b_neighborhood_predictive_validation import XGB_PARAMS

OUT = common.ROOT / 'outputs' / 'phase1_12b'
SEEDS = (42, 52, 62)
PCA_DIMENSIONS = (30, 53, 74)


def run(args):
    out=common.ROOT/'outputs'/('phase1_12b_smoke' if args.smoke else 'phase1_12b')
    out.mkdir(parents=True, exist_ok=True)
    meta, X = common.load_dev_nodes()
    rows, variance_rows = [], []
    seeds = (42,) if args.smoke else SEEDS
    variants = ('original165', 'pca30') if args.smoke else ('original165', 'pca30', 'pca53', 'pca74')
    print('Phase 1.12B: development-only supervised PCA ablation; train-label-only PCA fitting')
    for fold in common.FOLDS:
        mt, mv, xt, xv = common.fold_data(meta, X, fold)
        known_train, y_train = common.known_targets(mt)
        known_val, _ = common.known_targets(mv)
        train = xt[known_train]
        # PCA/scaling fit ONLY on labeled training nodes. Unknown is not used.
        scale = StandardScaler()
        train_scaled = scale.fit_transform(train).astype(np.float32)
        val_scaled = scale.transform(xv).astype(np.float32)
        dim = max(int(v[3:]) for v in variants if v.startswith('pca'))
        reducer = PCA(n_components=dim, svd_solver='randomized', random_state=42, whiten=False)
        t0 = time.perf_counter()
        projected_train = reducer.fit_transform(train_scaled).astype(np.float32)
        projected_val = reducer.transform(val_scaled).astype(np.float32)
        pca_cost = time.perf_counter() - t0
        print(f'{fold}: train labeled={len(train):,}, val labeled={known_val.sum():,}, PCA maximum={dim}')
        for d in sorted({int(v[3:]) for v in variants if v.startswith('pca')}):
            variance_rows.append({'fold':fold,'n_pcs':d,
                'explained_variance_ratio_cumulative':float(reducer.explained_variance_ratio_[:d].sum()),
                'n_train_labeled':len(train),'pca_fit_transform_seconds':pca_cost})
        matrices = {'original165': (train, xv)}
        matrices.update({f'pca{d}':(projected_train[:,:d],projected_val[:,:d])
                         for d in {int(v[3:]) for v in variants if v.startswith('pca')}})
        for seed in seeds:
            for variant in variants:
                a,b = matrices[variant]
                n_pos = int(y_train.sum()); n_neg = int(len(y_train)-n_pos)
                params = dict(XGB_PARAMS)
                params.update(random_state=seed)
                if args.smoke:
                    params.update(n_estimators=12, n_jobs=2)
                model = XGBClassifier(**params, scale_pos_weight=n_neg/n_pos)
                tic=time.perf_counter()
                model.fit(a,y_train)
                scores=model.predict_proba(b)[:,1]
                elapsed=time.perf_counter()-tic
                metric=common.label_metrics(mv,scores)
                rows.append({'fold':fold,'seed':seed,'variant':variant,
                    'n_features':a.shape[1],'n_train_labeled':len(train),
                    'fit_predict_seconds':elapsed,**metric,**common.topk_all(mv,scores)})
                print(f'  {fold} {variant} seed={seed}: AP={metric["ap_known"]:.5f} AUC={metric["roc_auc_known"]:.4f}')
    data=pd.DataFrame(rows)
    data.to_csv(out/'pca_metrics_by_fold_seed.csv',index=False)
    vdf=pd.DataFrame(variance_rows)
    vdf.to_csv(out/'pca_explained_variance.csv',index=False)
    baseline=data[data.variant.eq('original165')][['fold','seed','ap_known']].rename(columns={'ap_known':'ap_original'})
    diffs=data.merge(baseline,on=['fold','seed'],validate='many_to_one')
    diffs['paired_delta_ap']=diffs.ap_known-diffs.ap_original
    diffs.to_csv(out/'pca_paired_deltas.csv',index=False)
    summary=diffs.groupby(['variant','fold'],as_index=False).agg(
        mean_ap=('ap_known','mean'),sd_ap=('ap_known','std'),
        mean_delta_ap=('paired_delta_ap','mean'),
        min_delta_ap=('paired_delta_ap','min'),max_delta_ap=('paired_delta_ap','max'),
        mean_seconds=('fit_predict_seconds','mean'))
    summary.to_csv(out/'pca_summary.csv',index=False)
    manifest={'phase':'1.12B','test_steps_35_49_used':False,
        'status':'post-final-test exploratory development analysis',
        'pca_fit_scope':'labeled train-fold only; never validation',
        'xgb_params':dict(XGB_PARAMS),'seeds':list(seeds),
        'variants':list(variants),'smoke':args.smoke}
    (out/'pca_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Finished:',out, '\n',summary.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true',help='Short functional test (writes to real output directory, marked smoke)')
    run(parser.parse_args())
