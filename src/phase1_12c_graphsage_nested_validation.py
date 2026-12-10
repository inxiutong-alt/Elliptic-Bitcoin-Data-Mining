"""Phase 1.12C: outer-fold evaluation with INNER temporal early stopping.

Run from project root:
    python -m src.phase1_12c_graphsage_nested_validation --smoke
    python -m src.phase1_12c_graphsage_nested_validation

Uses only nodes/edges from time steps 1..34. The original Phase 1.11
selected an epoch using the same outer validation fold it reported. This
version fixes the model-selection bias with a temporal inner split:
  fold1: fit 1..12, early-stop selection 13..16; refit 1..16,
         independently evaluate 17..24.
  fold2: fit 1..18, early-stop selection 19..24; refit 1..24,
         independently evaluate 25..34.

Graph features of Unknown are retained in aggregation; Unknown NEVER
contributes a supervised loss. No held-out final-test rows (35..49) read.
The outer validation labels are used for metrics ONLY, not epoch choice.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

import torch
from torch.nn import functional as F
from src import phase1_11_graphsage_development_only as src11
from src import phase1_12_common as common

SEEDS=(42,52,62)
NESTED_SPLITS={
 'fold1':((1,12),(13,16),(1,16),(17,24)),
 'fold2':((1,18),(19,24),(1,24),(25,34)),
}
VARIANTS=(('local93','directed'),('local93','no_edges'),
          ('local93','shuffled_edges'),('all165','directed'))


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))


def to_torch(x):
    return torch.from_numpy(np.ascontiguousarray(x.astype(np.float32)))


def train_object(meta):
    idx,y=src11.known_indices_and_labels(meta)
    if len(idx)==0 or int(y.sum())==0 or int(y.sum())==len(y):
        raise ValueError('Need both Illicit and Licit among TRAIN known labels')
    return torch.from_numpy(idx.copy()),torch.from_numpy(y.astype(np.float32)),len(y),int(y.sum())


def new_net(n_features,cfg,seed):
    reset_seed(seed)
    net=src11.DirectedGraphSAGE(n_features,cfg.hidden,cfg.dropout)
    optimizer=torch.optim.AdamW(net.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    return net,optimizer


def select_epoch(Xfit,Xselect,mfit,mselect,adj_fit,adj_select,cfg,seed):
    """Uses only inner validation labels for checkpoint epoch selection."""
    it,yt,n_posneg,n_positive=train_object(mfit)
    ycheck_idx,ycheck=src11.known_indices_and_labels(mselect)
    if len(np.unique(ycheck)) != 2:
        raise ValueError('Inner validation must have both known classes')
    net, optimizer=new_net(Xfit.shape[1],cfg,seed)
    pos_weight=torch.tensor((n_posneg-n_positive)/n_positive,dtype=torch.float32)
    xt=to_torch(Xfit)
    xv=to_torch(Xselect)
    best_epoch=1
    best_ap=-np.inf
    stale=0
    history=[]
    begin=time.perf_counter()
    for epoch in range(1,cfg.epochs+1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        logits=net(xt,*adj_fit)
        loss=F.binary_cross_entropy_with_logits(logits[it],yt,pos_weight=pos_weight)
        loss.backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            scores=torch.sigmoid(net(xv,*adj_select)).numpy()
        ap=float(average_precision_score(ycheck,scores[ycheck_idx]))
        history.append({'epoch':epoch,'inner_train_bce':float(loss.item()),
                        'inner_selection_ap':ap})
        if ap > best_ap+cfg.min_delta:
            best_ap,best_epoch=ap,epoch
            stale=0
        else:
            stale+=1
        if stale>=cfg.patience:
            break
    return best_epoch,best_ap,time.perf_counter()-begin,history


def refit_fixed_epoch(Xtrain,Xouter,mtrain,adj_train,adj_outer,cfg,seed,chosen_epoch):
    """Fresh model fit using full outer TRAIN labels, for the fixed chosen epoch count.
    Outer validation is scored once at the end; no checkpoint selection.
    """
    idx,y,n_known,n_pos=train_object(mtrain)
    net,opt=new_net(Xtrain.shape[1],cfg,seed)
    pos_weight=torch.tensor((n_known-n_pos)/n_pos,dtype=torch.float32)
    xtr=to_torch(Xtrain)
    xva=to_torch(Xouter)
    t0=time.perf_counter()
    for _ in range(chosen_epoch):
        net.train()
        opt.zero_grad(set_to_none=True)
        logits=net(xtr,*adj_train)
        loss=F.binary_cross_entropy_with_logits(logits[idx],y,pos_weight=pos_weight)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        scores=torch.sigmoid(net(xva,*adj_outer)).numpy()
    return scores,time.perf_counter()-t0


def prepared_stage(nodes,X,edges,interval):
    return src11.slice_stage(nodes,X,edges,*interval)


def stage_adjacency(meta,src,dst,times,structure,seed,offset):
    return src11.adjacency_matrices(len(meta),src,dst,times,structure,seed+offset)


def run(cfg):
    out=common.ROOT/'outputs'/('phase1_12c_smoke' if cfg.smoke else 'phase1_12c')
    out.mkdir(parents=True,exist_ok=True)
    nodes,X,edges=src11.load_development()
    variants=(('local93','directed'),('local93','no_edges')) if cfg.smoke else VARIANTS
    seeds=(42,) if cfg.smoke else SEEDS
    rows=[]; curves=[]; tops=[]; preds=[]
    print('Phase 1.12C: INNER temporal early-stop; outer folds for evaluation only.')
    for fold,(inner_fit,inner_sel,outer_fit,outer_eval) in NESTED_SPLITS.items():
        mi,xi,si,di,ti=prepared_stage(nodes,X,edges,inner_fit)
        ms,xs,ss,ds,ts=prepared_stage(nodes,X,edges,inner_sel)
        mt,xt,st,dt,tt=prepared_stage(nodes,X,edges,outer_fit)
        mv,xv,sv,dv,tv=prepared_stage(nodes,X,edges,outer_eval)
        # The graph snapshots have no time-crossing edges. Each stage is independent.
        sets=[set(m.node_idx) for m in (mi,ms,mv)]
        if sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2]:
            raise AssertionError('Inner train/selection and outer evaluation overlap')
        for view,structure in variants:
            nfeat=93 if view=='local93' else 165
            # Strict inner feature scaler is fit on INNER training nodes only.
            scaler_i=StandardScaler()
            xi_z=scaler_i.fit_transform(xi[:,:nfeat]).astype(np.float32)
            xs_z=scaler_i.transform(xs[:,:nfeat]).astype(np.float32)
            # Independent outer retraining on the complete outer training window.
            scaler_o=StandardScaler()
            xt_z=scaler_o.fit_transform(xt[:,:nfeat]).astype(np.float32)
            xv_z=scaler_o.transform(xv[:,:nfeat]).astype(np.float32)
            for seed in seeds:
                a_i=stage_adjacency(mi,si,di,ti,structure,seed,1000)
                a_s=stage_adjacency(ms,ss,ds,ts,structure,seed,2000)
                epoch,inner_ap,sel_time,history=select_epoch(
                    xi_z,xs_z,mi,ms,a_i,a_s,cfg,seed)
                a_t=stage_adjacency(mt,st,dt,tt,structure,seed,3000)
                a_v=stage_adjacency(mv,sv,dv,tv,structure,seed,4000)
                scores,fit_time=refit_fixed_epoch(
                    xt_z,xv_z,mt,a_t,a_v,cfg,seed,epoch)
                idx,y=src11.known_indices_and_labels(mv)
                metrics=src11.model_score(y,scores[idx])
                row={'fold':fold,'view':view,'structure':structure,'seed':seed,
                     'input_dim':nfeat,'n_inner_fit_nodes':len(mi),
                     'n_inner_fit_known':len(src11.known_indices_and_labels(mi)[0]),
                     'n_inner_selection_nodes':len(ms),
                     'n_inner_selection_known':len(src11.known_indices_and_labels(ms)[0]),
                     'n_outer_train_nodes':len(mt),
                     'n_outer_train_known':len(src11.known_indices_and_labels(mt)[0]),
                     'n_outer_eval_nodes':len(mv), 'n_outer_eval_known':len(idx),
                     'n_outer_eval_illicit':int(y.sum()),
                     'selected_epoch_from_inner_only':epoch,
                     'inner_selection_best_ap':inner_ap,
                     'inner_selection_seconds':sel_time,
                     'outer_refit_and_score_seconds':fit_time,
                     **metrics}
                rows.append(row)
                for h in history:
                    curves.append({'fold':fold,'view':view,'structure':structure,
                                   'seed':seed,**h})
                for frac in (.01,.05):
                    tops.append({'fold':fold,'view':view,'structure':structure,
                                 'seed':seed,'top_fraction':frac,
                                 **src11.all_node_hits(mv['class'].to_numpy(),scores,frac)})
                preds.append(pd.DataFrame({
                    'fold':fold,'view':view,'structure':structure,'seed':seed,
                    'node_idx':mv.node_idx.to_numpy(),
                    'time_step':mv.time_step.to_numpy(),
                    'class':mv['class'].to_numpy(),
                    'predicted_illicit_probability':scores}))
                print(f' {fold}/{view}/{structure}/seed{seed} inner_best_epoch={epoch} '
                      f'inner_AP={inner_ap:.4f} outer_AP={metrics["ap"]:.4f} '
                      f'outer_AUROC={metrics["roc_auc"]:.4f}')
    result=pd.DataFrame(rows)
    result.to_csv(out/'gnn_nested_metrics_by_fold_seed.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'gnn_inner_learning_curves.csv',index=False)
    pd.DataFrame(tops).to_csv(out/'gnn_nested_all_node_topk.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(out/'gnn_nested_outer_validation_predictions.csv.gz',index=False,compression='gzip')
    summary=result.groupby(['fold','view','structure'],as_index=False).agg(
        mean_outer_ap=('ap','mean'),sd_outer_ap=('ap','std'),
        mean_outer_roc_auc=('roc_auc','mean'),
        mean_selected_epoch=('selected_epoch_from_inner_only','mean'),
        mean_outer_seconds=('outer_refit_and_score_seconds','mean'))
    summary.to_csv(out/'gnn_nested_summary.csv',index=False)
    # Paired real-vs-shuffle and real-vs-no-edge ablation for shared seeds.
    directed=result[result.structure.eq('directed')][['fold','view','seed','ap']].rename(columns={'ap':'ap_directed'})
    control=result[result.structure.ne('directed')]
    paired=control.merge(directed,on=['fold','view','seed'],validate='many_to_one')
    if len(paired):
        paired['ap_directed_minus_control']=paired.ap_directed-paired.ap
        paired.to_csv(out/'gnn_nested_paired_graph_ablation.csv',index=False)
    manifest={'phase':'1.12C','status':'post-final-test supplemental development-only analysis',
       'test_steps_35_49_read':False,'inner_and_outer_splits':NESTED_SPLITS,
       'views_and_controls':variants,'seeds':seeds,
       'early_stop_selection':'Inner validation only; then fresh model refit on entire outer train for selected epoch count',
       'outer_eval_use':'Metrics only, never checkpoint selection',
       'unknown_nodes':'Retain in graph/StandardScaler; exclude Unknown from BCE loss and known-label metrics',
       'hyperparameters':{'max_epochs':cfg.epochs,'patience':cfg.patience,
           'hidden':cfg.hidden,'dropout':cfg.dropout,'lr':cfg.lr,
           'weight_decay':cfg.weight_decay,'min_delta':cfg.min_delta},
       'smoke':cfg.smoke}
    (out/'gnn_nested_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nComplete:',out,'\n',summary.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--epochs',type=int,default=70)
    parser.add_argument('--patience',type=int,default=12)
    parser.add_argument('--hidden',type=int,default=48)
    parser.add_argument('--dropout',type=float,default=.25)
    parser.add_argument('--lr',type=float,default=.0015)
    parser.add_argument('--weight-decay',dest='weight_decay',type=float,default=1e-4)
    parser.add_argument('--min-delta',dest='min_delta',type=float,default=1e-5)
    args=parser.parse_args()
    if args.smoke:args.epochs,args.patience=3,3
    run(args)
