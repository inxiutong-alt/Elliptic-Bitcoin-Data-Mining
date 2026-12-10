"""Phase 1.13: Three-view supervised EARLY-fusion development ablations.

Run from the existing Elliptic project root:
    python -m src.phase1_13_multiview_fusion --self-test
    python -m src.phase1_13_multiview_fusion

F1–F7 = all nonempty subsets of:
  V1: transaction 165 published features
  V2: degree4 + inbound/outbound one-hop neighbor means (190 graph features)
  V3: five TRAIN-WINDOW-FITTED unsupervised anomaly/pattern features

Only time steps 1–34. This is POST-FINAL-TEST exploratory development analysis.
The frozen A0 and A3 from Phase 1.10 MUST NOT be reselected on test 35–49.

Unknown contributes to label-blind unsupervised fitting and the graph-derived
features but NEVER supplies a supervised XGBoost target nor a binary metric.
Snapshot graph context is transductive, NOT streaming/real-time inference.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import PowerTransformer
from xgboost import XGBClassifier

from src import phase1_9b_neighborhood_predictive_validation as p19

ROOT = p19.ROOT
FOLDS = p19.FOLDS
SEEDS = (42, 52, 62)
TOP_FRACTIONS = (0.01, 0.05)
VIEW_SPECS = {
    "F1_V1_transaction": ("V1",),
    "F2_V2_graph": ("V2",),
    "F3_V3_anomaly_pattern": ("V3",),
    "F4_V1_V2": ("V1", "V2"),
    "F5_V1_V3": ("V1", "V3"),
    "F6_V2_V3": ("V2", "V3"),
    "F7_V1_V2_V3": ("V1", "V2", "V3"),
}
V3_NAMES = (
    "an_iso_forest_score",
    "an_pca30_reconstruction_mse",
    "an_kmeans2_nearest_centroid_distance",
    "an_kmeans2_cluster_id",
    "an_pca30_whitened_norm",
)
EXPECTED_19B = {
    ("fold1", "F1_V1_transaction"): 0.887158,
    ("fold2", "F1_V1_transaction"): 0.985086,
    ("fold1", "F4_V1_V2"): 0.890966,
    ("fold2", "F4_V1_V2"): 0.988734,
}


def validate_metadata(df: pd.DataFrame) -> None:
    required = {"node_idx", "time_step", "class"}
    if not required.issubset(df):
        raise ValueError(f"Required metadata absent: {required - set(df)}")
    if not df.node_idx.is_unique:
        raise ValueError("Duplicated node IDs")
    if not df.time_step.between(1, 34).all():
        raise AssertionError("FINAL TEST STEPS 35-49 MUST NOT BE LOADED")
    if not df["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Unexpected class: Unknown cannot be used as Licit")


def build_v3(X_train_all: np.ndarray, X_train_known: np.ndarray,
             X_validation: np.ndarray, smoke: bool = False):
    """Fit YJ/PCA/IF/KMeans using only all TRAIN time-window node features.

    Validation labels are never accessed; training known labels not used in
    feature fits. All train known nodes and all validation nodes scored.
    IF scores are score_samples on train and validation, not labels or calibrated
    probabilities; PCA/KMeans scores are geometric, not illicit probabilities.
    """
    ts = time.perf_counter()
    pca_n = min(6 if smoke else 30, X_train_all.shape[1], len(X_train_all) - 1)
    if pca_n < 2:
        raise ValueError("Too few train rows for PCA")
    transformer = PowerTransformer(method="yeo-johnson", standardize=True)
    Zall = transformer.fit_transform(X_train_all).astype(np.float32)
    # Fit once, then transform the labeled train rows and all validation rows.
    reducer = PCA(n_components=pca_n, whiten=True,
                  svd_solver="randomized", random_state=42)
    Pall = reducer.fit_transform(Zall).astype(np.float32)
    del Zall

    forest = IsolationForest(
        n_estimators=20 if smoke else 150,
        max_samples=min(256 if smoke else 8192, len(Pall)),
        contamination="auto", n_jobs=4, random_state=42)
    forest.fit(Pall)
    rng = np.random.default_rng(42)
    n_kmeans = min(500 if smoke else 12_000, len(Pall))
    kmidx = rng.choice(len(Pall), size=n_kmeans, replace=False)
    centers = KMeans(n_clusters=2, random_state=42, n_init=8)
    centers.fit(Pall[kmidx])

    def score(X):
        Z = transformer.transform(X).astype(np.float32)
        P = reducer.transform(Z).astype(np.float32)
        recon = reducer.inverse_transform(P)
        err = np.mean((Z - recon) ** 2, axis=1)
        km_distances = centers.transform(P)
        minimum = np.min(km_distances, axis=1)
        km_id = np.argmin(km_distances, axis=1).astype(np.float32)
        values = np.column_stack([
            -forest.score_samples(P),
            err,
            minimum,
            km_id,
            np.linalg.norm(P, axis=1) / math.sqrt(pca_n),
        ]).astype(np.float32)
        if values.shape != (len(X), len(V3_NAMES)) or not np.isfinite(values).all():
            raise ValueError("V3 anomaly/pattern features are invalid")
        return values

    train_result = score(X_train_known)
    val_result = score(X_validation)
    metadata = {
        "pca_components": pca_n,
        "pca_explained_variance": float(reducer.explained_variance_ratio_.sum()),
        "forest_reference_nodes": int(len(X_train_all)),
        "kmeans_reference_nodes": int(n_kmeans),
        "unsupervised_fit_and_score_seconds": round(time.perf_counter() - ts, 3),
    }
    return train_result, val_result, metadata


def all_node_topk(classes, scores, fraction):
    classes = np.asarray(classes)
    scores = np.asarray(scores)
    k = max(1, math.ceil(fraction * len(scores)))
    top = np.argsort(-scores, kind="stable")[:k]
    c = classes[top]
    return {
        "top_fraction": fraction,
        "n_reviewed": k,
        "illicit_known_hits": int(np.sum(c == "1")),
        "licit_known_hits": int(np.sum(c == "2")),
        "unknown_reviewed": int(np.sum(c == "unknown")),
        "unknown_share": float(np.mean(c == "unknown")),
    }


def synthetic_inputs():
    """Standalone input fixture for --self-test; never claims real evidence."""
    rng = np.random.default_rng(2031)
    per_step = 85
    steps = np.repeat(np.arange(1, 35), per_step)
    n = len(steps)
    X = rng.normal(size=(n, 165)).astype(np.float32)
    # Make labels depend on some feature signal and produce substantial Unknown.
    pr = 1 / (1 + np.exp(-(X[:, 0] * .8 - X[:, 1] * .3 - 1)))
    y = rng.random(n) < pr
    known = rng.random(n) < .32
    classes = np.where(known, np.where(y, "1", "2"), "unknown")
    df = pd.DataFrame(X, columns=p19.FEAT)
    df.insert(0, "node_idx", np.arange(n, dtype=np.int64))
    df.insert(1, "time_step", steps)
    df.insert(2, "class", classes)
    counts = rng.poisson(2, size=(n, 4)).astype(np.float32)
    for i, key in enumerate(p19.COUNTS):
        df[key] = counts[:, i]
    for k in ("in1", "out1", "in2", "out2"):
        cols = p19.HOP_NAMES[k]
        vals = X[:, :93] * 0.2 + rng.normal(size=(n, 93)).astype(np.float32)
        df = pd.concat([df, pd.DataFrame(vals, columns=cols)], axis=1)
    graph_cols = [f"graph_synthetic_{j:02d}" for j in range(16)]
    df = pd.concat([df, pd.DataFrame(rng.normal(size=(n, 16)).astype(np.float32),
                                      columns=graph_cols)], axis=1)
    return df, graph_cols


def run(smoke=False, self_test=False, seeds=None):
    out = ROOT / "outputs" / ("phase1_13_self_test" if self_test else
                                "phase1_13_smoke" if smoke else "phase1_13")
    out.mkdir(parents=True, exist_ok=True)
    if self_test:
        df, graph_cols = synthetic_inputs()
    else:
        df, graph_cols = p19.load_data()
    validate_metadata(df)
    arrays, names = p19.build_view_arrays(df, graph_cols)
    known = df["class"].isin(["1", "2"]).to_numpy()
    t = df.time_step.to_numpy()
    cls = df["class"].to_numpy()
    v1 = arrays["original"]
    v2 = np.concatenate([arrays["degree4"], arrays["in1"], arrays["out1"]], axis=1)
    view_names = {"V1": list(names["original"]),
                  "V2": list(names["degree4"] + names["in1"] + names["out1"]),
                  "V3": list(V3_NAMES)}
    if v1.shape[1] != 165 or v2.shape[1] != 190:
        raise AssertionError(f"Unexpected feature dimensions: {v1.shape}, {v2.shape}")
    seeds = tuple(seeds if seeds is not None else (42,) if (smoke or self_test) else SEEDS)
    folds_to_run = ["fold1"] if (smoke or self_test) else list(FOLDS)
    n_estimators = 20 if (smoke or self_test) else p19.XGB_PARAMS["n_estimators"]
    rows, top_rows, time_rows, gain_rows, prediction_frames, metadata_rows = [], [], [], [], [], []
    print("Phase 1.13: F1–F7 early multi-view fusion; DEV STEPS 1–34 ONLY")
    print("V1=165 original, V2=190 directed graph, V3=5 label-blind anomaly/pattern")
    print("Seeds:", seeds, "| Label-free fitting uses training time window only.")
    for fold in folds_to_run:
        r = FOLDS[fold]
        train_all = np.flatnonzero((t>=r["train"][0]) & (t<=r["train"][1]))
        tr = train_all[known[train_all]]
        val = np.flatnonzero((t>=r["validation"][0]) & (t<=r["validation"][1]))
        if smoke:
            rng = np.random.default_rng(42)
            train_all = np.sort(rng.choice(train_all, size=min(3000,len(train_all)), replace=False))
            tr = train_all[known[train_all]]
            val = np.sort(rng.choice(val, size=min(1500,len(val)), replace=False))
        val_known = known[val]
        ytr = (cls[tr]=="1").astype(np.int8)
        yva = (cls[val[val_known]]=="1").astype(np.int8)
        if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
            raise ValueError(f"{fold} needs both labeled classes")
        train_v3, val_v3, desc = build_v3(v1[train_all], v1[tr], v1[val], smoke=smoke or self_test)
        metadata_rows.append({"fold":fold, "train_all":len(train_all),
                              "train_known":len(tr), "validation_all":len(val),
                              "validation_known":int(val_known.sum()), **desc})
        trmat = {"V1":v1[tr], "V2":v2[tr], "V3":train_v3}
        vamat = {"V1":v1[val], "V2":v2[val], "V3":val_v3}
        yneg, ypos = int((ytr==0).sum()), int((ytr==1).sum())
        print(f" {fold}: known train={len(tr):,} ({ypos:,} illicit), known validation={len(yva):,}")
        for seed in seeds:
            params = dict(p19.XGB_PARAMS)
            params.update(n_estimators=n_estimators, random_state=seed)
            for variant, blocks in VIEW_SPECS.items():
                feature_names = [f for block in blocks for f in view_names[block]]
                if len(feature_names) != len(set(feature_names)):
                    raise AssertionError(f"Duplicate features in {variant}")
                Xtr = np.concatenate([trmat[block] for block in blocks], axis=1)
                Xva = np.concatenate([vamat[block] for block in blocks], axis=1)
                tic = time.perf_counter()
                mdl = XGBClassifier(**params, scale_pos_weight=yneg/ypos)
                mdl.fit(Xtr, ytr)
                scores = mdl.predict_proba(Xva)[:, 1].astype(np.float32)
                duration = time.perf_counter() - tic
                m = p19.metrics_for_labeled(yva, scores[val_known])
                row={"fold":fold,"seed":seed,"variant":variant,
                     "views":"+".join(blocks),"n_features":Xtr.shape[1],
                     "n_train_labeled":len(tr), "n_train_illicit":ypos,
                     "n_val_all":len(val),"n_val_known":len(yva),
                     "n_val_illicit":int(yva.sum()),
                     "known_illicit_baseline":float(yva.mean()),
                     "fit_predict_seconds":round(duration,3),**m}
                rows.append(row)
                for frac in TOP_FRACTIONS:
                    top_rows.append({"fold":fold,"seed":seed,"variant":variant,
                                     **all_node_topk(cls[val],scores,frac)})
                for step in range(r["validation"][0],r["validation"][1]+1):
                    sel=(t[val]==step) & val_known
                    if sel.any():
                        yy=(cls[val[sel]]=="1").astype(np.int8)
                        time_rows.append({"fold":fold,"seed":seed,"variant":variant,
                                          "time_step":step,"n_known":len(yy),
                                          "n_illicit":int(yy.sum()),
                                          "illicit_baseline":float(yy.mean()),
                                          "ap":float(average_precision_score(yy,scores[sel])) if len(np.unique(yy))==2 else np.nan,
                                          "roc_auc":float(roc_auc_score(yy,scores[sel])) if len(np.unique(yy))==2 else np.nan})
                importances=mdl.feature_importances_
                start=0
                for block in blocks:
                    end=start+len(view_names[block])
                    gain_rows.append({"fold":fold,"seed":seed,"variant":variant,
                                     "view":block,"n_features":end-start,
                                     "gain_sum":float(importances[start:end].sum())})
                    start=end
                if seed==42:
                    prediction_frames.append(pd.DataFrame({"fold":fold,"seed":seed,
                        "variant":variant,"node_idx":df.iloc[val].node_idx.to_numpy(),
                        "time_step":t[val],"class":cls[val],"score":scores}))
                print(f"   {variant:<22} seed={seed:<2} AP={m['ap']:.5f} "
                      f"AUC={m['roc_auc']:.5f} train+score={duration:.1f}s")
                del Xtr,Xva,mdl

    dfm = pd.DataFrame(rows)
    dfm.to_csv(out/"multiview_metrics_by_fold_seed.csv",index=False)
    pd.DataFrame(metadata_rows).to_csv(out/"multiview_unsupervised_fit_diagnostics.csv",index=False)
    df_top=pd.DataFrame(top_rows)
    df_top.to_csv(out/"multiview_topk_all_nodes.csv",index=False)
    pd.DataFrame(time_rows).to_csv(out/"multiview_ap_by_time_step.csv",index=False)
    pd.DataFrame(gain_rows).to_csv(out/"multiview_gain_by_view.csv",index=False)
    if prediction_frames:
        pd.concat(prediction_frames,ignore_index=True).to_csv(
            out/"multiview_validation_scores_seed42.csv.gz",index=False,compression="gzip")

    baseline=dfm[dfm.variant=="F1_V1_transaction"][["fold","seed","ap","tp","fp","fn"]].rename(
        columns={"ap":"baseline_ap","tp":"baseline_tp","fp":"baseline_fp","fn":"baseline_fn"})
    paired=dfm.merge(baseline,on=["fold","seed"],validate="many_to_one")
    paired["delta_ap_vs_F1"]=paired.ap-paired.baseline_ap
    paired["delta_tp_vs_F1"]=paired.tp-paired.baseline_tp
    paired["delta_fp_vs_F1"]=paired.fp-paired.baseline_fp
    paired.to_csv(out/"multiview_paired_deltas.csv",index=False)
    summary=paired.groupby(["fold","variant","views","n_features"],as_index=False).agg(
        mean_ap=("ap","mean"), sd_ap=("ap","std"),
        mean_auc=("roc_auc","mean"),mean_delta_ap=("delta_ap_vs_F1","mean"),
        n_seeds_positive_delta=("delta_ap_vs_F1",lambda s:int((s>0).sum())),
        mean_delta_tp=("delta_tp_vs_F1","mean"),
        mean_delta_fp=("delta_fp_vs_F1","mean"),
        mean_fit_seconds=("fit_predict_seconds","mean"))
    summary.to_csv(out/"multiview_summary.csv",index=False)
    btop=df_top[(df_top.variant=="F1_V1_transaction")][["fold","seed","top_fraction","illicit_known_hits","unknown_reviewed"]].rename(
        columns={"illicit_known_hits":"baseline_illicit_hits","unknown_reviewed":"baseline_unknown"})
    dtop=df_top.merge(btop,on=["fold","seed","top_fraction"],validate="many_to_one")
    dtop["delta_illicit_hits_vs_F1"]=dtop.illicit_known_hits-dtop.baseline_illicit_hits
    dtop["delta_unknown_vs_F1"]=dtop.unknown_reviewed-dtop.baseline_unknown
    dtop.to_csv(out/"multiview_topk_paired_deltas.csv",index=False)
    summary_top=dtop.groupby(["fold","variant","top_fraction"],as_index=False).agg(
        mean_illicit_hits=("illicit_known_hits","mean"),
        mean_delta_illicit_hits=("delta_illicit_hits_vs_F1","mean"),
        mean_delta_unknown=("delta_unknown_vs_F1","mean"),
        seeds_with_more_illicit_hits=("delta_illicit_hits_vs_F1",lambda x:int((x>0).sum())))
    summary_top.to_csv(out/"multiview_topk_summary.csv",index=False)

    checks=[]
    if not (smoke or self_test):
        for (fold, variant), expected in EXPECTED_19B.items():
            s=dfm[(dfm.fold==fold)&(dfm.seed==42)&(dfm.variant==variant)]
            if len(s)!=1:
                raise ValueError(f"Missing reproducibility check: {fold}/{variant}")
            observed=float(s.iloc[0].ap)
            checks.append({"fold":fold,"variant":variant,"seed":42,
                           "expected_phase1_9b_ap":expected,"observed_ap":observed,
                           "absolute_ap_diff":abs(observed-expected),
                           "within_0_002":abs(observed-expected)<0.002})
        if not all(item["within_0_002"] for item in checks):
            raise RuntimeError("F1/F4 do not reproduce Phase1.9B within 0.002. Check the inputs and XGB version.")
    pd.DataFrame(checks,columns=["fold","variant","seed","expected_phase1_9b_ap",
        "observed_ap","absolute_ap_diff","within_0_002"]).to_csv(out/"multiview_reproduction_check.csv",index=False)
    manifest={"phase":"1.13","name":"Three-view early-fusion development-only analysis",
        "status":"post-final-test supplemental development-only; not independent final confirmation",
        "final_time_steps_accessed":False,"views":{
          "V1":"Original transaction 165 (93 local + 72 aggregated)",
          "V2":"Degree4 log1p plus inbound and outbound 93-dim 1-hop local means",
          "V3":list(V3_NAMES)},
        "ablation_variants":{k:list(v) for k,v in VIEW_SPECS.items()},
        "n_features_by_view":{"V1":165,"V2":190,"V3":len(V3_NAMES)},
        "seeds":list(seeds),"folds":FOLDS,
        "unknown_handling":"Unknown contributes to TRAIN-only label-blind unsupervised fitting and snapshot graph aggregation. Unknown excluded from supervised loss and binary metrics.",
        "unsupervised_preprocessing":"YeoJohnson -> PCA30 whitened, all training-window nodes; IF/PCA-residual/KMeans trained only on window, never on validation; trained on SAME reference set for all F1-F7 comparisons",
        "validation_labels":"Evaluation only, never used in V3 fits; meta-learning weights are not fitted on validation",
        "fusion_type":"Early feature concatenation with identical frozen XGBoost hyperparameters, no label-fitted late fusion",
        "primary_metric":"Average precision among labeled validation nodes",
        "secondary_metrics":["ROC-AUC","confusion matrix at frozen 0.5","all-node Top1% and Top5% observed-label hits and unknown coverage"],
        "model_params":{**p19.XGB_PARAMS,"n_estimators":n_estimators},
        "self_test":bool(self_test),"smoke":bool(smoke)}
    (out/"multiview_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("\nPhase 1.13 complete:",out)
    print(summary[["fold","variant","n_features","mean_ap","mean_delta_ap","n_seeds_positive_delta"]].to_string(index=False))
    print("NOTE: Final time steps 35-49 not loaded. No newly tested model is eligible for fresh independent final-test claims.")
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true",help="Synthetic-data pipeline test; no Elliptic data read")
    parser.add_argument("--smoke",action="store_true",help="Small real-development-data functionality test, NOT evidence")
    parser.add_argument("--seeds",nargs="+",type=int,default=None,help="Seed list; default 42 52 62")
    args=parser.parse_args()
    run(smoke=args.smoke,self_test=args.self_test,seeds=args.seeds)


if __name__=="__main__":
    main()
