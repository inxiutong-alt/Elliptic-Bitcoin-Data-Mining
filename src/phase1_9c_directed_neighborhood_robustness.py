"""Phase 1.9C — directed one-hop robustness, matched-budget review, and cost.

Execute from the existing Elliptic_Data_Mining_PyCharm project root:
    python -m src.phase1_9c_directed_neighborhood_robustness

Depends on the original Phase 1.9B module and its canonical feature tables.
The five variants are identical except for their input feature blocks:
    A0_original_165                   165 features
    A1_original_degree4               169 features
    C1_degree4_inbound_1hop           262 features
    C2_degree4_outbound_1hop          262 features
    A3_original_directed_1hop        355 features

"Inbound-only" and "outbound-only" refer to 1-hop neighbor feature means:
both directional ablations retain the SAME four structural count features
(two 1-hop degrees and two 2-hop walk counts) to isolate the increment from
inbound versus outbound MEAN features. This avoids confounding the two
comparisons with different degree-feature sets.

Train/validation snapshots and data policy exactly match Phase 1.9B:
    fold1 train 1-16, val 17-24; fold2 train 1-24, val 25-34.
    The 35-49 final test period is not modeled, scored, or evaluated.
    Unknown nodes are included in graph aggregations and scored, but not
    treated as licit in supervised model training or labeled-only metrics.

All five variants share identical model settings per seed; no parameter
selection or threshold tuning is performed using validation labels.
All-node top-K reports only observed known-label hits; Unknown outcomes
cannot be counted as successful or unsuccessful detections.

CAUTION: Features use the complete within-time-step graph snapshot, which
is transductive and not a causal real-time deployment design. Source Elliptic
features appear standardized upstream; dataset-wide preprocessing cannot be
undone by this script.
"""

from pathlib import Path
import json
import math
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src import phase1_9b_neighborhood_predictive_validation as phase19b

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase1_9c"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 52, 62, 72, 82)
FRACTIONS = (0.01, 0.05, 0.10)

VIEWS = {
    "A0_original_165": ("original",),
    "A1_original_degree4": ("original", "degree4"),
    "C1_degree4_inbound_1hop": ("original", "degree4", "in1"),
    "C2_degree4_outbound_1hop": ("original", "degree4", "out1"),
    "A3_original_directed_1hop": ("original", "degree4", "in1", "out1"),
}

PAIRED_COMPARISONS = (
    ("A1_original_degree4", "A0_original_165", "degree4_vs_original"),
    ("C1_degree4_inbound_1hop", "A1_original_degree4", "inbound_increment_vs_degree4"),
    ("C2_degree4_outbound_1hop", "A1_original_degree4", "outbound_increment_vs_degree4"),
    ("A3_original_directed_1hop", "A1_original_degree4", "both_increment_vs_degree4"),
    ("C1_degree4_inbound_1hop", "C2_degree4_outbound_1hop", "inbound_vs_outbound"),
    ("A3_original_directed_1hop", "C1_degree4_inbound_1hop", "adding_outbound_to_inbound"),
    ("A3_original_directed_1hop", "C2_degree4_outbound_1hop", "adding_inbound_to_outbound"),
    ("A3_original_directed_1hop", "A0_original_165", "both_vs_original"),
)


def read_previous_ap():
    """Use the actual Phase 1.9B reference CSV rather than hardcoded metrics."""
    filename = ROOT / "outputs" / "phase1_9b" / "neighborhood_model_metrics_by_fold.csv"
    if not filename.is_file():
        raise FileNotFoundError(
            f"Missing Phase 1.9B reference {filename}. Keep its outputs folder."
        )
    ref = pd.read_csv(filename)
    required = {"fold", "variant", "ap", "n_features"}
    if not required.issubset(ref.columns):
        raise ValueError(f"Reference CSV missing {required - set(ref.columns)}")
    baseline_rows = ref[ref["variant"].isin([
        "A0_original_165", "A1_original_degree4", "A3_original_directed_1hop"
    ])].copy()
    if len(baseline_rows) != 6:
        raise ValueError("Phase 1.9B reference must include A0/A1/A3 for each fold.")
    if baseline_rows.duplicated(["fold", "variant"]).any():
        raise ValueError("Duplicate Phase 1.9B reference rows.")
    return baseline_rows.set_index(["fold", "variant"])


def make_inputs(df, arrays, names):
    known = df["class"].isin(["1", "2"]).to_numpy()
    metadata = {}
    for fold, ranges in phase19b.FOLDS.items():
        tr_lo, tr_hi = ranges["train"]
        va_lo, va_hi = ranges["validation"]
        tr = np.flatnonzero(df["time_step"].between(tr_lo, tr_hi).to_numpy() & known)
        val = np.flatnonzero(df["time_step"].between(va_lo, va_hi).to_numpy())
        meta = df.iloc[val][["node_idx", "time_step", "class"]].reset_index(drop=True)
        val_known = meta["class"].isin(["1", "2"]).to_numpy()
        y_train = (df.iloc[tr]["class"] == "1").astype(np.int8).to_numpy()
        y_validation = (meta.loc[val_known, "class"] == "1").astype(np.int8).to_numpy()
        if len(np.unique(y_train)) != 2 or len(np.unique(y_validation)) != 2:
            raise ValueError(f"Missing known class for {fold}")
        metadata[fold] = {
            "train_idx": tr,
            "val_idx": val,
            "val_meta": meta,
            "val_known_mask": val_known,
            "y_train": y_train,
            "y_val_known": y_validation,
            "n_pos_train": int(y_train.sum()),
            "n_neg_train": int((y_train == 0).sum()),
        }
    # All five views use only existing Phase 1.9B feature blocks.
    for view, blocks in VIEWS.items():
        colnames = [f for block in blocks for f in names[block]]
        if len(colnames) != len(set(colnames)):
            raise ValueError(f"Duplicate feature names in {view}")
        expected = {"A0_original_165":165, "A1_original_degree4":169,
                    "C1_degree4_inbound_1hop":262, "C2_degree4_outbound_1hop":262,
                    "A3_original_directed_1hop":355}[view]
        if len(colnames) != expected:
            raise ValueError(f"Unexpected feature count in {view}: {len(colnames)}")
    return metadata


def topk_full(classes, score, fraction):
    k = max(1, int(math.ceil(len(score) * fraction)))
    order = np.argsort(-score, kind="stable")
    selected = np.asarray(classes)[order[:k]]
    return {
        "k": k,
        "known_illicit_hits": int((selected == "1").sum()),
        "known_licit_hits": int((selected == "2").sum()),
        "unknown_count": int((selected == "unknown").sum()),
        "unknown_fraction": float((selected == "unknown").mean()),
        "boundary_tie": bool(k < len(score) and score[order[k-1]] == score[order[k]]),
    }


def topk_known(y, score, fraction):
    k = max(1, int(math.ceil(len(score) * fraction)))
    order = np.argsort(-score, kind="stable")
    selected_y = y[order[:k]]
    hits = int(selected_y.sum())
    return {
        "k": k,
        "known_illicit_hits": hits,
        "precision_among_known_reviewed": float(hits/k),
        "recall_among_all_known_illicit": float(hits / y.sum()),
        "boundary_tie": bool(k < len(score) and score[order[k-1]] == score[order[k]]),
    }


def analyze_one_fold(fold, info, arrays, names, reference):
    val_meta = info["val_meta"]
    known_mask = info["val_known_mask"]
    y_val = info["y_val_known"]
    y_train = info["y_train"]
    tr = info["train_idx"]
    val = info["val_idx"]
    classes = val_meta["class"].to_numpy()
    time_steps = val_meta["time_step"].to_numpy()
    ratio = info["n_neg_train"] / info["n_pos_train"]

    print(f"\n{fold}: train labeled={len(tr):,}, validation all={len(val):,}, "
          f"validation labeled={len(y_val):,}, train illicit={info['n_pos_train']:,}")

    metric_rows = []
    time_rows = []
    topk_rows = []
    importance_rows = []
    cost_rows = []
    score_frames = []
    metrics_lookup = {}
    topk_lookup = {}
    threshold_lookup = {}
    reproduction_rows = []

    for variant, blocks in VIEWS.items():
        matrix_start = time.perf_counter()
        columns = [col for block in blocks for col in names[block]]
        Xtrain = np.concatenate([arrays[b][tr] for b in blocks], axis=1)
        Xval = np.concatenate([arrays[b][val] for b in blocks], axis=1)
        assembly_seconds = float(time.perf_counter() - matrix_start)
        if Xtrain.dtype != np.float32 or Xval.dtype != np.float32:
            raise AssertionError("Expected float32 features")
        if not np.isfinite(Xtrain).all() or not np.isfinite(Xval).all():
            raise ValueError(f"Non-finite features in {variant}")

        train_val_matrix_mb = float((Xtrain.nbytes + Xval.nbytes)/1_000_000)
        model_times = []
        print(f"  {variant}: {len(columns)} features; matrix={train_val_matrix_mb:.1f} MB")

        for seed in SEEDS:
            params = dict(phase19b.XGB_PARAMS)
            params["random_state"] = int(seed)
            model = XGBClassifier(
                **params, scale_pos_weight=ratio
            )
            fit_start = time.perf_counter()
            model.fit(Xtrain, y_train)
            scores = model.predict_proba(Xval)[:, 1].astype(np.float32)
            fit_seconds = float(time.perf_counter() - fit_start)
            model_times.append(fit_seconds)
            m = phase19b.metrics_for_labeled(y_val, scores[known_mask])
            metrics_lookup[(variant, seed)] = m
            threshold_lookup[(variant, seed)] = (scores[known_mask] >= 0.5)

            metric_rows.append({
                "fold": fold, "seed": seed, "variant": variant,
                "n_features": len(columns),
                "n_train_labeled": len(y_train),
                "n_validation_all": len(val),
                "n_validation_labeled": len(y_val),
                "n_validation_unknown": int((~known_mask).sum()),
                "train_illicit_prevalence_known": float(y_train.mean()),
                "validation_illicit_prevalence_known": float(y_val.mean()),
                "assembly_seconds_shared_among_seeds": assembly_seconds,
                "fit_predict_seconds": fit_seconds,
                "matrix_train_plus_validation_mb": train_val_matrix_mb,
                **m,
            })

            if seed == 42 and (fold, variant) in reference.index:
                expected = float(reference.loc[(fold, variant), "ap"])
                abs_delta = abs(m["ap"] - expected)
                reproduction_rows.append({
                    "fold": fold, "variant": variant, "seed": 42,
                    "phase1_9b_reference_ap": expected,
                    "phase1_9c_reproduced_ap": m["ap"],
                    "absolute_ap_difference": abs_delta,
                    "within_1e_3_tolerance": bool(abs_delta <= 1e-3),
                })
                if abs_delta > 1e-3:
                    warnings.warn(
                        f"{fold} {variant} seed42 AP differs from Phase 1.9B: "
                        f"{m['ap']:.6f} vs {expected:.6f}; check environment and inputs"
                    )

            validation_start, validation_end = phase19b.FOLDS[fold]["validation"]
            for ts in range(validation_start, validation_end + 1):
                which = known_mask & (time_steps == ts)
                if not which.any():
                    continue
                yt = (classes[which] == "1").astype(np.int8)
                if len(np.unique(yt)) != 2:
                    continue
                time_rows.append({
                    "fold": fold, "seed": seed, "variant": variant,
                    "time_step": int(ts), "n_known": int(len(yt)),
                    "n_illicit_known": int(yt.sum()),
                    "ap": float(average_precision_score(yt, scores[which])),
                    "roc_auc": float(roc_auc_score(yt, scores[which])),
                })

            for fraction in FRACTIONS:
                all_stats = topk_full(classes, scores, fraction)
                known_stats = topk_known(y_val, scores[known_mask], fraction)
                topk_lookup[(variant, seed, "all", fraction)] = all_stats
                topk_lookup[(variant, seed, "known", fraction)] = known_stats
                topk_rows.append({
                    "fold": fold, "seed": seed, "variant": variant,
                    "population": "all_scored_nodes", "fraction": fraction,
                    **all_stats,
                    "precision_among_known_reviewed": np.nan,
                    "recall_among_all_known_illicit": np.nan,
                })
                topk_rows.append({
                    "fold": fold, "seed": seed, "variant": variant,
                    "population": "known_labels_only", "fraction": fraction,
                    **known_stats,
                    "known_licit_hits": int(known_stats["k"]-known_stats["known_illicit_hits"]),
                    "unknown_count": 0, "unknown_fraction": 0.0,
                })

            gains = model.feature_importances_
            if len(gains) != len(columns):
                raise ValueError("Bad model importance dimension")
            start = 0
            for block in blocks:
                width = len(names[block])
                values = gains[start:start+width]
                importance_rows.append({
                    "fold": fold, "seed": seed, "variant": variant,
                    "block": block, "n_block_features": width,
                    "normalized_gain_sum": float(np.sum(values)),
                    "n_nonzero_importance_features": int(np.count_nonzero(values)),
                })
                start += width

            sc = val_meta.copy()
            sc["fold"] = fold
            sc["variant"] = variant
            sc["seed"] = seed
            sc["score"] = scores
            score_frames.append(sc)
            print(f"     seed={seed:2d} AP={m['ap']:.6f} "
                  f"ROC-AUC={m['roc_auc']:.4f} fit={fit_seconds:.2f}s")
            del model

        cost_rows.append({
            "fold": fold, "variant": variant,
            "n_features": len(columns),
            "feature_assembly_seconds": assembly_seconds,
            "matrix_train_plus_validation_mb": train_val_matrix_mb,
            "mean_fit_predict_seconds_across_seeds": float(np.mean(model_times)),
            "sd_fit_predict_seconds_across_seeds": float(np.std(model_times, ddof=1)),
            "minimum_fit_predict_seconds": float(np.min(model_times)),
            "maximum_fit_predict_seconds": float(np.max(model_times)),
            "n_model_fits": len(SEEDS),
        })
        del Xtrain, Xval

    # All comparisons are strictly paired: same fold, seed, validation nodes.
    delta_rows = []
    recovery_rows = []
    topk_delta_rows = []
    for variant, control, comparison_name in PAIRED_COMPARISONS:
        for seed in SEEDS:
            new_m = metrics_lookup[(variant, seed)]
            old_m = metrics_lookup[(control, seed)]
            delta_rows.append({
                "fold": fold, "seed": seed,
                "comparison": comparison_name,
                "candidate": variant, "control": control,
                "delta_ap": float(new_m["ap"] - old_m["ap"]),
                "delta_roc_auc": float(new_m["roc_auc"] - old_m["roc_auc"]),
                "delta_macro_f1_0_5": float(new_m["macro_f1_0_5"] - old_m["macro_f1_0_5"]),
                "delta_recall_0_5": float(new_m["recall_0_5"] - old_m["recall_0_5"]),
            })

            for fraction in FRACTIONS:
                for population in ("all", "known"):
                    a = topk_lookup[(variant, seed, population, fraction)]
                    b = topk_lookup[(control, seed, population, fraction)]
                    if a["k"] != b["k"]:
                        raise AssertionError("Mismatched review budget")
                    topk_delta_rows.append({
                        "fold": fold, "seed": seed,
                        "comparison": comparison_name, "candidate": variant,
                        "control": control,
                        "population": (
                            "all_scored_nodes" if population == "all"
                            else "known_labels_only"
                        ),
                        "fraction": fraction,
                        "matched_budget_k": a["k"],
                        "candidate_known_illicit_hits": a["known_illicit_hits"],
                        "control_known_illicit_hits": b["known_illicit_hits"],
                        "delta_known_illicit_hits": (
                            a["known_illicit_hits"]-b["known_illicit_hits"]
                        ),
                        "delta_known_licit_hits": (
                            a["known_licit_hits"]-b["known_licit_hits"]
                            if population == "all" else -(
                                a["known_illicit_hits"]-b["known_illicit_hits"]
                            )
                        ),
                        "delta_unknown_count": (
                            a["unknown_count"]-b["unknown_count"]
                            if population == "all" else 0
                        ),
                        "either_boundary_tie": bool(a["boundary_tie"] or b["boundary_tie"]),
                    })

            # Fixed 0.5 operating point is descriptive; it is not tuned.
            base_pred = threshold_lookup[(control, seed)]
            new_pred = threshold_lookup[(variant, seed)]
            pos = y_val == 1
            recovered = int((pos & ~base_pred & new_pred).sum())
            lost = int((pos & base_pred & ~new_pred).sum())
            recovery_rows.append({
                "fold": fold, "seed": seed, "comparison": comparison_name,
                "candidate": variant, "control": control,
                "control_false_negatives_0_5": int((pos & ~base_pred).sum()),
                "candidate_false_negatives_0_5": int((pos & ~new_pred).sum()),
                "recovered_illicit_0_5": recovered,
                "newly_missed_illicit_0_5": lost,
                "net_reduction_false_negatives_0_5": recovered-lost,
            })

    return {
        "metrics": metric_rows,
        "time": time_rows,
        "topk": topk_rows,
        "importance": importance_rows,
        "cost": cost_rows,
        "delta": delta_rows,
        "topk_delta": topk_delta_rows,
        "recovery": recovery_rows,
        "scores": score_frames,
        "reproduction": reproduction_rows,
    }


def safe_summary(rows, group, measures):
    """Summarize repeated seeds; do not treat overlapping folds as iid data."""
    df = pd.DataFrame(rows)
    grouped = df.groupby(group, dropna=False, sort=True)
    agg = {}
    for metric in measures:
        agg[f"{metric}_mean"] = (metric, "mean")
        agg[f"{metric}_sd"] = (metric, "std")
        agg[f"{metric}_min"] = (metric, "min")
        agg[f"{metric}_max"] = (metric, "max")
    out = grouped.agg(**agg).reset_index()
    return out


def main():
    started = time.perf_counter()
    print("Phase 1.9C: direction-specific 1-hop ablation and 5-seed robustness")
    print("Loading canonical development features via Phase 1.9B...")
    df, graph_cols = phase19b.load_data()
    arrays, names = phase19b.build_view_arrays(df, graph_cols)
    reference = read_previous_ap()
    fold_input = make_inputs(df, arrays, names)

    print("Seeds:", SEEDS)
    print("Direction-only ablations retain all four degree/walk-count features.")

    sections = ["metrics", "time", "topk", "importance", "cost", "delta",
                "topk_delta", "recovery", "scores", "reproduction"]
    collected = {name: [] for name in sections}
    for fold in phase19b.FOLDS:
        result = analyze_one_fold(fold, fold_input[fold], arrays, names, reference)
        for name in sections:
            collected[name].extend(result[name])

    metrics = pd.DataFrame(collected["metrics"])
    times = pd.DataFrame(collected["time"])
    topk = pd.DataFrame(collected["topk"])
    gains = pd.DataFrame(collected["importance"])
    cost = pd.DataFrame(collected["cost"])
    deltas = pd.DataFrame(collected["delta"])
    topk_delta = pd.DataFrame(collected["topk_delta"])
    recovery = pd.DataFrame(collected["recovery"])
    reproduction = pd.DataFrame(collected["reproduction"])

    # Reference fit must reproduce before interpreting small AP deltas.
    if not reproduction["within_1e_3_tolerance"].all():
        warnings.warn(
            "At least one seed-42 A0/A1/A3 fit differs >0.001 AP from Phase 1.9B. "
            "Do not interpret small differences without investigating."
        )

    metric_summary = safe_summary(
        collected["metrics"], ["fold", "variant"],
        ["ap", "roc_auc", "macro_f1_0_5", "recall_0_5", "fit_predict_seconds"],
    )
    delta_summary = safe_summary(
        collected["delta"], ["fold", "comparison", "candidate", "control"],
        ["delta_ap", "delta_roc_auc", "delta_recall_0_5"],
    )
    delta_summary["n_seeds_with_positive_delta_ap"] = (
        deltas.groupby(["fold", "comparison", "candidate", "control"])["delta_ap"]
        .apply(lambda s: int((s > 0).sum())).to_numpy()
    )

    topk_delta_summary = safe_summary(
        collected["topk_delta"],
        ["fold", "comparison", "candidate", "control", "population", "fraction"],
        ["delta_known_illicit_hits", "delta_known_licit_hits", "delta_unknown_count"],
    )
    topk_delta_summary["n_seeds_positive_known_illicit_hit_delta"] = (
        topk_delta.groupby(
            ["fold", "comparison", "candidate", "control", "population", "fraction"]
        )["delta_known_illicit_hits"].apply(lambda s: int((s > 0).sum())).to_numpy()
    )
    recovery_summary = safe_summary(
        collected["recovery"], ["fold", "comparison", "candidate", "control"],
        ["net_reduction_false_negatives_0_5", "recovered_illicit_0_5",
         "newly_missed_illicit_0_5"],
    )

    # Decision audit: descriptive criteria set before seeing Phase 1.9C results.
    # The goal is to flag fragile gains, not to claim statistical significance.
    decision_rows = []
    for fold in phase19b.FOLDS:
        for comparison in ("both_vs_original", "both_increment_vs_degree4"):
            dd = deltas[(deltas["fold"] == fold) &
                        (deltas["comparison"] == comparison)]
            kk = topk_delta[
                (topk_delta["fold"] == fold) &
                (topk_delta["comparison"] == comparison) &
                (topk_delta["population"] == "all_scored_nodes") &
                (topk_delta["fraction"] == 0.01)
            ]
            if len(dd) != len(SEEDS) or len(kk) != len(SEEDS):
                raise ValueError("Incomplete seed coverage in decision audit")
            n_ap_positive = int((dd["delta_ap"] > 0).sum())
            n_top1_nonnegative = int((kk["delta_known_illicit_hits"] >= 0).sum())
            decision_rows.append({
                "fold": fold, "comparison": comparison,
                "mean_delta_ap": float(dd["delta_ap"].mean()),
                "minimum_delta_ap": float(dd["delta_ap"].min()),
                "seeds_positive_delta_ap": n_ap_positive,
                "mean_delta_known_illicit_hits_at_allnode_top1pct": float(
                    kk["delta_known_illicit_hits"].mean()
                ),
                "seeds_nonnegative_allnode_top1pct_hits": n_top1_nonnegative,
                "meets_descriptive_consistency_screen": bool(
                    n_ap_positive >= 4 and n_top1_nonnegative >= 4
                ),
            })
    decision_df = pd.DataFrame(decision_rows)

    # Per-time-step comparison at identical fold and seed.
    time_deltas = []
    for candidate, control, comparison in PAIRED_COMPARISONS:
        a = times[times["variant"] == candidate].copy()
        b = times[times["variant"] == control][
            ["fold", "seed", "time_step", "ap", "roc_auc"]
        ]
        joined = a.merge(
            b, on=["fold", "seed", "time_step"], how="inner",
            suffixes=("_candidate", "_control"), validate="one_to_one",
        )
        for row in joined.itertuples(index=False):
            time_deltas.append({
                "fold": row.fold, "seed": row.seed,
                "time_step": row.time_step, "comparison": comparison,
                "candidate": candidate, "control": control,
                "ap_candidate": row.ap_candidate,
                "ap_control": row.ap_control,
                "delta_ap": row.ap_candidate - row.ap_control,
            })
    time_deltas = pd.DataFrame(time_deltas)
    time_summary = safe_summary(
        time_deltas.to_dict("records"),
        ["fold", "time_step", "comparison", "candidate", "control"],
        ["delta_ap"],
    )
    time_summary["n_seeds_positive_delta"] = (
        time_deltas.groupby(["fold", "time_step", "comparison", "candidate", "control"])
        ["delta_ap"].apply(lambda s: int((s > 0).sum())).to_numpy()
    )

    metrics.to_csv(OUT / "model_metrics_by_fold_seed.csv", index=False)
    metric_summary.to_csv(OUT / "model_metrics_seed_summary.csv", index=False)
    deltas.to_csv(OUT / "paired_deltas_by_fold_seed.csv", index=False)
    delta_summary.to_csv(OUT / "paired_deltas_seed_summary.csv", index=False)
    topk.to_csv(OUT / "matched_budget_topk_by_fold_seed.csv", index=False)
    topk_delta.to_csv(OUT / "matched_budget_topk_paired_deltas.csv", index=False)
    topk_delta_summary.to_csv(OUT / "matched_budget_topk_delta_summary.csv", index=False)
    recovery.to_csv(OUT / "threshold_false_negative_recovery_by_seed.csv", index=False)
    recovery_summary.to_csv(OUT / "threshold_false_negative_recovery_summary.csv", index=False)
    times.to_csv(OUT / "model_metrics_by_time_step_seed.csv", index=False)
    time_deltas.to_csv(OUT / "paired_deltas_by_time_step_seed.csv", index=False)
    time_summary.to_csv(OUT / "paired_deltas_by_time_step_summary.csv", index=False)
    gains.to_csv(OUT / "feature_block_gain_by_seed.csv", index=False)
    cost.to_csv(OUT / "feature_cost_by_fold.csv", index=False)
    reproduction.to_csv(OUT / "phase1_9b_reproduction_check.csv", index=False)
    decision_df.to_csv(OUT / "candidate_decision_audit.csv", index=False)

    if collected["scores"]:
        pd.concat(collected["scores"], ignore_index=True).to_csv(
            OUT / "validation_scores_all_nodes_by_seed.csv.gz",
            index=False, compression="gzip",
        )

    # Additional cost context: the supplied Phase 1.9A builder generated
    # all 376 features in one combined pass (cannot apportion to variants).
    precompute_path = ROOT / "outputs" / "phase1_9a" / "neighborhood_manifest.json"
    phase19a_precompute = None
    if precompute_path.is_file():
        manifest_a = json.loads(precompute_path.read_text(encoding="utf-8"))
        phase19a_precompute = manifest_a.get("runtime_seconds")

    manifest = {
        "phase": "1.9C",
        "models": "XGBoost with Phase 1.9B fixed hyperparameters",
        "model_seed_list": list(SEEDS),
        "n_model_fits": len(SEEDS) * len(VIEWS) * len(phase19b.FOLDS),
        "folds": phase19b.FOLDS,
        "development_steps_only": [1,34],
        "test_35_49_models_scored_evaluated": False,
        "unknown_treated_as_negative_label": False,
        "all_node_topk_fractions": list(FRACTIONS),
        "views": {k:list(v) for k,v in VIEWS.items()},
        "directional_ablation_note": (
            "C1 and C2 share degree4, including both in/out 1-hop degree "
            "and 2-hop walk counts; only the 93 directional neighbor MEAN "
            "features are ablated. They are not pure inbound-only or pure "
            "outbound-only topology models."
        ),
        "phase19a_full_376_feature_precompute_seconds_if_available": phase19a_precompute,
        "cost_note": (
            "Precompute runtime belongs to Phase 1.9A's joint 376-feature "
            "builder and cannot be allocated to a particular C1/C2/A3 view. "
            "The measured matrix assembly and model fit/predict times are "
            "reported separately. Timing is machine/run-dependent."
        ),
        "descriptive_consistency_screen": (
            "For each fold and comparison, require >=4/5 positive paired AP "
            "deltas and >=4/5 nonnegative observed known-Illicit Top-1%-all-node "
            "hit deltas; passing is NOT a significance test or final model freeze."
        ),
        "primary_metric": "AP among known validation labels",
        "secondary_metrics": "paired deltas, ROC-AUC, matched-budget observed illicit hits",
        "important_caveats": [
            "5 randomized seeds probe algorithmic sensitivity, not 5 independent datasets.",
            "Two expanding train folds are overlapping, and validation periods differ.",
            "Full within-time-step topology makes this a transductive snapshot evaluation.",
            "Labels are missing for most validation nodes; all-node hit counts are lower-bound observations, not true precision/recall.",
            "Original Elliptic features were standardized upstream; release-wide leakage cannot be undone.",
            "No validation-selected hyperparameter or threshold is fitted in this run.",
        ],
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    (OUT / "phase1_9c_run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\nSummary: paired A3 vs A0 AP gains by fold (mean ± SD across seeds):")
    sub = delta_summary[delta_summary["comparison"] == "both_vs_original"]
    print(sub[["fold", "delta_ap_mean", "delta_ap_sd", "delta_ap_min", "delta_ap_max",
               "n_seeds_with_positive_delta_ap"]].to_string(index=False))
    print("\nDirection comparison (inbound vs outbound; AP delta):")
    sub = delta_summary[delta_summary["comparison"] == "inbound_vs_outbound"]
    print(sub[["fold", "delta_ap_mean", "delta_ap_sd",
               "n_seeds_with_positive_delta_ap"]].to_string(index=False))
    print(f"\nSaved: {OUT}")
    print("Final test time steps 35-49 were not scored or evaluated.")


if __name__ == "__main__":
    main()
