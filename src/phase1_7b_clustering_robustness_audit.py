"""
Phase 1.7B — Clustering Robustness & Temporal Stability Audit.

Run from the project root:
    python -m src.phase1_7b_clustering_robustness_audit

This script reuses Phase 1.7's exact data loading, Yeo-Johnson/PCA setup,
sampling conventions, and sample-based K-Medoids implementation.

Scope:
- Development time steps 1-34 only.
- Fold 1: train 1-16, validation 17-24.
- Fold 2: train 1-24, validation 25-34.
- Unknown nodes participate in all unsupervised fits.
- Labels are used only for post-hoc descriptive evaluation.
- Final test time steps 35-49 are never loaded.

Outputs are written to outputs/phase1_7b/ and do not overwrite Phase 1.7.
"""

from pathlib import Path
import gc
import json
import time
import warnings

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import PowerTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    pairwise_distances,
)

from src import phase1_7_unsupervised_pattern_discovery as phase17


PROJECT_ROOT = phase17.PROJECT_ROOT
OUT_DIR = PROJECT_ROOT / "outputs" / "phase1_7b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PHASE17_DIR = PROJECT_ROOT / "outputs" / "phase1_7"
CANDIDATE_FILE = PHASE17_DIR / "clustering_candidate_metrics.csv"
ORIGINAL_ASSIGNMENTS_FILE = PHASE17_DIR / "cluster_assignments_by_fold.csv.gz"

# Each fold includes its original Phase 1.7 seed plus four additional seeds.
N_SEEDS = 5
SEED_OFFSETS = [0, 101, 202, 303, 404]

# DBSCAN epsilon sensitivity is assessed around the original selected epsilon.
DBSCAN_EPS_MULTIPLIERS = [0.80, 0.90, 1.00, 1.10, 1.20]

# Elliptic feature groups as defined in Phase 1.6C.
LOCAL_FEATURES = [f"f_{i:03d}" for i in range(1, 94)]
AGG_FEATURES = [f"f_{i:03d}" for i in range(94, 166)]
FEATURE_GROUPS = {
    **{f: "local_93" for f in LOCAL_FEATURES},
    **{f: "aggregated_72" for f in AGG_FEATURES},
}


def load_selected_configs():
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Missing {CANDIDATE_FILE}. Run Phase 1.7 first."
        )

    candidates = pd.read_csv(CANDIDATE_FILE)
    selected = candidates[
        candidates["is_selected_by_silhouette"].astype(str).str.lower().isin(
            ["true", "1"]
        )
    ].copy()

    configs = {}
    for fold in ["fold1", "fold2"]:
        configs[fold] = {}
        for algorithm in [
            "KMeans",
            "KMedoids_sampled",
            "Agglomerative_Ward",
            "DBSCAN",
        ]:
            rows = selected[
                (selected["fold"] == fold)
                & (selected["algorithm"] == algorithm)
            ]
            if len(rows) != 1:
                raise ValueError(
                    f"Expected exactly one selected Phase 1.7 config for "
                    f"{fold}/{algorithm}; found {len(rows)}."
                )
            configs[fold][algorithm] = json.loads(rows.iloc[0]["config"])

    return configs


def prepare_fold(metadata_all, X_all, fold_name, fold_cfg):
    train_lo, train_hi = fold_cfg["train"]
    val_lo, val_hi = fold_cfg["validation"]

    train_mask = metadata_all["time_step"].between(
        train_lo, train_hi
    ).to_numpy()
    val_mask = metadata_all["time_step"].between(
        val_lo, val_hi
    ).to_numpy()

    train_meta = metadata_all.loc[train_mask].reset_index(drop=True)
    val_meta = metadata_all.loc[val_mask].reset_index(drop=True)
    X_train = X_all[train_mask].astype(np.float64, copy=False)
    X_val = X_all[val_mask].astype(np.float64, copy=False)

    # Exactly the Phase 1.7 preprocessing protocol: fit on training only.
    yj = PowerTransformer(method="yeo-johnson", standardize=True)
    X_train_yj = yj.fit_transform(X_train)
    X_val_yj = yj.transform(X_val)

    pca = PCA(n_components=0.99, svd_solver="full")
    Z_train = pca.fit_transform(X_train_yj)
    Z_val = pca.transform(X_val_yj)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(
        np.searchsorted(cumulative, phase17.PCA_CLUSTER_VARIANCE_TARGET) + 1
    )

    result = {
        "train_meta": train_meta,
        "val_meta": val_meta,
        "X_train_original": X_train,
        "X_val_original": X_val,
        "Z_train_95": Z_train[:, :n95],
        "Z_val_95": Z_val[:, :n95],
        "pca_components_95": n95,
        "pca_variance_95": float(cumulative[n95 - 1]),
        "pca_components_99": int(pca.n_components_),
        "pca_variance_99": float(cumulative[-1]),
    }
    return result


def nearest_medoid_assign(X, medoid_vectors, cluster_ids):
    nearest = pairwise_distances(
        X, medoid_vectors, metric="euclidean", n_jobs=-1
    ).argmin(axis=1)
    return np.asarray(cluster_ids, dtype=np.int64)[nearest]


def fit_dbscan_and_assign(
    Z_train_95, Z_val_95, seed, eps, return_details=False
):
    n_components = min(phase17.DBSCAN_PCS, Z_train_95.shape[1])
    X_train_db = Z_train_95[:, :n_components]
    X_val_db = Z_val_95[:, :n_components]

    sample_idx = phase17.sample_indices(
        len(X_train_db), phase17.DBSCAN_SAMPLE_SIZE, seed + 40
    )
    X_sample = X_train_db[sample_idx]

    model = DBSCAN(
        eps=float(eps),
        min_samples=phase17.DBSCAN_MIN_SAMPLES,
        metric="euclidean",
        n_jobs=-1,
    )
    sample_labels = model.fit_predict(X_sample)

    core_idx = model.core_sample_indices_
    core_vectors = X_sample[core_idx]
    core_labels = sample_labels[core_idx].astype(np.int64)

    if len(core_vectors) == 0:
        train_labels = np.full(len(X_train_db), -1, dtype=np.int64)
        val_labels = np.full(len(X_val_db), -1, dtype=np.int64)
    else:
        core_nn = NearestNeighbors(
            n_neighbors=1, metric="euclidean", n_jobs=-1
        ).fit(core_vectors)

        train_dist, train_idx = core_nn.kneighbors(X_train_db)
        val_dist, val_idx = core_nn.kneighbors(X_val_db)

        train_labels = core_labels[train_idx.ravel()].copy()
        val_labels = core_labels[val_idx.ravel()].copy()
        train_labels[train_dist.ravel() > eps] = -1
        val_labels[val_dist.ravel() > eps] = -1

    details = {
        "sample_size": int(len(X_sample)),
        "n_core_points": int(len(core_vectors)),
        "sample_n_clusters": int(len(set(sample_labels.tolist()) - {-1})),
        "sample_noise_fraction": float((sample_labels == -1).mean()),
        "train_noise_fraction": float((train_labels == -1).mean()),
        "validation_noise_fraction": float((val_labels == -1).mean()),
        "eps": float(eps),
        "n_components": int(n_components),
    }
    if return_details:
        return train_labels, val_labels, details
    return train_labels, val_labels


def fit_one_algorithm(
    algorithm, Z_train, Z_val, seed, selected_config
):
    """Fit one fixed Phase 1.7-selected configuration for one seed."""
    if algorithm == "KMeans":
        k = int(selected_config["k"])
        sample_idx = phase17.sample_indices(
            len(Z_train), phase17.KMEANS_SAMPLE_SIZE, seed + 10
        )
        model = KMeans(
            n_clusters=k,
            n_init=phase17.KMEANS_N_INIT,
            max_iter=300,
            random_state=seed + k,
            algorithm="lloyd",
        )
        model.fit(Z_train[sample_idx])
        train_labels = model.predict(Z_train)
        val_labels = model.predict(Z_val)
        details = {
            "fit_sample_size": int(len(sample_idx)),
            "n_clusters_fit": int(k),
        }

    elif algorithm == "KMedoids_sampled":
        k = int(selected_config["k"])
        sample_idx = phase17.sample_indices(
            len(Z_train), phase17.KMEDOIDS_SAMPLE_SIZE, seed + 20
        )
        X_sample = Z_train[sample_idx]
        medoid_pos, sample_labels, cost = phase17.fit_kmedoids_alternating(
            X_sample, k, seed + k
        )
        medoids = X_sample[medoid_pos]
        cluster_ids = np.arange(k, dtype=np.int64)
        train_labels = nearest_medoid_assign(
            Z_train, medoids, cluster_ids
        )
        val_labels = nearest_medoid_assign(
            Z_val, medoids, cluster_ids
        )
        details = {
            "fit_sample_size": int(len(sample_idx)),
            "n_clusters_fit": int(k),
            "objective_cost": float(cost),
        }

    elif algorithm == "Agglomerative_Ward":
        k = int(selected_config["k"])
        sample_idx = phase17.sample_indices(
            len(Z_train), phase17.AGGLOMERATIVE_SAMPLE_SIZE, seed + 30
        )
        X_sample = Z_train[sample_idx]
        model = AgglomerativeClustering(
            n_clusters=k,
            metric="euclidean",
            linkage=phase17.AGGLOMERATIVE_LINKAGE,
        )
        sample_labels = model.fit_predict(X_sample)
        medoid_pos, cluster_ids = phase17.cluster_medoids_from_labels(
            X_sample, sample_labels
        )
        medoids = X_sample[medoid_pos]
        train_labels = nearest_medoid_assign(
            Z_train, medoids, cluster_ids
        )
        val_labels = nearest_medoid_assign(
            Z_val, medoids, cluster_ids
        )
        details = {
            "fit_sample_size": int(len(sample_idx)),
            "n_clusters_fit": int(k),
        }

    elif algorithm == "DBSCAN":
        eps = float(selected_config["eps"])
        train_labels, val_labels, details = fit_dbscan_and_assign(
            Z_train, Z_val, seed, eps, return_details=True
        )

    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return train_labels, val_labels, details


def pairwise_seed_stability(seed_predictions, fold_name, algorithm):
    rows = []
    seeds = sorted(seed_predictions)
    for i, seed_a in enumerate(seeds):
        for seed_b in seeds[i + 1:]:
            a = seed_predictions[seed_a]
            b = seed_predictions[seed_b]
            rows.append({
                "fold": fold_name,
                "algorithm": algorithm,
                "seed_a": int(seed_a),
                "seed_b": int(seed_b),
                "validation_ari_between_seeds": float(
                    adjusted_rand_score(a, b)
                ),
                "validation_nmi_between_seeds": float(
                    normalized_mutual_info_score(a, b)
                ),
                "n_nodes": int(len(a)),
            })
    return rows


def feature_profile_vectors(X_val, cluster_labels):
    """Return label-free standardized mean-difference vectors by cluster."""
    labels = np.asarray(cluster_labels)
    mean_all = X_val.mean(axis=0)
    std_all = X_val.std(axis=0)
    std_all[std_all == 0] = 1.0

    vectors = {}
    rows = []
    for cluster_id in sorted(np.unique(labels).tolist()):
        mask = labels == cluster_id
        if mask.sum() < 20:
            continue
        cluster_mean = X_val[mask].mean(axis=0)
        cluster_std = X_val[mask].std(axis=0)
        z_diff = (cluster_mean - mean_all) / std_all
        vectors[int(cluster_id)] = z_diff

        order = np.argsort(np.abs(z_diff))[::-1]
        ranks = np.empty(len(order), dtype=int)
        ranks[order] = np.arange(1, len(order) + 1)
        for j, feature in enumerate(phase17.FEATURE_COLS):
            rows.append({
                "cluster_id": int(cluster_id),
                "n_nodes": int(mask.sum()),
                "feature": feature,
                "feature_group": FEATURE_GROUPS.get(feature, "unknown"),
                "cluster_mean": float(cluster_mean[j]),
                "cluster_std": float(cluster_std[j]),
                "standardized_difference": float(z_diff[j]),
                "absolute_difference_rank": int(ranks[j]),
            })
    return vectors, rows


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    value = float(np.corrcoef(a, b)[0, 1])
    return value if np.isfinite(value) else 0.0


def match_two_fold_profiles(profile_vectors_by_fold):
    """
    Match clusters across folds using only feature-profile correlation.
    No class labels enter the matching step.
    """
    fold1_vectors = profile_vectors_by_fold["fold1"]
    fold2_vectors = profile_vectors_by_fold["fold2"]

    ids1 = sorted(fold1_vectors)
    ids2 = sorted(fold2_vectors)
    if len(ids1) != 2 or len(ids2) != 2:
        return [], []

    similarity = np.array([
        [safe_corr(fold1_vectors[i], fold2_vectors[j]) for j in ids2]
        for i in ids1
    ])
    row_ind, col_ind = linear_sum_assignment(-similarity)

    match_rows = []
    mapping = {"fold1": {}, "fold2": {}}
    for profile_idx, (i, j) in enumerate(zip(row_ind, col_ind), start=1):
        id1, id2 = ids1[i], ids2[j]
        profile_name = f"Profile_{profile_idx}"
        corr = float(similarity[i, j])
        mapping["fold1"][id1] = profile_name
        mapping["fold2"][id2] = profile_name
        match_rows.append({
            "algorithm": None,
            "matched_profile": profile_name,
            "fold1_cluster_id": int(id1),
            "fold2_cluster_id": int(id2),
            "feature_profile_pearson_correlation": corr,
        })
    return match_rows, mapping


def time_stratified_association(metadata, cluster_labels, focus_cluster_id):
    """
    Compare a cluster with all other clusters among known labels.

    Time-standardized rates use the same pooled time-step weights for both
    groups. The Mantel-Haenszel common OR adjusts for time-step strata.
    A 0.5 continuity correction is applied only to strata containing a zero
    cell in the 2x2 table.
    """
    work = metadata[["time_step", "class"]].copy()
    work["cluster_id"] = np.asarray(cluster_labels, dtype=np.int64)
    work = work[work["class"].isin(["1", "2"])].copy()
    work["illicit"] = (work["class"] == "1").astype(int)
    work["focus"] = (work["cluster_id"] == int(focus_cluster_id)).astype(int)

    n_focus = int(work["focus"].sum())
    n_other = int((work["focus"] == 0).sum())
    n_illicit_focus = int(
        ((work["focus"] == 1) & (work["illicit"] == 1)).sum()
    )
    n_licit_focus = int(
        ((work["focus"] == 1) & (work["illicit"] == 0)).sum()
    )
    n_illicit_other = int(
        ((work["focus"] == 0) & (work["illicit"] == 1)).sum()
    )
    n_licit_other = int(
        ((work["focus"] == 0) & (work["illicit"] == 0)).sum()
    )

    crude_rate = (
        n_illicit_focus / n_focus if n_focus else np.nan
    )
    other_crude_rate = (
        n_illicit_other / n_other if n_other else np.nan
    )
    overall_rate = (
        float(work["illicit"].mean()) if len(work) else np.nan
    )

    strata = []
    for time_step, part in work.groupby("time_step", sort=True):
        a = int(((part["focus"] == 1) & (part["illicit"] == 1)).sum())
        b = int(((part["focus"] == 1) & (part["illicit"] == 0)).sum())
        c = int(((part["focus"] == 0) & (part["illicit"] == 1)).sum())
        d = int(((part["focus"] == 0) & (part["illicit"] == 0)).sum())
        if (a + b) == 0 or (c + d) == 0:
            continue
        strata.append((int(time_step), a, b, c, d))

    if strata:
        weights = np.array([a + b + c + d for _, a, b, c, d in strata], dtype=float)
        weights = weights / weights.sum()
        focus_rates = np.array([
            a / (a + b) for _, a, b, c, d in strata
        ], dtype=float)
        other_rates = np.array([
            c / (c + d) for _, a, b, c, d in strata
        ], dtype=float)
        standardized_focus_rate = float(np.sum(weights * focus_rates))
        standardized_other_rate = float(np.sum(weights * other_rates))
        standardized_rd = standardized_focus_rate - standardized_other_rate
        standardized_rr = (
            standardized_focus_rate / standardized_other_rate
            if standardized_other_rate > 0 else np.nan
        )

        mh_num = 0.0
        mh_den = 0.0
        for _, a, b, c, d in strata:
            if min(a, b, c, d) == 0:
                a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
            n = a + b + c + d
            mh_num += (a * d) / n
            mh_den += (b * c) / n
        mh_or = mh_num / mh_den if mh_den > 0 else np.inf

        direction_share = float(np.mean([
            (a / (a + b)) > (c / (c + d))
            for _, a, b, c, d in strata
        ]))
    else:
        standardized_focus_rate = np.nan
        standardized_other_rate = np.nan
        standardized_rd = np.nan
        standardized_rr = np.nan
        mh_or = np.nan
        direction_share = np.nan

    return {
        "n_known_in_focus_cluster": n_focus,
        "n_known_outside_focus_cluster": n_other,
        "n_illicit_in_focus_cluster": n_illicit_focus,
        "n_licit_in_focus_cluster": n_licit_focus,
        "n_illicit_outside_focus_cluster": n_illicit_other,
        "n_licit_outside_focus_cluster": n_licit_other,
        "crude_illicit_rate_focus": crude_rate,
        "crude_illicit_rate_other": other_crude_rate,
        "overall_illicit_rate": overall_rate,
        "crude_illicit_lift_vs_overall": (
            crude_rate / overall_rate
            if np.isfinite(crude_rate) and overall_rate > 0 else np.nan
        ),
        "time_standardized_illicit_rate_focus": standardized_focus_rate,
        "time_standardized_illicit_rate_other": standardized_other_rate,
        "time_standardized_risk_difference": standardized_rd,
        "time_standardized_risk_ratio": standardized_rr,
        "mantel_haenszel_common_odds_ratio": mh_or,
        "n_time_steps_with_both_groups": int(len(strata)),
        "fraction_time_steps_focus_rate_higher": direction_share,
    }


def time_rate_rows(
    metadata, cluster_labels, algorithm, fold, profile_name, focus_cluster_id
):
    """Report focus-cluster versus all-other nodes within each time step."""
    work = metadata[["time_step", "class"]].copy()
    work["cluster_id"] = np.asarray(cluster_labels, dtype=np.int64)
    rows = []

    for time_step, part in work.groupby("time_step", sort=True):
        focus = part[part["cluster_id"] == int(focus_cluster_id)]
        other = part[part["cluster_id"] != int(focus_cluster_id)]

        def summarize(group):
            n_illicit = int((group["class"] == "1").sum())
            n_licit = int((group["class"] == "2").sum())
            n_known = n_illicit + n_licit
            return {
                "n_nodes": int(len(group)),
                "n_illicit": n_illicit,
                "n_licit": n_licit,
                "n_unknown": int((group["class"] == "unknown").sum()),
                "n_known": n_known,
                "illicit_rate": (
                    n_illicit / n_known if n_known else np.nan
                ),
            }

        f = summarize(focus)
        o = summarize(other)
        rows.append({
            "fold": fold,
            "algorithm": algorithm,
            "profile_or_group": profile_name,
            "focus_cluster_id": int(focus_cluster_id),
            "time_step": int(time_step),
            **{f"focus_{k}": v for k, v in f.items()},
            **{f"other_{k}": v for k, v in o.items()},
        })
    return rows


def dbscan_eps_sensitivity(
    fold_name, fold_data, seed, base_eps, metadata
):
    rows = []
    Z_train = fold_data["Z_train_95"]
    Z_val = fold_data["Z_val_95"]

    for multiplier in DBSCAN_EPS_MULTIPLIERS:
        eps = base_eps * multiplier
        train_labels, val_labels, details = fit_dbscan_and_assign(
            Z_train, Z_val, seed, eps, return_details=True
        )
        known = metadata["class"].isin(["1", "2"]).to_numpy()
        val_known = metadata.loc[known, "class"].to_numpy()
        val_known_clusters = val_labels[known]

        noise_known = val_known_clusters == -1
        noise_rate = (
            float((val_known[noise_known] == "1").mean())
            if noise_known.any() else np.nan
        )
        nonnoise_known = ~noise_known
        nonnoise_rate = (
            float((val_known[nonnoise_known] == "1").mean())
            if nonnoise_known.any() else np.nan
        )

        assoc = time_stratified_association(
            metadata, val_labels, -1
        )
        rows.append({
            "fold": fold_name,
            "seed": int(seed),
            "base_eps": float(base_eps),
            "eps_multiplier": float(multiplier),
            "eps_used": float(eps),
            "sample_n_clusters": int(details["sample_n_clusters"]),
            "sample_noise_fraction": float(details["sample_noise_fraction"]),
            "validation_noise_fraction": float((val_labels == -1).mean()),
            "validation_noise_illicit_rate": noise_rate,
            "validation_nonnoise_illicit_rate": nonnoise_rate,
            "validation_noise_n_nodes": int((val_labels == -1).sum()),
            "validation_noise_known_n": int(noise_known.sum()),
            "validation_n_core_points": details["n_core_points"],
            "time_adjusted_noise_vs_nonnoise_mh_or":
                assoc["mantel_haenszel_common_odds_ratio"],
        })

    return rows


def main():
    print("Phase 1.7B — Clustering Robustness & Temporal Stability Audit")
    print("Loading Phase 1.7-selected configurations...")
    selected_configs = load_selected_configs()

    print("Loading development nodes (time steps 1-34 only)...")
    metadata_all, X_all = phase17.load_development_nodes()

    original_assignments = None
    if ORIGINAL_ASSIGNMENTS_FILE.exists():
        original_assignments = pd.read_csv(
            ORIGINAL_ASSIGNMENTS_FILE, compression="gzip"
        )
    else:
        warnings.warn(
            "Original Phase 1.7 assignments not found; reproduction check "
            "will be skipped."
        )

    stability_pair_rows = []
    stability_summary_rows = []
    validation_assignment_rows = []
    reproduction_rows = []
    feature_profile_rows = []
    profile_match_rows = []
    temporal_association_rows = []
    temporal_rate_rows = []
    dbscan_sensitivity_rows = []
    all_fold_profile_vectors = {}

    algorithms = [
        "KMeans",
        "KMedoids_sampled",
        "Agglomerative_Ward",
        "DBSCAN",
    ]

    for fold_number, (fold_name, fold_cfg) in enumerate(
        phase17.FOLDS.items(), start=1
    ):
        print(f"\nPreparing {fold_name}...")
        fold_data = prepare_fold(
            metadata_all, X_all, fold_name, fold_cfg
        )
        Z_train = fold_data["Z_train_95"]
        Z_val = fold_data["Z_val_95"]
        val_meta = fold_data["val_meta"]
        X_val_original = fold_data["X_val_original"]

        fold_seed = phase17.RANDOM_STATE + fold_number * 1000
        seeds = [fold_seed + offset for offset in SEED_OFFSETS]

        print(
            f"  train={len(fold_data['train_meta']):,}; "
            f"validation={len(val_meta):,}; "
            f"PCA={fold_data['pca_components_95']} PCs "
            f"({fold_data['pca_variance_95']:.4f} variance)"
        )
        print(f"  seeds={seeds}")

        profile_vectors_this_fold = {}
        baseline_predictions = {}

        for algorithm in algorithms:
            print(f"  Auditing {algorithm}...")
            seed_predictions = {}

            for seed_idx, seed in enumerate(seeds, start=1):
                _, val_labels, details = fit_one_algorithm(
                    algorithm,
                    Z_train,
                    Z_val,
                    seed,
                    selected_configs[fold_name][algorithm],
                )
                seed_predictions[seed] = val_labels

                assign_part = val_meta[
                    ["node_idx", "time_step", "class"]
                ].copy()
                assign_part["fold"] = fold_name
                assign_part["algorithm"] = algorithm
                assign_part["seed"] = int(seed)
                assign_part["cluster_id"] = val_labels.astype(np.int64)
                validation_assignment_rows.append(assign_part)

                if seed_idx == 1:
                    baseline_predictions[algorithm] = val_labels.copy()

                    # Reproduce-check against the original Phase 1.7 validation
                    # assignments. ARI is invariant to arbitrary cluster IDs.
                    if original_assignments is not None:
                        original = original_assignments[
                            (original_assignments["fold"] == fold_name)
                            & (original_assignments["split"] == "validation")
                            & (original_assignments["algorithm"] == algorithm)
                        ]
                        check = val_meta[["node_idx"]].copy()
                        check["new_cluster_id"] = val_labels
                        check = check.merge(
                            original[["node_idx", "cluster_id"]],
                            on="node_idx",
                            how="inner",
                            validate="one_to_one",
                        )
                        reproduction_rows.append({
                            "fold": fold_name,
                            "algorithm": algorithm,
                            "n_matched_nodes": int(len(check)),
                            "ari_vs_original_phase1_7": (
                                float(adjusted_rand_score(
                                    check["cluster_id"],
                                    check["new_cluster_id"],
                                ))
                                if len(check) else np.nan
                            ),
                            "exact_cluster_id_match_fraction": (
                                float((
                                    check["cluster_id"].to_numpy()
                                    == check["new_cluster_id"].to_numpy()
                                ).mean())
                                if len(check) else np.nan
                            ),
                        })

                    vectors, rows = feature_profile_vectors(
                        X_val_original, val_labels
                    )
                    profile_vectors_this_fold[algorithm] = vectors
                    for row in rows:
                        row.update({
                            "fold": fold_name,
                            "algorithm": algorithm,
                            "seed": int(seed),
                        })
                        feature_profile_rows.append(row)

            stability_pair_rows.extend(
                pairwise_seed_stability(
                    seed_predictions, fold_name, algorithm
                )
            )

            pair_df = pd.DataFrame([
                r for r in stability_pair_rows
                if r["fold"] == fold_name and r["algorithm"] == algorithm
            ])
            ari_values = pair_df["validation_ari_between_seeds"].to_numpy()
            nmi_values = pair_df["validation_nmi_between_seeds"].to_numpy()

            validation_noise = [
                float((pred == -1).mean())
                for pred in seed_predictions.values()
            ]
            cluster_counts = [
                int(len(set(pred.tolist()) - {-1}))
                for pred in seed_predictions.values()
            ]

            stability_summary_rows.append({
                "fold": fold_name,
                "algorithm": algorithm,
                "n_seeds": int(len(seeds)),
                "selected_config_from_phase1_7": json.dumps(
                    selected_configs[fold_name][algorithm], sort_keys=True
                ),
                "pairwise_validation_ari_mean": float(np.mean(ari_values)),
                "pairwise_validation_ari_sd": float(np.std(ari_values, ddof=1)),
                "pairwise_validation_ari_min": float(np.min(ari_values)),
                "pairwise_validation_ari_max": float(np.max(ari_values)),
                "pairwise_validation_nmi_mean": float(np.mean(nmi_values)),
                "validation_noise_fraction_mean": float(np.mean(validation_noise)),
                "validation_noise_fraction_sd": float(
                    np.std(validation_noise, ddof=1)
                ),
                "assigned_cluster_count_min": int(np.min(cluster_counts)),
                "assigned_cluster_count_max": int(np.max(cluster_counts)),
            })

            print(
                f"    mean pairwise ARI="
                f"{np.mean(ari_values):.4f}; "
                f"range=[{np.min(ari_values):.4f}, {np.max(ari_values):.4f}]"
            )

        # Cross-fold feature-profile matching is completed after both folds.
        # Temporal association is computed now using baseline seed assignments.
        for algorithm in [
            "KMeans",
            "KMedoids_sampled",
            "Agglomerative_Ward",
        ]:
            vectors = profile_vectors_this_fold[algorithm]
            if len(vectors) != 2:
                warnings.warn(
                    f"{fold_name}/{algorithm}: expected two clusters for "
                    "profile matching, but found a different number."
                )
                continue

        # Temporal rates for all baseline assignments are saved. For the
        # three two-cluster algorithms, profile names are assigned after
        # cross-fold feature-only matching. For DBSCAN, noise is its own group.
        for algorithm in algorithms:
            labels = baseline_predictions[algorithm]
            if algorithm == "DBSCAN":
                temporal_rate_rows.extend(
                    time_rate_rows(
                        val_meta, labels, algorithm, fold_name,
                        "Noise (-1) vs non-noise", -1
                    )
                )
                assoc = time_stratified_association(val_meta, labels, -1)
                temporal_association_rows.append({
                    "fold": fold_name,
                    "algorithm": algorithm,
                    "profile_or_group": "Noise (-1) vs non-noise",
                    "cluster_id": -1,
                    **assoc,
                })

        # DBSCAN epsilon sensitivity is run once per fold using the original
        # Phase 1.7 seed; the other seed runs already test sample randomness.
        dbscan_eps = float(selected_configs[fold_name]["DBSCAN"]["eps"])
        dbscan_sensitivity_rows.extend(
            dbscan_eps_sensitivity(
                fold_name, fold_data, fold_seed, dbscan_eps, val_meta
            )
        )

        all_fold_profile_vectors[fold_name] = profile_vectors_this_fold

        del fold_data, Z_train, Z_val, X_val_original
        gc.collect()

    # Match the two clusters across folds using feature-profile correlation.
    cross_fold_similarity_rows = []
    profile_mapping = {}
    for algorithm in [
        "KMeans",
        "KMedoids_sampled",
        "Agglomerative_Ward",
    ]:
        vectors_by_fold = {
            "fold1": all_fold_profile_vectors["fold1"][algorithm],
            "fold2": all_fold_profile_vectors["fold2"][algorithm],
        }
        match_rows, mapping = match_two_fold_profiles(vectors_by_fold)
        profile_mapping[algorithm] = mapping
        for row in match_rows:
            row["algorithm"] = algorithm
            profile_match_rows.append(row)

        ids1 = sorted(vectors_by_fold["fold1"])
        ids2 = sorted(vectors_by_fold["fold2"])
        for id1 in ids1:
            for id2 in ids2:
                cross_fold_similarity_rows.append({
                    "algorithm": algorithm,
                    "fold1_cluster_id": int(id1),
                    "fold2_cluster_id": int(id2),
                    "feature_profile_pearson_correlation": safe_corr(
                        vectors_by_fold["fold1"][id1],
                        vectors_by_fold["fold2"][id2],
                    ),
                })

    # Add matched profile names to feature profiles and evaluate temporal
    # label association only after feature-only matching is complete.
    feature_profiles_df = pd.DataFrame(feature_profile_rows)
    if not feature_profiles_df.empty:
        feature_profiles_df["matched_profile"] = ""
        for algorithm, mapping in profile_mapping.items():
            for fold in ["fold1", "fold2"]:
                fold_map = mapping[fold]
                mask = (
                    (feature_profiles_df["algorithm"] == algorithm)
                    & (feature_profiles_df["fold"] == fold)
                )
                feature_profiles_df.loc[mask, "matched_profile"] = (
                    feature_profiles_df.loc[mask, "cluster_id"]
                    .map(fold_map)
                    .fillna("")
                )

    # Recreate baseline validation assignments by key for temporal analyses.
    assignments_df = pd.concat(validation_assignment_rows, ignore_index=True)
    baseline_seed_by_fold = {
        "fold1": phase17.RANDOM_STATE + 1000,
        "fold2": phase17.RANDOM_STATE + 2000,
    }
    baseline_mask = (
        (
            (assignments_df["fold"] == "fold1")
            & (assignments_df["seed"] == baseline_seed_by_fold["fold1"])
        )
        | (
            (assignments_df["fold"] == "fold2")
            & (assignments_df["seed"] == baseline_seed_by_fold["fold2"])
        )
    )
    baseline_df = assignments_df.loc[baseline_mask].copy()

    for algorithm, mapping in profile_mapping.items():
        for fold in ["fold1", "fold2"]:
            fold_map = mapping[fold]
            sub = baseline_df[
                (baseline_df["fold"] == fold)
                & (baseline_df["algorithm"] == algorithm)
            ]
            for cluster_id, profile_name in fold_map.items():
                labels = sub["cluster_id"].to_numpy()
                assoc = time_stratified_association(
                    sub[["time_step", "class"]],
                    labels,
                    int(cluster_id),
                )
                temporal_association_rows.append({
                    "fold": fold,
                    "algorithm": algorithm,
                    "profile_or_group": profile_name,
                    "cluster_id": int(cluster_id),
                    **assoc,
                })
                temporal_rate_rows.extend(
                    time_rate_rows(
                        sub[["time_step", "class"]],
                        labels,
                        algorithm,
                        fold,
                        profile_name,
                        int(cluster_id),
                    )
                )

    # Persist outputs.
    pd.DataFrame(stability_pair_rows).to_csv(
        OUT_DIR / "seed_stability_pairwise.csv", index=False
    )
    pd.DataFrame(stability_summary_rows).to_csv(
        OUT_DIR / "seed_stability_summary.csv", index=False
    )
    pd.concat(validation_assignment_rows, ignore_index=True).to_csv(
        OUT_DIR / "seed_validation_assignments.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(reproduction_rows).to_csv(
        OUT_DIR / "phase1_7_reproduction_check.csv", index=False
    )
    feature_profiles_df.to_csv(
        OUT_DIR / "feature_profiles_baseline_seed.csv", index=False
    )
    pd.DataFrame(profile_match_rows).to_csv(
        OUT_DIR / "cross_fold_feature_profile_matches.csv", index=False
    )
    pd.DataFrame(cross_fold_similarity_rows).to_csv(
        OUT_DIR / "cross_fold_feature_profile_similarity_matrix.csv",
        index=False,
    )
    pd.DataFrame(temporal_association_rows).to_csv(
        OUT_DIR / "time_adjusted_cluster_label_association.csv", index=False
    )
    pd.DataFrame(temporal_rate_rows).to_csv(
        OUT_DIR / "cluster_illicit_rate_by_time_step.csv", index=False
    )
    pd.DataFrame(dbscan_sensitivity_rows).to_csv(
        OUT_DIR / "dbscan_epsilon_sensitivity.csv", index=False
    )

    run_manifest = {
        "phase": "1.7B",
        "purpose": "clustering robustness and temporal stability audit",
        "data_scope": {
            "development_time_steps": [1, 34],
            "fold1_train": [1, 16],
            "fold1_validation": [17, 24],
            "fold2_train": [1, 24],
            "fold2_validation": [25, 34],
            "final_test_time_steps_35_49_loaded": False,
            "unknown_nodes_in_unsupervised_fit": True,
            "labels_used_only_posthoc": True,
        },
        "seed_offsets_from_original_phase1_7_fold_seed": SEED_OFFSETS,
        "n_seeds": N_SEEDS,
        "selected_configs_reused_from_phase1_7": selected_configs,
        "dbscan_eps_multipliers": DBSCAN_EPS_MULTIPLIERS,
        "feature_groups": {
            "local_93": ["f_001", "f_093"],
            "aggregated_72": ["f_094", "f_165"],
        },
        "interpretation_notes": [
            "Seed stability is measured with pairwise ARI/NMI on validation assignments.",
            "Cross-fold cluster matching uses feature profiles only, never class labels.",
            "Time-standardized rates use pooled validation time-step weights.",
            "Mantel-Haenszel OR adjusts for time-step strata; zero-cell strata receive a 0.5 continuity correction.",
            "DBSCAN epsilon sensitivity is evaluated around the Phase 1.7-selected epsilon.",
            "The two rolling validation windows are different time periods and are not independent external replications.",
            "The original Elliptic feature matrix appears to have upstream dataset-level standardization; this audit does not undo it.",
            "Feature identifiers f_001-f_165 have local/aggregated group membership but no semantic names in the supplied canonical table.",
        ],
    }
    with open(OUT_DIR / "phase1_7b_run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=2)

    print("\nPhase 1.7B complete.")
    print(f"Outputs saved to: {OUT_DIR}")
    print("Key outputs:")
    for filename in [
        "seed_stability_summary.csv",
        "phase1_7_reproduction_check.csv",
        "cross_fold_feature_profile_matches.csv",
        "time_adjusted_cluster_label_association.csv",
        "cluster_illicit_rate_by_time_step.csv",
        "feature_profiles_baseline_seed.csv",
        "dbscan_epsilon_sensitivity.csv",
        "seed_validation_assignments.csv.gz",
        "phase1_7b_run_manifest.json",
    ]:
        print(f"  {filename}")
    print("Final test time steps 35-49 were not loaded or evaluated.")


if __name__ == "__main__":
    main()
