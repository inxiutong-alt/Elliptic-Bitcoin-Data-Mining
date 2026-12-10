"""
Phase 1.7 — Unsupervised Transaction Pattern Discovery.

Core design
-----------
1. Use transaction features only; labels are never used to fit preprocessing,
   PCA, or clustering models.
2. Include all nodes (Illicit, Licit, and Unknown) in unsupervised fitting.
3. Use two expanding-window folds:
     Fold 1: train time steps 1-16; validation 17-24.
     Fold 2: train time steps 1-24; validation 25-34.
4. Exclude time steps 35-49 from this script.
5. Fit Yeo-Johnson and PCA on the training window only.
6. Select clustering configurations using unsupervised internal metrics only.
   Labels are used afterward for external evaluation and interpretation.

Algorithms
----------
- PCA: retain enough components to explain 99% variance; cluster in the
  leading components explaining 95% variance.
- K-Means: fit on a deterministic training subsample; assign train/validation.
- K-Medoids: sample-based alternating medoid optimization; assign by nearest medoid.
- Agglomerative: Ward linkage on a smaller training subsample; assign unseen
  points to the nearest cluster medoid (an explicit out-of-sample approximation).
- DBSCAN: fit on a training subsample in the first 20 PCs; assign unseen points
  to the nearest core point only if within eps (an explicit approximation).

Important interpretation notes
-------------------------------
- The released 165 features appear to have been standardized upstream using
  dataset-level statistics. This script cannot undo that earlier processing.
- Yeo-Johnson is fitted on each training fold, with no labels used.
- Cluster IDs are arbitrary and are not directly comparable across folds.
- Agglomerative and DBSCAN do not natively predict labels for unseen points;
  the approximations above are reported transparently.
- Internal clustering metrics are calculated on each algorithm's training
  fitting sample. External ARI/NMI/purity are calculated post hoc on known
  labels only. Unknown nodes remain in clustering and are reported separately.
"""

from pathlib import Path
import gc
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import PowerTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.metrics import pairwise_distances


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase1_7"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NODES_FILE = DATA_DIR / "nodes.csv.gz"
FEATURE_COLS = [f"f_{i:03d}" for i in range(1, 166)]

FOLDS = {
    "fold1": {"train": (1, 16), "validation": (17, 24)},
    "fold2": {"train": (1, 24), "validation": (25, 34)},
}

RANDOM_STATE = 42
PCA_VARIANCE_TARGET = 0.99
PCA_CLUSTER_VARIANCE_TARGET = 0.95
DBSCAN_PCS = 20

K_VALUES = [2, 3, 4, 5, 6, 8]
KMEANS_SAMPLE_SIZE = 15000
KMEDOIDS_SAMPLE_SIZE = 1200
AGGLOMERATIVE_SAMPLE_SIZE = 3000
DBSCAN_SAMPLE_SIZE = 10000

KMEANS_N_INIT = 8
KMEDOIDS_N_INIT = 3
KMEDOIDS_MAX_ITER = 15
AGGLOMERATIVE_LINKAGE = "ward"
DBSCAN_MIN_SAMPLES = 10
DBSCAN_EPS_QUANTILES = [0.90, 0.95, 0.98]

SILHOUETTE_SAMPLE_SIZE = 3000
PLOT_SAMPLE_SIZE = 5000


def load_development_nodes():
    """
    Read the canonical table and retain only time steps 1-34.
    Unknown nodes are intentionally retained for unsupervised learning.
    """
    if not NODES_FILE.exists():
        raise FileNotFoundError(
            f"Missing {NODES_FILE}. Run Phase 1.5 first."
        )

    usecols = ["node_idx", "time_step", "class"] + FEATURE_COLS
    chunks = []
    for chunk in pd.read_csv(
        NODES_FILE,
        compression="gzip",
        usecols=usecols,
        chunksize=50000,
    ):
        chunk["time_step"] = pd.to_numeric(
            chunk["time_step"], errors="raise"
        ).astype("int16")
        chunk = chunk[chunk["time_step"].between(1, 34)]
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No development nodes found in time steps 1-34.")

    nodes = pd.concat(chunks, ignore_index=True)
    nodes["node_idx"] = nodes["node_idx"].astype("int64")
    nodes["class"] = nodes["class"].astype(str).str.strip().str.lower()

    if nodes["node_idx"].duplicated().any():
        raise ValueError("Duplicate node_idx values in canonical nodes.")
    if not nodes["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Unexpected class values found.")
    if not nodes["time_step"].between(1, 34).all():
        raise ValueError("Unexpected time step outside development period.")

    X = nodes[FEATURE_COLS].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values found.")

    metadata = nodes[["node_idx", "time_step", "class"]].copy()
    del nodes, chunks
    gc.collect()

    print(
        f"Development nodes loaded: {len(metadata):,} "
        f"(all labels included; time steps 1-34 only)"
    )
    print(
        "Label counts:",
        metadata["class"].value_counts().to_dict()
    )
    return metadata, X


def sample_indices(n_rows, max_size, seed):
    rng = np.random.default_rng(seed)
    if n_rows <= max_size:
        return np.arange(n_rows, dtype=np.int64)
    return np.sort(
        rng.choice(n_rows, size=max_size, replace=False).astype(np.int64)
    )


def internal_cluster_metrics(X, labels, random_state=RANDOM_STATE):
    """Calculate label-free internal metrics on the fitting sample."""
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    noise_mask = labels == -1
    noise_fraction = float(noise_mask.mean()) if np.any(noise_mask) else 0.0
    non_noise_labels = labels[~noise_mask]
    n_clusters = int(len(np.unique(non_noise_labels)))

    result = {
        "n_clusters": n_clusters,
        "noise_fraction": noise_fraction,
        "min_cluster_size": (
            int(counts[unique != -1].min()) if np.any(unique != -1) else 0
        ),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }

    valid_mask = ~noise_mask
    X_eval = X[valid_mask]
    y_eval = labels[valid_mask]
    n_unique = len(np.unique(y_eval))

    if n_unique >= 2 and n_unique < len(y_eval):
        try:
            result["silhouette"] = float(
                silhouette_score(
                    X_eval,
                    y_eval,
                    sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(y_eval)),
                    random_state=random_state,
                )
            )
        except Exception:
            pass
        try:
            result["davies_bouldin"] = float(
                davies_bouldin_score(X_eval, y_eval)
            )
        except Exception:
            pass
        try:
            result["calinski_harabasz"] = float(
                calinski_harabasz_score(X_eval, y_eval)
            )
        except Exception:
            pass

    return result


def choose_best_candidate(candidates, algorithm):
    """Choose using silhouette only; never inspect class labels here."""
    valid = [
        c for c in candidates
        if np.isfinite(c["metrics"]["silhouette"])
    ]

    if algorithm == "DBSCAN":
        # Avoid selecting a degenerate solution with almost everything noise.
        preferred = [
            c for c in valid
            if c["metrics"]["n_clusters"] >= 2
            and c["metrics"]["noise_fraction"] <= 0.80
            and c["metrics"]["min_cluster_size"] >= 20
        ]
        if preferred:
            valid = preferred

    if not valid:
        # Keep the run inspectable even if no candidate has a valid silhouette.
        nondegenerate = [
            c for c in candidates
            if c["metrics"]["n_clusters"] >= 2
        ]
        if not nondegenerate:
            return None
        return nondegenerate[0]

    return max(valid, key=lambda c: c["metrics"]["silhouette"])


def fit_kmedoids_alternating(X_sample, k, seed):
    """
    Sample-based K-Medoids approximation using alternating medoid updates.

    Returns medoid row positions relative to X_sample and sample labels.
    Pairwise distances are calculated once and reused.
    """
    n = len(X_sample)
    if k >= n:
        raise ValueError("k must be smaller than K-Medoids sample size.")

    D = pairwise_distances(X_sample, metric="euclidean")
    rng = np.random.default_rng(seed)
    best_cost = np.inf
    best_medoids = None
    best_labels = None

    for _ in range(KMEDOIDS_N_INIT):
        medoids = rng.choice(n, size=k, replace=False)

        for _iteration in range(KMEDOIDS_MAX_ITER):
            labels = np.argmin(D[:, medoids], axis=1)
            new_medoids = []

            for cluster_id in range(k):
                members = np.flatnonzero(labels == cluster_id)
                if len(members) == 0:
                    nearest_distance = D[:, medoids].min(axis=1)
                    nearest_distance[medoids] = -np.inf
                    replacement = int(np.argmax(nearest_distance))
                    new_medoids.append(replacement)
                    continue

                within = D[np.ix_(members, members)]
                new_medoids.append(
                    int(members[np.argmin(within.sum(axis=1))])
                )

            new_medoids = np.asarray(new_medoids, dtype=np.int64)
            if np.array_equal(np.sort(new_medoids), np.sort(medoids)):
                medoids = new_medoids
                break
            medoids = new_medoids

        labels = np.argmin(D[:, medoids], axis=1)
        cost = float(D[np.arange(n), medoids[labels]].sum())

        if cost < best_cost:
            best_cost = cost
            best_medoids = medoids.copy()
            best_labels = labels.copy()

    return best_medoids, best_labels, best_cost


def cluster_medoids_from_labels(X_sample, labels):
    """Find one observed medoid for each agglomerative cluster."""
    medoid_positions = []
    cluster_ids = sorted(np.unique(labels).tolist())

    for cluster_id in cluster_ids:
        members = np.flatnonzero(labels == cluster_id)
        if len(members) == 1:
            medoid_positions.append(int(members[0]))
            continue
        within = pairwise_distances(X_sample[members], metric="euclidean")
        medoid_positions.append(
            int(members[np.argmin(within.sum(axis=1))])
        )

    return np.asarray(medoid_positions, dtype=np.int64), np.asarray(
        cluster_ids, dtype=np.int64
    )


def fit_kmeans_candidates(X_train_pca, fold_seed):
    sample_idx = sample_indices(
        len(X_train_pca), KMEANS_SAMPLE_SIZE, fold_seed + 10
    )
    X_sample = X_train_pca[sample_idx]
    candidates = []

    for k in K_VALUES:
        start = time.time()
        model = KMeans(
            n_clusters=k,
            n_init=KMEANS_N_INIT,
            max_iter=300,
            random_state=fold_seed + k,
            algorithm="lloyd",
        )
        labels = model.fit_predict(X_sample)
        metrics = internal_cluster_metrics(X_sample, labels)
        candidates.append({
            "algorithm": "KMeans",
            "config": {"k": k},
            "metrics": metrics,
            "fit_sample_size": len(X_sample),
            "fit_seconds": round(time.time() - start, 3),
            "model": model,
            "sample_idx": sample_idx,
        })

    return candidates


def fit_kmedoids_candidates(X_train_pca, fold_seed):
    sample_idx = sample_indices(
        len(X_train_pca), KMEDOIDS_SAMPLE_SIZE, fold_seed + 20
    )
    X_sample = X_train_pca[sample_idx]
    candidates = []

    for k in K_VALUES:
        start = time.time()
        medoid_pos, labels, cost = fit_kmedoids_alternating(
            X_sample, k, fold_seed + k
        )
        metrics = internal_cluster_metrics(X_sample, labels)
        candidates.append({
            "algorithm": "KMedoids_sampled",
            "config": {"k": k, "objective_cost": cost},
            "metrics": metrics,
            "fit_sample_size": len(X_sample),
            "fit_seconds": round(time.time() - start, 3),
            "medoid_vectors": X_sample[medoid_pos].copy(),
            "medoid_cluster_ids": np.arange(k, dtype=np.int64),
            "sample_idx": sample_idx,
        })

    return candidates


def fit_agglomerative_candidates(X_train_pca, fold_seed):
    sample_idx = sample_indices(
        len(X_train_pca), AGGLOMERATIVE_SAMPLE_SIZE, fold_seed + 30
    )
    X_sample = X_train_pca[sample_idx]
    candidates = []

    for k in K_VALUES:
        start = time.time()
        model = AgglomerativeClustering(
            n_clusters=k,
            metric="euclidean",
            linkage=AGGLOMERATIVE_LINKAGE,
        )
        labels = model.fit_predict(X_sample)
        medoid_pos, cluster_ids = cluster_medoids_from_labels(
            X_sample, labels
        )
        metrics = internal_cluster_metrics(X_sample, labels)
        candidates.append({
            "algorithm": "Agglomerative_Ward",
            "config": {"k": k, "linkage": AGGLOMERATIVE_LINKAGE},
            "metrics": metrics,
            "fit_sample_size": len(X_sample),
            "fit_seconds": round(time.time() - start, 3),
            "medoid_vectors": X_sample[medoid_pos].copy(),
            "medoid_cluster_ids": cluster_ids,
            "sample_idx": sample_idx,
        })

    return candidates


def fit_dbscan_candidates(X_train_pca, fold_seed):
    n_components = min(DBSCAN_PCS, X_train_pca.shape[1])
    X_train_db = X_train_pca[:, :n_components]

    sample_idx = sample_indices(
        len(X_train_db), DBSCAN_SAMPLE_SIZE, fold_seed + 40
    )
    X_sample = X_train_db[sample_idx]

    nn = NearestNeighbors(
        n_neighbors=DBSCAN_MIN_SAMPLES,
        metric="euclidean",
        n_jobs=-1,
    )
    nn.fit(X_sample)
    distances, _ = nn.kneighbors(X_sample)
    k_distances = distances[:, -1]

    eps_values = sorted(set(
        float(np.quantile(k_distances, q))
        for q in DBSCAN_EPS_QUANTILES
    ))

    candidates = []
    for eps in eps_values:
        start = time.time()
        model = DBSCAN(
            eps=eps,
            min_samples=DBSCAN_MIN_SAMPLES,
            metric="euclidean",
            n_jobs=-1,
        )
        labels = model.fit_predict(X_sample)
        metrics = internal_cluster_metrics(X_sample, labels)

        core_idx = model.core_sample_indices_
        core_vectors = X_sample[core_idx]
        core_labels = labels[core_idx]

        core_nn = None
        if len(core_vectors):
            core_nn = NearestNeighbors(
                n_neighbors=1, metric="euclidean", n_jobs=-1
            ).fit(core_vectors)

        candidates.append({
            "algorithm": "DBSCAN",
            "config": {
                "eps": eps,
                "min_samples": DBSCAN_MIN_SAMPLES,
                "n_components": n_components,
                "eps_quantile_source": "training-sample k-distance",
            },
            "metrics": metrics,
            "fit_sample_size": len(X_sample),
            "fit_seconds": round(time.time() - start, 3),
            "core_nn": core_nn,
            "core_labels": core_labels,
            "eps": eps,
            "n_components": n_components,
            "sample_idx": sample_idx,
        })

    return candidates


def assign_clusters(candidate, algorithm, X_train_pca, X_validation_pca):
    """Assign full train and validation rows using the selected fitted model."""
    if algorithm == "KMeans":
        model = candidate["model"]
        return model.predict(X_train_pca), model.predict(X_validation_pca)

    if algorithm in {"KMedoids_sampled", "Agglomerative_Ward"}:
        medoids = candidate["medoid_vectors"]
        cluster_ids = candidate["medoid_cluster_ids"]
        train_nearest = pairwise_distances(
            X_train_pca, medoids, metric="euclidean", n_jobs=-1
        ).argmin(axis=1)
        val_nearest = pairwise_distances(
            X_validation_pca, medoids, metric="euclidean", n_jobs=-1
        ).argmin(axis=1)
        return cluster_ids[train_nearest], cluster_ids[val_nearest]

    if algorithm == "DBSCAN":
        n_components = candidate["n_components"]
        core_nn = candidate["core_nn"]
        core_labels = candidate["core_labels"]
        eps = candidate["eps"]

        if core_nn is None or len(core_labels) == 0:
            return (
                np.full(len(X_train_pca), -1, dtype=np.int64),
                np.full(len(X_validation_pca), -1, dtype=np.int64),
            )

        Xtr = X_train_pca[:, :n_components]
        Xva = X_validation_pca[:, :n_components]
        train_dist, train_idx = core_nn.kneighbors(Xtr)
        val_dist, val_idx = core_nn.kneighbors(Xva)

        train_labels = core_labels[train_idx.ravel()].astype(np.int64)
        val_labels = core_labels[val_idx.ravel()].astype(np.int64)
        train_labels[train_dist.ravel() > eps] = -1
        val_labels[val_dist.ravel() > eps] = -1
        return train_labels, val_labels

    raise ValueError(f"Unknown clustering algorithm: {algorithm}")


def external_cluster_metrics(class_values, cluster_ids):
    """Post-hoc evaluation using only known Illicit/Licit labels."""
    class_values = np.asarray(class_values).astype(str)
    cluster_ids = np.asarray(cluster_ids)
    known = np.isin(class_values, ["1", "2"])

    if known.sum() == 0:
        return {
            "n_known_labels": 0,
            "ari": np.nan,
            "nmi": np.nan,
            "purity": np.nan,
        }

    y_true = (class_values[known] == "1").astype(np.int8)
    y_cluster = cluster_ids[known]

    purity_total = 0
    for cluster_id in np.unique(y_cluster):
        members = y_true[y_cluster == cluster_id]
        if len(members):
            purity_total += max(
                int((members == 0).sum()),
                int((members == 1).sum()),
            )

    return {
        "n_known_labels": int(known.sum()),
        "ari": float(adjusted_rand_score(y_true, y_cluster)),
        "nmi": float(normalized_mutual_info_score(y_true, y_cluster)),
        "purity": float(purity_total / known.sum()),
    }


def cluster_composition_rows(
    fold_name, split_name, algorithm, metadata, cluster_ids
):
    rows = []
    work = metadata[["node_idx", "time_step", "class"]].copy()
    work["cluster_id"] = np.asarray(cluster_ids, dtype=np.int64)

    all_known = work["class"].isin(["1", "2"])
    global_illicit_rate = (
        float((work.loc[all_known, "class"] == "1").mean())
        if all_known.any() else np.nan
    )

    for cluster_id, part in work.groupby("cluster_id", sort=True):
        n_illicit = int((part["class"] == "1").sum())
        n_licit = int((part["class"] == "2").sum())
        n_unknown = int((part["class"] == "unknown").sum())
        n_known = n_illicit + n_licit
        illicit_rate = n_illicit / n_known if n_known else np.nan
        lift = (
            illicit_rate / global_illicit_rate
            if n_known and global_illicit_rate > 0 else np.nan
        )

        rows.append({
            "fold": fold_name,
            "split": split_name,
            "algorithm": algorithm,
            "cluster_id": int(cluster_id),
            "n_nodes": int(len(part)),
            "n_illicit": n_illicit,
            "n_licit": n_licit,
            "n_unknown": n_unknown,
            "n_known_labels": n_known,
            "unknown_fraction": n_unknown / len(part) if len(part) else np.nan,
            "illicit_rate_among_known": illicit_rate,
            "global_illicit_rate_among_known": global_illicit_rate,
            "illicit_lift": lift,
        })

    return rows


def cluster_time_rows(fold_name, split_name, algorithm, metadata, cluster_ids):
    """Describe how each discovered cluster is distributed across time steps."""
    work = metadata[["time_step", "class"]].copy()
    work["cluster_id"] = np.asarray(cluster_ids, dtype=np.int64)
    rows = []
    for (cluster_id, time_step), part in work.groupby(
        ["cluster_id", "time_step"], sort=True
    ):
        n_illicit = int((part["class"] == "1").sum())
        n_licit = int((part["class"] == "2").sum())
        n_unknown = int((part["class"] == "unknown").sum())
        n_known = n_illicit + n_licit
        rows.append({
            "fold": fold_name,
            "split": split_name,
            "algorithm": algorithm,
            "cluster_id": int(cluster_id),
            "time_step": int(time_step),
            "n_nodes": int(len(part)),
            "n_illicit": n_illicit,
            "n_licit": n_licit,
            "n_unknown": n_unknown,
            "illicit_rate_among_known": (
                n_illicit / n_known if n_known else np.nan
            ),
        })
    return rows


def make_feature_profiles(
    fold_name, algorithm, metadata, X_original, cluster_ids
):
    rows = []
    cluster_ids = np.asarray(cluster_ids)
    baseline_mean = X_original.mean(axis=0)
    baseline_std = X_original.std(axis=0)
    baseline_std[baseline_std == 0] = 1.0

    for cluster_id in sorted(np.unique(cluster_ids).tolist()):
        mask = cluster_ids == cluster_id
        if mask.sum() < 20:
            continue
        cluster_mean = X_original[mask].mean(axis=0)
        cluster_std = X_original[mask].std(axis=0)
        standardized_difference = (
            cluster_mean - baseline_mean
        ) / baseline_std

        for j, feature in enumerate(FEATURE_COLS):
            rows.append({
                "fold": fold_name,
                "algorithm": algorithm,
                "cluster_id": int(cluster_id),
                "n_nodes": int(mask.sum()),
                "feature": feature,
                "mean": float(cluster_mean[j]),
                "std": float(cluster_std[j]),
                "standardized_difference_from_validation_mean": float(
                    standardized_difference[j]
                ),
            })

    return rows


def save_pca_plots(
    fold_name, Z_validation, validation_meta, assignments_by_algorithm
):
    rng = np.random.default_rng(RANDOM_STATE)
    n = min(PLOT_SAMPLE_SIZE, len(Z_validation))
    idx = np.sort(rng.choice(len(Z_validation), size=n, replace=False))

    labels = validation_meta["class"].to_numpy()[idx]
    fig, ax = plt.subplots(figsize=(9, 7))
    for label in ["1", "2", "unknown"]:
        mask = labels == label
        if mask.any():
            ax.scatter(
                Z_validation[idx[mask], 0],
                Z_validation[idx[mask], 1],
                s=8,
                alpha=0.55,
                label={"1": "Illicit", "2": "Licit", "unknown": "Unknown"}[label],
            )
    ax.set_title(f"{fold_name}: validation nodes in first two PCA components")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"pca_2d_class_{fold_name}.png", dpi=180)
    plt.close(fig)

    projection = validation_meta.iloc[idx][
        ["node_idx", "time_step", "class"]
    ].copy()
    projection["PC1"] = Z_validation[idx, 0]
    projection["PC2"] = Z_validation[idx, 1]
    projection["fold"] = fold_name
    projection.to_csv(
        OUT_DIR / f"pca_2d_validation_{fold_name}.csv.gz",
        index=False,
        compression="gzip",
    )

    for algorithm, cluster_ids in assignments_by_algorithm.items():
        cluster_ids = np.asarray(cluster_ids)
        plot_ids = cluster_ids[idx]
        unique, counts = np.unique(plot_ids, return_counts=True)
        # If DBSCAN creates many clusters, show the largest 10 and group the rest.
        if len(unique) > 12:
            keep = set(unique[np.argsort(counts)[-10:]].tolist())
            plot_ids = np.asarray([
                x if x in keep or x == -1 else -999 for x in plot_ids
            ])

        fig, ax = plt.subplots(figsize=(9, 7))
        for cluster_id in sorted(np.unique(plot_ids).tolist()):
            mask = plot_ids == cluster_id
            label = (
                "Other small clusters" if cluster_id == -999
                else "Noise" if cluster_id == -1
                else f"Cluster {cluster_id}"
            )
            ax.scatter(
                Z_validation[idx[mask], 0],
                Z_validation[idx[mask], 1],
                s=8,
                alpha=0.55,
                label=label,
            )
        ax.set_title(f"{fold_name}: {algorithm} validation assignments")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(markerscale=2, fontsize=8)
        fig.tight_layout()
        safe_name = algorithm.lower().replace("-", "_")
        fig.savefig(
            OUT_DIR / f"cluster_2d_{fold_name}_{safe_name}.png",
            dpi=180,
        )
        plt.close(fig)


def main():
    print("Loading development data (time steps 1-34 only)...")
    metadata_all, X_all = load_development_nodes()

    all_candidate_rows = []
    external_rows = []
    composition_rows = []
    time_distribution_rows = []
    feature_profile_rows = []
    assignment_parts = []
    pca_variance_rows = []
    pca_loading_rows = []
    config_summary = {}

    for fold_number, (fold_name, fold_cfg) in enumerate(FOLDS.items(), start=1):
        train_lo, train_hi = fold_cfg["train"]
        val_lo, val_hi = fold_cfg["validation"]

        train_mask = metadata_all["time_step"].between(train_lo, train_hi).to_numpy()
        val_mask = metadata_all["time_step"].between(val_lo, val_hi).to_numpy()

        train_meta = metadata_all.loc[train_mask].reset_index(drop=True)
        val_meta = metadata_all.loc[val_mask].reset_index(drop=True)
        X_train = X_all[train_mask].astype(np.float64, copy=False)
        X_val = X_all[val_mask].astype(np.float64, copy=False)

        print(
            f"\n{fold_name}: train steps {train_lo}-{train_hi}, "
            f"validation steps {val_lo}-{val_hi}"
        )
        print(
            f"  train={len(train_meta):,} "
            f"(unknown={(train_meta['class'] == 'unknown').sum():,}), "
            f"validation={len(val_meta):,} "
            f"(unknown={(val_meta['class'] == 'unknown').sum():,})"
        )

        # All preprocessing is fitted without labels, on training rows only.
        start = time.time()
        yj = PowerTransformer(method="yeo-johnson", standardize=True)
        X_train_yj = yj.fit_transform(X_train)
        X_val_yj = yj.transform(X_val)

        pca = PCA(
            n_components=PCA_VARIANCE_TARGET,
            svd_solver="full",
        )
        Z_train = pca.fit_transform(X_train_yj)
        Z_val = pca.transform(X_val_yj)

        cumulative = np.cumsum(pca.explained_variance_ratio_)
        n95 = int(np.searchsorted(cumulative, PCA_CLUSTER_VARIANCE_TARGET) + 1)
        n99 = int(pca.n_components_)
        Z_train_95 = Z_train[:, :n95]
        Z_val_95 = Z_val[:, :n95]
        pca_seconds = round(time.time() - start, 3)

        print(
            f"  Yeo-Johnson + PCA complete: {n99} PCs retain "
            f"{cumulative[-1]:.4f} variance; {n95} PCs retain "
            f"{cumulative[n95-1]:.4f}; time={pca_seconds}s"
        )

        for i, ratio in enumerate(pca.explained_variance_ratio_, start=1):
            pca_variance_rows.append({
                "fold": fold_name,
                "component": i,
                "explained_variance_ratio": float(ratio),
                "cumulative_explained_variance": float(cumulative[i - 1]),
            })

        n90 = int(np.searchsorted(cumulative, 0.90) + 1)
        n95_actual = int(np.searchsorted(cumulative, 0.95) + 1)
        n99_actual = int(np.searchsorted(cumulative, 0.99) + 1)
        config_summary[fold_name] = {
            "train_time_steps": [train_lo, train_hi],
            "validation_time_steps": [val_lo, val_hi],
            "n_train_all_nodes": int(len(train_meta)),
            "n_validation_all_nodes": int(len(val_meta)),
            "n_pca_components_90pct": n90,
            "n_pca_components_95pct": n95_actual,
            "n_pca_components_99pct": n99_actual,
            "pca_variance_target_fit": PCA_VARIANCE_TARGET,
            "pca_variance_actual": float(cumulative[-1]),
            "pca_fit_seconds": pca_seconds,
        }

        # Record top feature loadings for the first 10 PCs.
        for pc_idx in range(min(10, pca.components_.shape[0])):
            order = np.argsort(
                np.abs(pca.components_[pc_idx])
            )[::-1][:10]
            for rank, feature_idx in enumerate(order, start=1):
                pca_loading_rows.append({
                    "fold": fold_name,
                    "component": pc_idx + 1,
                    "rank_by_absolute_loading": rank,
                    "feature": FEATURE_COLS[int(feature_idx)],
                    "loading": float(pca.components_[pc_idx, feature_idx]),
                })

        fold_seed = RANDOM_STATE + fold_number * 1000

        print("  Fitting K-Means candidates...")
        kmeans_candidates = fit_kmeans_candidates(Z_train_95, fold_seed)
        print("  Fitting sample-based K-Medoids candidates...")
        kmedoids_candidates = fit_kmedoids_candidates(Z_train_95, fold_seed)
        print("  Fitting Agglomerative Ward candidates...")
        agglo_candidates = fit_agglomerative_candidates(Z_train_95, fold_seed)
        print("  Fitting DBSCAN candidates...")
        dbscan_candidates = fit_dbscan_candidates(Z_train_95, fold_seed)

        candidate_groups = [
            ("KMeans", kmeans_candidates),
            ("KMedoids_sampled", kmedoids_candidates),
            ("Agglomerative_Ward", agglo_candidates),
            ("DBSCAN", dbscan_candidates),
        ]

        assignments_for_plots = {}

        for algorithm, candidates in candidate_groups:
            selected = choose_best_candidate(candidates, algorithm)

            for candidate in candidates:
                row = {
                    "fold": fold_name,
                    "algorithm": algorithm,
                    "config": json.dumps(candidate["config"], sort_keys=True),
                    "fit_sample_size": candidate["fit_sample_size"],
                    "fit_seconds": candidate["fit_seconds"],
                    "is_selected_by_silhouette": candidate is selected,
                    **candidate["metrics"],
                }
                all_candidate_rows.append(row)

            if selected is None:
                print(f"  WARNING: no valid selected configuration for {algorithm}")
                continue

            train_cluster, val_cluster = assign_clusters(
                selected,
                algorithm,
                Z_train_95,
                Z_val_95,
            )
            assignments_for_plots[algorithm] = val_cluster

            print(
                f"  Selected {algorithm}: {selected['config']} | "
                f"silhouette={selected['metrics']['silhouette']:.4f} | "
                f"clusters={selected['metrics']['n_clusters']} | "
                f"noise={selected['metrics']['noise_fraction']:.3f}"
            )

            for split_name, meta, cluster_ids in [
                ("train", train_meta, train_cluster),
                ("validation", val_meta, val_cluster),
            ]:
                ext = external_cluster_metrics(
                    meta["class"].to_numpy(), cluster_ids
                )
                external_rows.append({
                    "fold": fold_name,
                    "split": split_name,
                    "algorithm": algorithm,
                    "selected_config": json.dumps(
                        selected["config"], sort_keys=True
                    ),
                    "n_nodes": int(len(meta)),
                    "n_unknown": int((meta["class"] == "unknown").sum()),
                    "noise_fraction": float((cluster_ids == -1).mean()),
                    "n_clusters_assigned": int(
                        len(set(cluster_ids.tolist()) - {-1})
                    ),
                    **ext,
                })

                composition_rows.extend(
                    cluster_composition_rows(
                        fold_name, split_name, algorithm, meta, cluster_ids
                    )
                )
                time_distribution_rows.extend(
                    cluster_time_rows(
                        fold_name, split_name, algorithm, meta, cluster_ids
                    )
                )

                assign = meta[["node_idx", "time_step", "class"]].copy()
                assign["fold"] = fold_name
                assign["split"] = split_name
                assign["algorithm"] = algorithm
                assign["cluster_id"] = np.asarray(
                    cluster_ids, dtype=np.int64
                )
                assignment_parts.append(assign)

            # Feature profiles are descriptive only and use validation features.
            feature_profile_rows.extend(
                make_feature_profiles(
                    fold_name,
                    algorithm,
                    val_meta,
                    X_val,
                    val_cluster,
                )
            )

        save_pca_plots(
            fold_name,
            Z_val_95,
            val_meta,
            assignments_for_plots,
        )

        # Release large fold-specific arrays before moving to the next fold.
        del (
            X_train, X_val, X_train_yj, X_val_yj,
            Z_train, Z_val, Z_train_95, Z_val_95,
            pca, yj, train_meta, val_meta,
            kmeans_candidates, kmedoids_candidates,
            agglo_candidates, dbscan_candidates,
        )
        gc.collect()

    # Persist outputs.
    pd.DataFrame(all_candidate_rows).to_csv(
        OUT_DIR / "clustering_candidate_metrics.csv", index=False
    )
    pd.DataFrame(external_rows).to_csv(
        OUT_DIR / "clustering_external_metrics.csv", index=False
    )
    pd.DataFrame(composition_rows).to_csv(
        OUT_DIR / "cluster_composition_by_fold.csv", index=False
    )
    pd.DataFrame(time_distribution_rows).to_csv(
        OUT_DIR / "cluster_time_distribution.csv", index=False
    )
    pd.DataFrame(feature_profile_rows).to_csv(
        OUT_DIR / "cluster_feature_profiles_validation.csv", index=False
    )
    pd.DataFrame(pca_variance_rows).to_csv(
        OUT_DIR / "pca_explained_variance_by_fold.csv", index=False
    )
    pd.DataFrame(pca_loading_rows).to_csv(
        OUT_DIR / "pca_top_loadings_by_fold.csv", index=False
    )

    if assignment_parts:
        pd.concat(assignment_parts, ignore_index=True).to_csv(
            OUT_DIR / "cluster_assignments_by_fold.csv.gz",
            index=False,
            compression="gzip",
        )

    config = {
        "phase": "1.7",
        "purpose": "unsupervised transaction pattern discovery",
        "data_policy": {
            "development_time_steps_only": [1, 34],
            "final_test_time_steps_35_49_excluded_from_analysis": True,
            "unknown_nodes_included_in_unsupervised_fit": True,
            "class_labels_used_to_fit_preprocessing_or_clusters": False,
            "labels_used_posthoc_for_external_evaluation_only": True,
        },
        "rolling_folds": config_summary,
        "preprocessing": {
            "transform": "PowerTransformer(method='yeo-johnson', standardize=True)",
            "fit_on_training_fold_only": True,
            "pca_variance_fit_target": PCA_VARIANCE_TARGET,
            "clustering_pca_variance_target": PCA_CLUSTER_VARIANCE_TARGET,
        },
        "algorithms": {
            "KMeans": {
                "k_values": K_VALUES,
                "sample_size": KMEANS_SAMPLE_SIZE,
                "n_init": KMEANS_N_INIT,
                "selection": "maximum training-sample silhouette",
            },
            "KMedoids_sampled": {
                "k_values": K_VALUES,
                "sample_size": KMEDOIDS_SAMPLE_SIZE,
                "method": "sample-based alternating medoid updates (not exact PAM or CLARA)",
                "n_init": KMEDOIDS_N_INIT,
                "max_iter": KMEDOIDS_MAX_ITER,
                "selection": "maximum training-sample silhouette",
            },
            "Agglomerative_Ward": {
                "k_values": K_VALUES,
                "sample_size": AGGLOMERATIVE_SAMPLE_SIZE,
                "linkage": AGGLOMERATIVE_LINKAGE,
                "unseen_assignment": "nearest training cluster medoid",
                "selection": "maximum training-sample silhouette",
            },
            "DBSCAN": {
                "sample_size": DBSCAN_SAMPLE_SIZE,
                "distance_space": f"first {DBSCAN_PCS} PCA components",
                "min_samples": DBSCAN_MIN_SAMPLES,
                "eps_quantiles": DBSCAN_EPS_QUANTILES,
                "unseen_assignment": "nearest core point if distance <= eps",
                "selection": (
                    "maximum training-sample silhouette, preferring candidates "
                    "with >=2 clusters, noise fraction <=0.80, and minimum "
                    "cluster size >=20"
                ),
            },
        },
        "internal_metrics": [
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
        ],
        "external_metrics_posthoc": [
            "adjusted_rand_index",
            "normalized_mutual_information",
            "cluster_purity",
            "illicit_rate",
            "illicit_lift",
        ],
        "caveats": [
            "Cluster IDs are arbitrary and not directly comparable across folds.",
            "Agglomerative and DBSCAN validation assignments are approximations.",
            "K-Medoids is a sample-based alternating-medoid approximation, not exact full-data PAM or CLARA.",
            "DBSCAN operates in the first 20 PCA components due to high-dimensional distance concentration.",
            "The released feature matrix appears to have upstream dataset-level standardization.",
            "Two rolling folds overlap in training history and are not independent external replications.",
        ],
    }
    (OUT_DIR / "phase1_7_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("\nPhase 1.7 complete.")
    print(f"Outputs saved to: {OUT_DIR}")
    print("Key outputs:")
    print("  clustering_candidate_metrics.csv")
    print("  clustering_external_metrics.csv")
    print("  cluster_composition_by_fold.csv")
    print("  cluster_time_distribution.csv")
    print("  cluster_feature_profiles_validation.csv")
    print("  pca_explained_variance_by_fold.csv")
    print("  pca_top_loadings_by_fold.csv")
    print("  cluster_assignments_by_fold.csv.gz")
    print("Final test time steps 35-49 were excluded from analysis.")


if __name__ == "__main__":
    main()
