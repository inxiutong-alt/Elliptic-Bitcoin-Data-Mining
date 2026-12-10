# Elliptic Bitcoin Transaction Data Mining

**Graph-based Illicit Transaction Detection and Suspicious Transaction Pattern Discovery**  
STAT 4073 — Data Mining, Fall 2026 · Group Project 2

> **Project status (updated 2026-11-24):** The main development experiments, graph-learning controls, multi-view ablations, **one-shot final evaluation**, and Phase 6 post-hoc temporal diagnostics have been completed. The final test period (time steps 35–49) has **already been used once**. Do **not** rerun the final evaluation, remove its lock, retune on its labels, or present later development-only methods as independently tested. This repository documents the recorded project, rather than inviting a second final test.

## 1. Project at a glance

The project compares transaction attributes, directed graph structure, and unsupervised behavioral patterns for identifying **known-labeled** illicit Bitcoin transactions. The objective is not merely to maximize a classifier score, but to investigate what each data-mining view contributes, how results vary over time, and where anomaly-based assumptions fail.

- **Dataset:** Elliptic Bitcoin transaction graph — **203,769** nodes, **234,355** directed edges, **49** time steps.
- **Original features:** **165** anonymized numeric columns (`f_001`–`f_165`): **93 local** (`f_001`–`f_093`) and **72 aggregated** (`f_094`–`f_165`).
- **Labels:** 4,545 Illicit (`class=1`), 42,019 Licit (`class=2`), **157,205 Unknown** (`class=unknown`).
- **Primary frozen model:** **A0 — XGBoost with all 165 original features.**
- **Frozen graph-enhanced comparator:** **A3 — XGBoost with 355 features** (165 original + 4 log-degree/walk-count features + 93 inbound 1-hop means + 93 outbound 1-hop means).
- **Primary metric:** Average Precision (AP) **only on transactions with known Illicit/Licit labels**.

**Recorded one-shot final test (time steps 35–49):**

| Frozen model | Features | AP | ROC-AUC | Illicit precision @ 0.5 | Illicit recall @ 0.5 | Macro-F1 @ 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| A0 (primary) | 165 | **0.801111** | 0.935605 | 0.774757 | **0.736842** | 0.869384 |
| A3 (graph comparator) | 355 | 0.805230 | 0.935648 | **0.836670** | 0.733149 | **0.883657** |

A3's AP gain is **+0.004119**; the recorded descriptive paired time-block bootstrap interval includes zero. This is a **small, inconclusive** gain, not proof of superiority. The predeclared primary model remains A0.

## 2. Data and label policy

All three original input ZIP files belong under `data/raw/` with these **exact** names:

```text
data/raw/elliptic_txs_features.csv.zip
data/raw/elliptic_txs_classes.csv.zip
data/raw/elliptic_txs_edgelist.csv.zip
```

Each ZIP contains the corresponding CSV. Keep the source ZIPs unchanged. They are **not distributed** in the source-code release; obtain them from the dataset provider and comply with its terms.

**Never interpret Unknown as Licit.** Different phases use Unknown as follows:

| Experiment family | Known labels | Unknown nodes |
|---|---|---|
| Supervised LR / Decision Tree / SVM / XGBoost | Fit on labeled training nodes; score/evaluate only known-label validation nodes | Not supervised training examples; may still receive predictions |
| Clustering and unsupervised outlier detection | Labels withheld from fitting; used only for post-hoc evaluation | Used as unlabeled training/reference features |
| Link / neighborhood feature engineering | Labels **not** inputs to structural features | Kept as graph context and neighborhood feature contributors |
| GraphSAGE | Only labeled training nodes contribute BCE loss | Participate in label-free message passing; no fabricated target |
| Three-view fusion | XGBoost targets only from labeled train nodes | Contribute to train-window-only fitting of unsupervised feature transforms |

A prediction for an Unknown node is an **unverified risk score**, not a known true/false prediction. All-node Top-K tables record counts of *observed* labels, **not** true precision across all nodes.

## 3. Time protocol and evaluation integrity

| Period | Train steps | Validation/test steps | Purpose |
|---|---|---|---|
| Development Fold 1 | 1–16 | 17–24 | Time-forward model comparison |
| Development Fold 2 | 1–24 | 25–34 | Time-forward model comparison |
| Frozen final evaluation | 1–34 | **35–49** | One-shot evaluation of **A0 and A3 only** |

- The final training set contains **29,894 labeled** nodes (3,462 Illicit, 26,432 Licit).
- The final test has **67,504 total nodes**; **16,670** labeled nodes (1,083 Illicit).
- Hyperparameters and feature definitions for the one-shot models are recorded in `final_protocol_frozen.json`.
- Final test labels were revealed **only after** the frozen A0/A3 scores were generated. The original run created `outputs/phase1_10/FINAL_TEST_STARTED.lock`.
- The later **Phase 1.11–1.13** investigations are **development-only, post-final-test analyses** and have no new independent final-test result.
- All learned transforms and feature-selection rules are fitted within their respective training window. Published Elliptic numerical features appear already standardized upstream; the original standardization process cannot be reconstructed from this release.
- Within-step neighborhood methods use the **complete observed graph snapshot** (transductive within-snapshot evaluation). **Do not claim real-time, event-by-event prediction.**

## 4. Environment and installation

**Recommended:** 64-bit Python **3.11 or 3.12** on Windows, macOS or Linux. These are compatibility targets, **not** a claim that every version/OS combination has been exhaustively tested.

From the **project root**, in a PyCharm Terminal / Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import numpy,pandas,scipy,sklearn,xgboost,networkx,matplotlib,torch; print('Dependencies imported successfully')"
```

For macOS/Linux, use `python3 -m venv .venv` then `source .venv/bin/activate`.

**PyTorch notes:** `torch` is required for Phase 1.11/1.12C only; **`torch_geometric` is not required**. For a particular CUDA accelerator, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose a compatible build. The supplied GraphSAGE code is also CPU-capable.

`requirements.txt` contains **compatible version ranges, not an exact environment lock**. To document the exact environment that produced results, run on the **original experiment machine**:

```powershell
python -m pip freeze > environment_frozen_local.txt
python --version
```

Save that output with the group submission; do not fabricate a historical lock file from another machine.

## 5. Repository structure

```text
Elliptic_Data_Mining_PyCharm/
├── README.md
├── requirements.txt
├── final_protocol_frozen.json            # Frozen protocol for the already-consumed final test
├── src/
│   ├── __init__.py
│   ├── phase1_dataset_audit.py
│   ├── phase1_5_data_engineering.py
│   ├── phase2_supervised_baselines.py
│   ├── phase1_6a_preprocessing.py
│   ├── phase1_6b_graph_features.py
│   ├── phase1_6c_feature_ablation.py
│   ├── phase1_6d_preprocessing_experiments.py
│   ├── phase1_6e_yj_svm_validation.py
│   ├── phase1_7_unsupervised_pattern_discovery.py
│   ├── phase1_7b_clustering_robustness_audit.py
│   ├── phase1_8a_link_analysis.py
│   ├── phase1_8b_outlier_comparison.py
│   ├── phase1_9a_directed_neighborhood_features.py
│   ├── phase1_9b_neighborhood_predictive_validation.py
│   ├── phase1_9c_directed_neighborhood_robustness.py
│   ├── phase1_10a_prepare_final_neighborhood.py
│   ├── phase1_10b_final_evaluation.py
│   ├── phase1_11_graphsage_development_only.py
│   ├── phase1_12_common.py
│   ├── phase1_12a_unknown_sensitivity.py
│   ├── phase1_12b_pca_supervised_ablation.py
│   ├── phase1_12c_graphsage_nested_validation.py
│   ├── phase1_13_multiview_fusion.py
│   └── phase6_temporal_diagnostics.py
├── data/
│   ├── raw/                            # Original input ZIPs (supply separately)
│   └── processed/                      # Generated canonical / engineered tables
├── docs/                                # Team brief, evidence figures, audit
└── outputs/                             # Selected recorded results; not all historical runs
```

The source release may contain a small **Phase 1.10 lock/metrics provenance snapshot**. Full experiment output CSVs, plots and large generated feature matrices need to be supplied separately if the team wants a complete historical result archive.

## 6. Execution guide

**Important:** All commands below are **documentation of the research workflow**, not a recommendation to re-run every phase on the completed project. Execute modules from the **project root** so that `python -m src.<module>` resolves correctly. The final evaluation is already consumed: **never run `--run-final` again**.

### Step A — Audit, canonical data and baselines

```powershell
python -m src.phase1_dataset_audit
python -m src.phase1_5_data_engineering
python -m src.phase2_supervised_baselines
```

Phase 1.5 generates:

```text
data/processed/nodes.csv.gz
data/processed/edges.csv.gz
outputs/phase1_5/experiment_config.json
outputs/phase1_5/{fold1,fold2}_{train,validation}_node_idx.csv
outputs/phase1_5/final_train_node_idx.csv
outputs/phase1_5/final_test_node_idx.csv
```

### Step B — Preprocessing / feature engineering / supervised ablations

```powershell
python -m src.phase1_6a_preprocessing
python -m src.phase1_6b_graph_features
python -m src.phase1_6c_feature_ablation
python -m src.phase1_6d_preprocessing_experiments
python -m src.phase1_6e_yj_svm_validation
```

- `1.6A`: standardization/outlier/correlation audit, 12 row-wise statistical features, train-only mutual-information ranking.
- `1.6B`: 16 graph-structural features from directed edges; generates `data/processed/graph_features.csv.gz`.
- `1.6C`: feature-family XGBoost ablations (requires both statistical and structural feature tables).
- `1.6D`: robust scaling, Yeo–Johnson, correlation/MI selection and supervised performance comparisons.
- `1.6E`: linear/SVM extensions and Yeo–Johnson validation.

### Step C — Unsupervised clustering and robustness

```powershell
python -m src.phase1_7_unsupervised_pattern_discovery
python -m src.phase1_7b_clustering_robustness_audit
```

`1.7B` **requires** original Phase 1.7 output files, particularly `clustering_candidate_metrics.csv` and `cluster_assignments_by_fold.csv.gz`. Methods include K-Means, an approximate sampled K-Medoids procedure, hierarchical clustering and sampled DBSCAN; `1.7B` audits seed, time and epsilon stability.

### Step D — Outlier detection and link analysis

```powershell
python -m src.phase1_8a_link_analysis
python -m src.phase1_8b_outlier_comparison
```

`1.8B` requires `graph_features.csv.gz`, `link_features_dev.csv.gz`, and Phase 1.7 DBSCAN assignments. Methods: Isolation Forest, LOF, KNN distance, graph feature Isolation Forest, centrality-based ranking, simple score fusion, and directed known-label edge mixing.

### Step E — Directed neighborhood engineering and XGBoost comparison

```powershell
python -m src.phase1_9a_directed_neighborhood_features
python -m src.phase1_9b_neighborhood_predictive_validation
python -m src.phase1_9c_directed_neighborhood_robustness
```

- `1.9A` generates **376** directed one-/two-hop features in `data/processed/directed_neighborhood_features_dev.csv.gz` (1–34 only).
- `1.9B` compares A0–A7 with the same XGBoost configuration. A0 = 165; A3 = **355** features.
- `1.9C` compares inbound-only, outbound-only and both, across five seeds; it **requires** `outputs/phase1_9b/neighborhood_model_metrics_by_fold.csv`.

### Step F — Archived, one-shot final evaluation (**DO NOT RE-RUN**)

The original one-shot procedure was:

```powershell
# HISTORICAL COMMANDS — DO NOT EXECUTE AGAIN IN THIS COMPLETED PROJECT
python -m src.phase1_10a_prepare_final_neighborhood
python -m src.phase1_10b_final_evaluation --preflight
python -m src.phase1_10b_final_evaluation --run-final
```

Phase 1.10A produced `data/processed/directed_neighborhood_features_final_test.csv.gz` **without reading test labels**. The one-shot run evaluated A0/A3 at fixed threshold 0.5, created `FINAL_TEST_STARTED.lock` and saved results to `outputs/phase1_10/`. The final test is **already consumed**; do **not** delete the lock or reset the protocol.

### Step G — Additional development-only research after final testing

```powershell
python -m src.phase1_11_graphsage_development_only --smoke
python -m src.phase1_11_graphsage_development_only

python -m src.phase1_12a_unknown_sensitivity
python -m src.phase1_12b_pca_supervised_ablation
python -m src.phase1_12c_graphsage_nested_validation

python -m src.phase1_13_multiview_fusion --self-test
python -m src.phase1_13_multiview_fusion
```

`1.11`: directed GraphSAGE-style model using local 93 or all 165, compared with no edges and shuffled edges. **Its initial outer-fold AP is exploratory** because the outer validation labels were also used for epoch selection.

`1.12A`: sensitivity of anomaly reference sets to retaining Unknown (plus sample-size-controlled cohorts). **Do not interpret a smaller reference set as deleting Unknown from the actual graph.**

`1.12B`: direct supervised XGBoost comparison of original 165 versus PCA 30, 53 and 74 (train-only PCA). The PCA variants underperformed the original features.

`1.12C`: corrects the earlier GraphSAGE selection issue with **inner temporal epoch selection** and separate outer-fold evaluation. Results are less stable than the initial 1.11 findings.

`1.13`: seven supervised early-fusion ablations (F1–F7) using transaction features (V1, 165), graph-neighborhood features (V2, 190), and train-window-fitted anomaly/pattern features (V3, 5). F1 exactly corresponds to A0; F4 to A3. The three-view F7 did not show stable additional benefit over F4.

**Do not use any Phase 1.11–1.13 results to reselect the frozen Phase 1.10 model.**

### Step H — Phase 6: post-hoc temporal diagnostics (team contribution)

This is a **read-only analytic extension**, distinct from Phase 1.6. It documents label composition and feature distribution shifts in the **already-consumed** final-test period. It does not fit a new model, choose a threshold, or change A0/A3 predictions. Because the T43 boundary was identified after examining the final test, all early/late comparisons are **exploratory and post-hoc**, not another independent evaluation.

The delivered results are preserved at `outputs/phase6/` and may be used directly. To **reproduce the plots only** when the canonical data exist:

```powershell
python -m src.phase6_temporal_diagnostics `
  --nodes data/processed/nodes.csv.gz `
  --label-col class `
  --metrics outputs/phase1_10/final_test_metrics_by_time_step.csv `
  --output-dir outputs/phase6
```

For a one-line PowerShell command, remove the backticks and join the arguments on one line. The canonical node table uses **`class`**, while the teammate script defaults to **`label`**; `--label-col class` is required. The script accepts compressed `.csv.gz` via pandas automatically. The Phase 1.10 metric CSV uses **long format** (`model,time_step,average_precision,roc_auc`), which the script supports.

**Outputs:** `label_distribution.csv` (49 time steps), `feature_shift_summary.csv` (165 features), `feature_shift_top_features.csv`, and four figures in `outputs/phase6/figures/`.

**Observed post-hoc patterns:** mean absolute standardized mean difference for Aggregated features was **0.370** (T35–42 vs training T1–34) and **0.447** (T43–49 vs training); for Local features it was about **0.076** in both comparisons. These distribution differences do **not** establish the cause of reduced late-period ROC-AUC or AP. The split at T43 was not pre-registered.


## 7. Stage directory reference

| Stage | Main input dependency | Main output location |
|---|---|---|
| 1 | Three raw ZIPs | `outputs/phase1/` |
| 1.5 | Three raw ZIPs | `data/processed/nodes.csv.gz`, `edges.csv.gz`; `outputs/phase1_5/` |
| 2 | Raw features/classes ZIPs | `outputs/phase2/` |
| 1.6A–C | Canonical nodes/edges, Phase 1.5 splits | `data/processed/statistical_features.csv.gz`, `graph_features.csv.gz`; `outputs/phase1_6/` |
| 1.6D/E | Canonical data and splits | `outputs/phase1_6d/`, `outputs/phase1_6e/` |
| 1.7/1.7B | Canonical nodes; 1.7 results for 1.7B | `outputs/phase1_7/`, `outputs/phase1_7b/` |
| 1.8A/B | Canonical graph; structural/link features; 1.7 assignments | `data/processed/link_features_dev.csv.gz`; `outputs/phase1_8a/`, `phase1_8b/` |
| 1.9A–C | Canonical data, graph16, directed neighbors, 1.9B results for 1.9C | `data/processed/directed_neighborhood_features_dev.csv.gz`; `outputs/phase1_9a/`, `phase1_9b/`, `phase1_9c/` |
| 1.10 | Frozen protocol, canonical data, dev/test neighbor matrices | `outputs/phase1_10/` (**already evaluated**) |
| 1.11 | Canonical dev graph | `outputs/phase1_11/` |
| 1.12A/B/C | Canonical dev data; 1.9B and 1.11 source modules | `outputs/phase1_12a/`, `phase1_12b/`, `phase1_12c/` |
| 1.13 | Canonical dev data + directed neighbors; 1.9B source module | `outputs/phase1_13/` |
| Phase 6 | Canonical nodes + archived 1.10 per-time-step metrics | `outputs/phase6/` (post-hoc only) |

## 8. Methods and main findings

1. **Classification:** XGBoost with original features substantially outperformed traditional linear/individual-tree baselines. Local 93 features alone were strong; 72 aggregated features helped but did not replace local attributes.
2. **Preprocessing:** Yeo–Johnson considerably helped linear models but had limited benefit for XGBoost. Correlation-based selection could reduce redundancy; **PCA 30/53/74 reduced XGBoost AP** in the 1.12B development ablation.
3. **Clustering:** K-Means cluster assignments were seed-stable, but **illicit-label enrichment was not temporally stable**. Approximate K-Medoids assignments were unstable; DBSCAN Noise was not enriched for known Illicit.
4. **Outlier detection:** Statistical outlier scores performed poorly as direct illicit predictors. LOF was **sensitive to Unknown composition**; that did not turn it into a strong detector.
5. **Link analysis:** Known Illicit-to-Illicit directed edges were enriched relative to time-stratified label permutations. This is descriptive association on known-labeled endpoints, not proof of an underlying criminal network among Unknown nodes.
6. **Directed neighborhood prediction:** A3 provided modest AP improvement and reduced known-Licit false positives on the one-shot final test, but did not consistently improve recall or Top-K across development folds.
7. **GNN:** True edges often improved Local93 GraphSAGE relative to shuffled edges, but after **nested temporal epoch selection**, the directed-vs-no-edge advantage was inconsistent across folds. It did not outperform XGBoost.
8. **Multi-view fusion:** F7 (360 features) did not show convincing incremental benefit over F4 (355 features). The three views partly overlap because both graph and anomaly features are derived from released transaction attributes.
9. **Temporal robustness / Phase 6:** One-shot final-test performance deteriorated in later time steps, alongside known-label prevalence changes and shifts concentrated in Aggregated features. The T43 split, label counts, and standardized mean differences are **descriptive, post-hoc diagnostics**, not evidence of causal concept drift or a new held-out exercise.

## 9. Reproducibility checklist

- [ ] Record team member names, individual contributions and data/code citations in the report.
- [ ] Keep all input files under the exact `data/raw/` names; preserve originals.
- [ ] Capture `python --version` and `python -m pip freeze` from the **actual machine used for experiments**.
- [ ] Retain `outputs/phase1_5/experiment_config.json` and fold ID CSVs.
- [ ] Retain outputs and manifests for all reported stage-level metrics.
- [ ] Retain the frozen protocol, Phase 1.10 **lock** and original final-test results unchanged.
- [ ] Include the Phase 6 script and its archived figures/CSVs; describe the T43 split as post-hoc.
- [ ] Do **not** count Unknown nodes as known negatives when reporting metrics.
- [ ] Label all Phase 1.11–1.13 results **development-only**, not new independent final-test measurements.
- [ ] Clearly disclose transductive snapshot graph use, upstream anonymization/standardization, labeling selection bias and AP prevalence sensitivity.
- [ ] Cite the Elliptic dataset, software libraries and any externally adapted implementation; accurately disclose AI-assisted code development and each member's verification work according to course rules.

## 10. Troubleshooting

- **`No module named src`** → Open the project root in PyCharm, set the working directory to it, and run `python -m src.phase...` from there. Ensure `src/__init__.py` exists.
- **Missing `data/raw/*.zip`** → Copy the exact three original ZIP names (do not rename/unzip the inner CSVs into new filenames).
- **Missing canonical file** → Run Phase 1.5 first.
- **Missing `graph_features.csv.gz`** → Run Phase 1.6B; required by 1.6C, 1.8B and 1.9B.
- **Missing Phase 1.7 or 1.9B result CSV** → Those follow-up robustness modules require the **previous phase outputs** as well as source code.
- **Missing `final_protocol_frozen.json`** → For archival checks, restore the original unmodified file in project root. This does **not** authorize repeating the already-consumed final evaluation.
- **`FINAL_TEST_STARTED.lock` exists** → Expected for this completed project. **Do not delete it or run `--run-final`.**
- **Memory pressure or long runtime** → Run one stage at a time, retain compressed CSVs, and use the provided smoke/self-test flags when available. GraphSAGE may run entirely on CPU.
- **Pandas fragmentation/deprecation warnings** → Can occur under newer pandas versions; review the full traceback if an actual exception appears rather than assuming every warning is a model error.

## 11. Scope and provenance

This README describes a **source snapshot reconstructed from delivered Phase 1–1.13 and teammate Phase 6 modules** and user-provided experiment outputs. It is **not** a byte-for-byte verified export of the local PyCharm working tree. Before final submission, compare the packaged files with the team's actual local versions and include the completed output archive or selected raw results supporting the report. Source syntax and import dependencies have been checked; the complete 24-script full-data pipeline has **not** been rerun here.

**Research use only.** These models rank transactions relative to publicly supplied, partial labels. They do not establish that any specific Unknown transaction is illicit, and should not be treated as operational anti-money-laundering decisions without independent validation.

## 12. Submitted-source snapshot and audit status (2026-11-24)

This reviewed snapshot contains **24 non-`__init__` Python modules** under `src/` (plus `src/__init__.py`, 25 `.py` files in total), the frozen one-shot protocol and lock, complete provided Phase 1.10 output files, selected Phase 1.13 metrics, Phase 6 output files, and the updated teammate brief. **It is not the original working repository exported from the user's Windows machine.** The full raw data and generated canonical feature matrices are not distributed in this archive.

Source-file syntax checks and a synthetic Phase 6 functional test were performed on the packaged files. They are **not** a full-data, clean-environment end-to-end rerun. The canonical training/reference feature files and intermediate outputs for some follow-up stages are not bundled, so the archive is not self-contained for all stages. See `docs/REPOSITORY_AUDIT.md` for the exact audit scope, pass/fail criteria, limitations, and submission checklist.

For the report, cite the original Elliptic dataset study (Weber et al., 2019), XGBoost (Chen & Guestrin, 2016), and GraphSAGE (Hamilton, Ying & Leskovec, 2017), and clearly distinguish published methods from this group's own experimental contributions.
