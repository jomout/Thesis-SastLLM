# Manuscript version 17 analyses

These scripts extract the manuscript calculations from the December supplementary audit. They use the preserved numerical data and metadata associated with the selected November 29 classifiers and December 1 snapshot. The ARGUS pipeline remains the source of the model definitions and clustering algorithm. The source commit for the original experiments is `2da8ecc793085cd8fc3a41f8bb000e918e778d6f`.

## Inputs and environment

The commands below assume an authorized local copy of the `argus_publication_audit` workspace. Set `AUDIT` to its absolute path and `RESULTS` to a separate local results directory. All paths are relative to the audit workspace unless stated otherwise. The private inputs are not included with these scripts.

- `tables/repository_analysis.csv` gives the ordered processed repository catalog, labels, language assignments and partition memberships. `working/repository_cluster_counts.npz` and `working/repository_vectors.npz` use exactly this row order and zero-based cluster columns.
- `working/artifacts/extras/outputs/repository_language_composition.csv` gives language composition and the recorded dominance assignment. The dominant language is selected by descending inclusive source-span LOC, descending file count and ascending language name.
- `tables/clustering_selection_verified.csv`, `logs/clustering_verification.json`, and the selected clusterer's `quality.json` contain the clustering search and final quality records.
- `working/metadata.sqlite` is the derived metadata database for the multilingual examples. Its functionality, snippet, file and repository tables are needed. Source code is not required for this query.
- `working/artifacts/models/classification/selected_models/` contains the selected model directories, manifests, checkpoint files and original fitting/test prediction and metric JSON. `tables/frozen_full_test_scores.csv` supplies previously verified held-out probabilities.
- `shap_recompute/mlp_full.npz` contains the preserved MLP attribution array, explained/background IDs, probabilities, baseline and reconstruction errors. `working/artifacts/configs/cluster_descriptions_*.json` contains the 86 named clusters. The original SHAP metadata is in `working/artifacts/plots/shap/mlp/meta.json`.

The numerical summaries require Python, NumPy, pandas, SciPy and scikit-learn. The audit's summary environment used Python 3.10, NumPy 1.23.5, pandas 1.5.3, SciPy 1.8.1 and scikit-learn 1.1.3. The optional model replay scripts import the checked-in ARGUS model classes and require the project environment (`uv sync --locked`) and PyTorch. The original supplementary inference ran using Torch 2.9.1 on CPU with a minimal Lightning adapter. Numerical tolerances are used for probability checks across runtime versions.

## Replay the preserved results

From the repository root, using the local numerical-analysis environment:

```sh
mkdir -p "$RESULTS"
python analysis/manuscript_tables.py "$AUDIT" "$RESULTS"
python analysis/multilingual_examples.py "$AUDIT/working/metadata.sqlite" "$RESULTS/multilingual_examples.csv"
python analysis/mlp_shap_summary.py "$AUDIT" "$RESULTS"
python analysis/malware_category_enrichment.py "$AUDIT" "$RESULTS"
```

- Section 4.1 (Tables 2–4 and Figure 2 numerical summaries) uses the recorded processed cohort, source-span LOC, file/snippet counts and language composition.
- Section 5.1 (Figure 3 and Tables 7–8) uses the archived 29 candidates, recorded elbow 2168, fixed eligibility criteria and window factors 1.5, 2 and 3. Final inertia and sampled Silhouette are taken from the saved model quality report. The sensitivity calculation does not refit clusters. The multilingual query selects the smallest functionality ID per language and selected cluster in benign training repositories.
- Sections 5.2–5.3 (Tables 9–10 and Figure 4 confusion counts) use saved fitting and test decisions and frozen test probabilities. Fitting AUC comes from the original metric records. The test AUC is calculated from continuous scores. Recall and FPR are undefined where the corresponding class is absent. Detailed precision and F1 are suppressed when either language class has fewer than 20 samples.
- Sections 4.6 and 5.4 use `mlp_full.npz` for the independent true-class rankings, signed and absolute mean attribution, presence/absence shares and reconstruction errors. `mlp_top10.csv` supplies the two panels' numerical values. The separately authored final Figure 5 plotting script is unavailable.
- Sections 4.7 and 5.5 use the original retrospective named-cluster panel and nomination rules, held-out hypergeometric tails and separate Benjamini–Hochberg correction for the unstratified and two stratified checks. The output includes all prevalence counts, selected Table 11 rows, the dual-stratification indicator and the co-occurrence counts. The selection list follows the manuscript order.

## Optional replay of the preserved model and estimator

These commands execute the frozen models using the already extracted numerical features. They are only necessary to regenerate probability or attribution arrays. To compare the current output against the saved analysis, keep the original audit inputs intact.

```sh
uv run python analysis/frozen_evaluation.py "$AUDIT" "$RESULTS/frozen_scores.csv"
uv run python analysis/mlp_expected_gradients.py "$AUDIT" "$RESULTS/mlp_full.npz"
```

The estimator uses seed 42, 200 reference/interpolation draws per explained sample, no additional smoothing, and the first 1,000 classifier-fitting IDs in the preserved order. It retains the original frozen MLP feature scale and explains the malicious-class probability. The reconstruction-error formula compares the sum of attributions with the probability minus the full background mean. Expected gradients are approximate. To summarize a freshly generated array, use a separate copy of the audit workspace with that array in `shap_recompute/mlp_full.npz`.

The original replay matched all saved test decisions in both classifiers. During extraction of these scripts, the preserved summaries were checked against the prior numerical artifacts. The optional model and gradient execution paths have not been rerun with the current project environment. The exact original SHAP library arrays were unavailable. Figure 5 source is pending. The statistical comparisons are derived from saved assignments, so no additional experiments or training are needed to inspect the manuscript results.
