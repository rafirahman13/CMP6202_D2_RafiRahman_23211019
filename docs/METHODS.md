# Methods summary (technical companion to the report)

## Data and split
- UCI Taiwanese Bankruptcy Prediction (id 572; DOI 10.24432/C5004D; CC BY 4.0): 6,819 firms, 95 ratio
  features, target `Bankrupt?` (220 positives, 3.23%).
- Integrity audit on the full file (schema only). Stratified 70/30 split with `random_state=42` **before** any
  analysis. All EDA statistics use the training set (4,773 firms, 154 bankrupt).

## Pipeline (re-fitted inside every CV fold)
`DropConstant → ClipOutliers (1–99% winsorising, optional) → CorrelationPruner (|r| > 0.95, optional) →
SelectK (ANOVA / mutual information / L1 / tree / permutation, optional) → StandardScaler (linear, distance
and neural models) → PCA (optional) → SMOTE (optional, training folds only) → model`.

## Validation design
- Model comparison: repeated stratified 5-fold CV, 3 repeats (15 paired folds, identical seeds for all models).
- Feature-selection study: 5×2 CV; k ∈ {5, 10, 15, 20, 30, 45, 60, 93}; selection stability by mean pairwise
  Jaccard similarity across 15 training folds.
- Ablation grid: 3 models × 5 selection settings × 2 imbalance strategies × 2 outlier settings = 60
  configurations, 5×2 CV each.
- Tuning: `RandomizedSearchCV`, 20 candidates × 5 folds, PR-AUC, with a search CV seed different from the
  evaluation CV seed; tuned pipelines re-evaluated with 5×3 CV.
- Nested CV (outer 5, inner 3-fold search with 10 candidates) for the finalist families.
- Statistics: corrected resampled t-test (Nadeau and Bengio, 2003), Wilcoxon signed-rank, Cohen's d_z,
  Holm adjustment; stratified bootstrap (2,000 resamples) on the test set, paired across models.

## Decision analysis
- Costs per 1,000 firms: a missed bankruptcy costs r false alarms, r ∈ {1, 5, 10, 20}; r = 10 is the primary
  scenario. Thresholds minimise expected cost on out-of-fold predictions (train) and are frozen before testing.
- Calibration (none / Platt / isotonic) selected by a pre-specified rule: lowest CV Brier score unless mean
  PR-AUC falls by more than 0.01.

## Freeze and test
- Finalists (≤ 4): best linear, best bagging, best boosting pipeline and their soft-voting ensemble; the primary
  model is the finalist with the highest mean repeated-CV PR-AUC (decided before testing).
- `outputs/final_config.json` is hashed (SHA-256); `src.split.load_test` refuses to read the test file unless the
  hash matches, and logs each access. Test predictions are produced once and saved.

## Interpretation and diagnostics
- SHAP TreeExplainer (boosting member), permutation importance (full model, test set), partial dependence,
  error profiles of false negatives/positives, learning curve, shuffled-label control, and three improvement
  prototypes evaluated on training CV only.
