# Early warning of corporate bankruptcy – CMP6202 D2 (Rafi Rahman_23211019)

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![CPU only](https://img.shields.io/badge/hardware-CPU%20only-6e7781)
![Tests](https://img.shields.io/badge/tests-25%20passed-2da44e)
![Data licence](https://img.shields.io/badge/data%20licence-CC%20BY%204.0-0969da)

Reproducible machine-learning project that builds and evaluates a bankruptcy early-warning model on the
UCI *Taiwanese Bankruptcy Prediction* dataset (6,819 firms, 95 financial ratios, 3.2% bankrupt) for a
lender's credit-risk team. The report is submitted separately on Moodle; everything quoted in it is produced by this code.

## Contents

- [Results at a glance](#results-at-a-glance)
- [Quick start](#quick-start)
- [Repository structure](#repository-structure)
- [Report to repository map](#report-to-repository-map)
- [Leakage controls](#leakage-controls)
- [Reproducibility](#reproducibility)
- [Data licence and citation](#data-licence-and-citation)

## Results at a glance

Full run. The test set (2,046 firms, 66 bankrupt) was scored once in the final run, after the configuration was frozen.
Earlier runs that had already read the test file are kept in `evidence/` and described in the report, Appendix C.

| Item | Value |
|---|---|
| Primary model (frozen before testing) | Soft-voting ensemble of logistic regression, extra trees and XGBoost, Platt-calibrated |
| CV PR-AUC (repeated 5×3, train) | 0.448 (fold SD 0.084) |
| Test PR-AUC [95% bootstrap CI] | 0.504 [0.397, 0.628] (no-skill 0.032) |
| Test ROC-AUC / Brier | 0.945 / 0.0218 |
| At 10:1 cost ratio (test) | recall 0.71, precision 0.29, 80 alerts per 1,000 firms, expected cost −54% vs flagging nobody |
| Frozen config SHA-256 | `c3e6b84d36636c2b…` |

<table>
<tr>
<td width="50%"><img src="outputs/figures/F08_pr_curves_test.png" alt="Test precision-recall curves of the finalist models against the no-skill line"><br><sub><b>Test precision–recall curves of the finalists</b> (report Figure 17)</sub></td>
<td width="50%"><img src="outputs/figures/F14_cost_curves_oof.png" alt="Out-of-fold expected cost against decision threshold for four cost ratios"><br><sub><b>Out-of-fold cost against threshold</b> (report Figure 18)</sub></td>
</tr>
</table>

The first full run took about 55 minutes on 2 CPU cores; machines with more cores are several times faster.
Re-running uses the cache and takes about 1–2 minutes. Stage times of the final run are in `outputs/logs/run_all.log`.

## Quick start

Requires Python 3.12 or newer (tested on 3.13.18 and 3.14.2), CPU only, no GPU needed. `requirements.txt` pins
numpy 2.5, scipy 1.18, xgboost 3.4 and shap 0.54, which need Python ≥ 3.12; on Python 3.11 or older the install
fails at the resolver, not at run time.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt    # only needed for the tests
```

| Command | What it does | Time |
|---|---|---|
| `python run_all.py` | Full run, writes to `outputs/` (cached; resumes if interrupted) | about 55 min on 2 CPU cores for the first full run; about 1–2 min from the cache |
| `python run_all.py --fast` | Smoke run with cheap settings, writes to `outputs_fast/` | about 33 min (32 min 50 s on 4 December) |
| `python -m pytest -q` | Unit tests: leakage, metrics, transformers, reproducibility | seconds (25 tests) |

Other options of `run_all.py`: `--recompute` (ignore caches) and `--stage <name>` (stop after a stage).
Stages: `audit → split → eda → baselines → selection → ablation → tuning → nested → finalise (freeze) → test → explain → diagnostics → extras → card`.

The notebooks in `notebooks/` are thin, annotated walkthroughs that import the same functions from `src/`
(they read cached results, so run `run_all.py` first). Executed copies (`.ipynb`) are included; the `.py`
files are their Jupytext sources. To re-execute: `jupyter nbconvert --to notebook --execute notebooks/02_eda.ipynb`.
Notebooks 01–06 follow the analysis in order.

### Run in VS Code or Google Colab

**VS Code.** Open the repository folder, open a terminal (Terminal → New Terminal) and use the same commands as in Quick start above (`python -m venv .venv`, activate it, `python -m pip install -r requirements.txt`, then `python -m pytest -q`).

**Google Colab.** The unit tests were checked on Colab's default CPU runtime (Python 3.13.18): 25 passed. In a new notebook, run:

```python
!git clone https://github.com/rafirahman13/CMP6202_D2_RafiRahman_23211019
%cd CMP6202_D2_RafiRahman_23211019
!pip install -r requirements.txt -r requirements-dev.txt
```

The install replaces numpy, so restart the session (Runtime → Restart session), then run:

```python
%cd /content/CMP6202_D2_RafiRahman_23211019
!python -m pytest -q
```

The saved figures and tables are already in `outputs/`. A full `python run_all.py` is not needed to check them, and a first full run takes about 55 minutes on 2 CPU cores, so a Colab session may disconnect before it finishes.

## Repository structure

```text
CMP6202_D2/
├── README.md
├── run_all.py                  # pipeline entry point
├── config.py                   # frozen settings (seed 42, 70/30 split, CV, cost ratios)
├── pyproject.toml
├── requirements.txt            # pinned runtime libraries
├── requirements-dev.txt        # development and test dependencies
├── data/
│   ├── raw/
│   │   └── data.csv            # original UCI Taiwanese Bankruptcy dataset (read-only)
│   └── processed/
│       ├── 01_clean_column_names.csv
│       ├── 02_train.csv        # 70% training set
│       └── 02_test.csv         # 30% test set (guarded by the frozen-config check)
├── src/
│   ├── data_io.py              # loading and integrity audit
│   ├── split.py                # stratified split and test-set lock
│   ├── transformers.py         # in-fold transformations
│   ├── pipelines.py            # pipeline factory (SMOTE inside training folds)
│   ├── models.py               # nine model families plus a no-skill baseline
│   ├── features.py             # feature selection, stability and ablation
│   ├── tuning.py               # repeated CV, randomised search and nested CV
│   ├── evaluation.py           # PR-AUC, thresholds, expected cost and bootstrap
│   ├── stats_tests.py          # corrected t-test, Wilcoxon and Cliff’s delta
│   ├── explain.py              # SHAP, permutation importance and error profiles
│   ├── plots.py, plots_extra.py, plots_story.py  # figures, tables and diagrams
│   ├── stages_*.py             # pipeline stages called by run_all.py
│   ├── report_numbers.py       # source for reported numbers
│   └── utils.py, context.py    # shared helpers
├── notebooks/                  # 01_data_audit through 06_explainability_errors
├── tests/                      # pytest suite
├── scripts/
│   └── check_reproducibility.py
├── docs/                       # data dictionary, methods, model card and certificates
├── evidence/                   # earlier run logs, configs and fast-recovery evidence
├── outputs/                    # final results: figures, tables, models and logs
└── outputs_fast/               # separate smoke-run outputs
```

<details>
<summary><b>File purposes</b> (click to expand)</summary>

| Path | Purpose |
|---|---|
| `config.py` | Frozen dataclass with every setting (seed 42, split 70/30, CV design, search budgets, cost ratios) |
| `run_all.py` | Command-line pipeline; caches each stage; writes figures, tables and `report_numbers.json` |
| `src/data_io.py` | Loading, integrity audit, data dictionary, scale-anomaly detection |
| `src/split.py` | Stratified split and the **test-set lock** (`load_test` requires the frozen-config hash) |
| `src/transformers.py` | In-fold transformers: `DropConstant`, `ClipOutliers`, `CorrelationPruner`, `SelectK`, `AnomalyCount` |
| `src/pipelines.py` | Leakage-safe `imblearn` pipeline factory (SMOTE only inside training folds) |
| `src/models.py` | Nine model families plus a no-skill baseline, with rationale and search spaces |
| `src/features.py` | Feature-selection study, stability (Jaccard), 60-configuration ablation, shuffled-label control |
| `src/tuning.py` | Repeated CV with out-of-fold predictions, randomised search, nested CV |
| `src/evaluation.py` | PR-AUC, threshold metrics, expected cost, cost-optimal thresholds, stratified bootstrap |
| `src/stats_tests.py` | Corrected resampled t-test, Wilcoxon, Cliff's δ, Holm correction |
| `src/explain.py` | SHAP, permutation importance, partial dependence, error profiles |
| `src/plots.py` | Colour-blind-safe figures and table images |
| `src/plots_extra.py`, `src/stages_extras.py` | Supplementary figures and tables (built from saved tables, caches, training data and saved predictions; no model fitting, no test-file reads) |
| `src/report_numbers.py` | Single source of truth for report numbers; model-card generator |
| `src/utils.py`, `src/context.py` | Shared helpers (logging, seeding, hashing, JSON I/O, stage caching) and the run context shared by the stages |
| `src/stages_data.py`, `src/stages_modelling.py`, `src/stages_evaluation.py` | Pipeline stages called by `run_all.py`: audit, split and EDA; baselines, selection, ablation, tuning and calibration; frozen-model test, explanations, errors and model card |
| `src/stages_story.py`, `src/plots_story.py` | Main-text and appendix diagrams, figures and tables, built from saved results only (no model fitting, no test-file reads) |
| `data/raw/data.csv` | Original UCI file (read-only, SHA-256 in `outputs/report_numbers.json`) |
| `data/processed/` | Pre-processing stage files (also re-created by `run_all.py`, stage `split`): `01_clean_column_names.csv`, `02_train.csv`, `02_test.csv` |
| `outputs/` | Figures, tables (CSV), frozen models, `final_config.json` (+ `.sha256`), logs |
| `docs/` | Data dictionary, methods, model card, tutorial and documentation references (`TUTORIAL_REFERENCES.md`); `docs/certificates/` holds the five Kaggle Learn certificate images |
| `tests/` | `pytest` suite |
| `scripts/check_reproducibility.py` | Recomputes a sample of CV results from scratch, compares them with the saved ones and re-hashes the data and frozen configuration |
| `evidence/` | Test-access logs and configurations of the earlier runs (`earlier_runs/`) and the script that finished the fast run (`fast_recovery/`), kept unchanged; see the report, Appendix C |

</details>

## Report to repository map

Where to find the code, tables and figures behind each part of the report.

| Report section | Code and notebook | Tables, figures and documents |
|---|---|---|
| 1.1–1.3 Audience, dataset, task | `src/data_io.py`, `notebooks/01_data_audit.ipynb` | `docs/DATA_DICTIONARY.md`, `outputs/tables/T1_dataset_summary.csv`, `outputs/tables/T16_task_formulation.csv` |
| 2.1–2.2 Questions, split | `src/split.py` | `outputs/tables/T2_split.csv`, `outputs/figures/F06_pipeline_leakage_control.png` (Figure 5) |
| 2.3 Exploratory analysis | `src/stages_data.py`, `notebooks/02_eda.ipynb` | `outputs/tables/T4_effect_sizes.csv`, `outputs/tables/B2_effect_sizes_top30.csv` |
| 3.1 Algorithms | `src/models.py`, `notebooks/03_modelling.ipynb` | `outputs/tables/T5_models_rationale.csv`, `outputs/tables/D2_search_spaces.csv` |
| 3.2 Evaluation techniques | `src/evaluation.py` | `outputs/tables/T17_metric_reference.csv`, `outputs/tables/T21_metric_roles.csv` |
| 3.3 Tuning and cross-validation | `src/tuning.py`, `notebooks/04_tuning_cv.ipynb` | `outputs/tables/D1_baseline_cv.csv`, `outputs/tables/D3_best_params.csv`, `outputs/tables/T22_tuning_summary.csv` |
| 3.4 Limitations | `notebooks/06_explainability_errors.ipynb` | `outputs/tables/T12_limitations.csv`, `docs/MODEL_CARD.md` |
| 4 Evaluation | `notebooks/05_evaluation.ipynb` | `outputs/tables/E2_model_tests.csv`, `outputs/tables/T9_test_metrics.csv`, `outputs/tables/J1_oof_cost_scenarios.csv`, `outputs/figures/F08_pr_curves_test.png` (Figure 17), `outputs/figures/F14_cost_curves_oof.png` (Figure 18) |
| 5.1 Summary of results | `src/report_numbers.py` | `outputs/report_numbers.json`, `outputs/tables/T24_headline.csv` |
| 5.2 Reflection, certificates | – | `docs/certificates/`, `docs/TUTORIAL_REFERENCES.md`, `outputs/tables/T30_learning_evidence.csv` |
| Appendix C Leakage controls, test log | `tests/`, `scripts/check_reproducibility.py` | `evidence/`, `outputs/logs/test_access.log`, `outputs/logs/pytest.txt` |
| Appendix L Model card | `src/report_numbers.py` | `docs/MODEL_CARD.md` |

Every number quoted in the report is written to `outputs/report_numbers.json` by `run_all.py`.

## Leakage controls

How the pipeline guards against leakage:

<img src="outputs/figures/F06_pipeline_leakage_control.png" alt="Diagram: stratified split first, all pipeline steps re-fitted inside each CV fold, frozen and hashed configuration, then a single test evaluation" width="100%">

<sub>Split and pipeline; the test set opens after the freeze (report Figure 5).</sub>

| # | Control | Where | Evidence |
|---|---|---|---|
| 1 | The split is made first; EDA uses the training set only | `src/split.py` | `outputs/tables/T2_split.csv` |
| 2 | Every fitted step (winsorising, correlation pruning, feature selection, scaling, PCA, SMOTE) sits inside the pipeline and is re-fitted on each CV training fold | `src/pipelines.py`, `src/transformers.py` | `tests/test_no_leakage.py` |
| 3 | Thresholds and calibration are chosen from out-of-fold predictions on the training set | `src/evaluation.py`, `src/stages_modelling.py` | `outputs/tables/J1_oof_cost_scenarios.csv` |
| 4 | `final_config.json` is written and hashed **before** the test set can be read; `load_test` refuses to open the test file otherwise and logs every access | `src/split.py` | `outputs/tables/C3_controls.csv`, `outputs/final_config.json`, `outputs/final_config.sha256`, `outputs/logs/test_access.log` |
| 5 | Shuffled-label control (a diagnostic): with labels permuted, PR-AUC falls to 0.043 against a base rate of 0.032 | `src/features.py` | `outputs/figures/F18_shuffled_label_control.png`, `outputs/tables/T20_leakage_checks.csv` |

> [!IMPORTANT]
> The shuffled-label control shows that the pipeline does not recover signal from nothing. It cannot prove the absence of
> leakage: temporal or proxy leakage (for example, a firm recurring across years) would not be detected by it.

## Reproducibility

- All randomness is seeded (`seed=42`); stage results are cached in `outputs/cache/`. Each cache file has a `.fingerprint` (hash of the raw data and every non-path setting); a changed fingerprint forces a recompute. Edits to the code in `src/` are not covered by the fingerprint, so after changing code run `python run_all.py --recompute`.
- In the standard pipeline the test file is locked (a code guard, not a physical barrier) until the configuration is frozen. After that, `run_all.py` and notebook 06 re-read the saved test predictions (no re-scoring), and each such run appends one diagnostic (read-only) line to `outputs/logs/test_access.log`; the final run's log (report Appendix C) has 3 read-only accesses after the one scoring access.
- On the machine of the first full run, two full runs gave identical numbers when checked (`scripts/check_reproducibility.py`).
- Runtime: the stage times of the full run are recorded in `outputs/logs/run_all.log`. `--fast` took 32 min 50 s on 4 December (before its recovery step).

> [!NOTE]
> Across Python versions, operating systems or BLAS builds the metrics can differ slightly: the re-run of 4 December on a
> different computer and Python version gave test PR-AUC 0.504 against 0.499 in the first full run, with the same
> selected hyperparameters (report Appendix C).

## Data licence and citation

Taiwanese Bankruptcy Prediction [Dataset]. (2020).
[UCI Machine Learning Repository](https://doi.org/10.24432/C5004D) – "This dataset is licensed under a Creative Commons Attribution 4.0
International (CC BY 4.0) license."
