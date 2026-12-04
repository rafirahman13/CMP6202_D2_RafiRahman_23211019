# Coding tutorials and documentation consulted

The brief asks for references to any coding tutorial used in the experiments. The pages below were
consulted while writing the code; where a module follows one of them, its docstring cites it.

| Topic | Source | Used in |
|---|---|---|
| Writing custom transformers (`fit` learns, `transform` applies) | scikit-learn developers, *Developing scikit-learn estimators*, scikit-learn 1.9.1 documentation, https://scikit-learn.org/stable/developers/develop.html | `src/transformers.py` |
| Putting samplers (SMOTE) inside a pipeline to avoid leakage during CV | imbalanced-learn developers, *Common pitfalls and recommended practices*, imbalanced-learn 0.14.2 documentation, https://imbalanced-learn.org/stable/common_pitfalls.html | `src/pipelines.py` |
| Pipelines, cross-validation, randomised search, calibration, permutation importance, partial dependence | Pedregosa et al. (2011) scikit-learn, and the scikit-learn 1.9.1 user guide (https://scikit-learn.org/stable/user_guide.html) | `src/tuning.py`, `run_all.py`, `src/explain.py` |
| SHAP TreeExplainer and plots | Lundberg and Lee (2017); SHAP documentation (https://shap.readthedocs.io) | `src/explain.py` |
| Gradient boosting libraries | Chen and Guestrin (2016) XGBoost; Ke et al. (2017) LightGBM | `src/models.py` |
| Corrected resampled t-test | Nadeau and Bengio (2003) | `src/stats_tests.py` |
| Notebook pairing (`.py` percent format ↔ `.ipynb`) | Jupytext documentation (https://jupytext.readthedocs.io) | `notebooks/` |

The Kaggle Learn courses taken for the certifications (Intro to Machine Learning, Intermediate Machine
Learning, Feature Engineering, Machine Learning Explainability, Intro to AI Ethics) cover pipelines,
cross-validation, data leakage, mutual information, permutation importance, SHAP and model cards – the
same techniques applied here.
