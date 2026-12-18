# Lahore Smart Estate AI
House price prediction in Lahore using **three independent regression algorithms**:
Decision Tree (primary), Linear Regression, Random Forest.

> **Data notice:** no licensed real dataset was available, so the project ships with a clearly labelled
> **synthetic** dataset (`data/lahore_houses_SYNTHETIC.csv`, column `data_source = SYNTHETIC`). Prices come from a
> hand-written formula plus noise - they are **not real market data**. The app shows a warning while synthetic
> data is in use. Drop a real CSV at `data/lahore_houses.csv` (same columns as `estate/config.py::RAW_COLUMNS`)
> and run `python run_pipeline.py`; it is picked up automatically.

## Run
```bash
pip install -r requirements.txt
python run_pipeline.py          # generate data, clean, EDA, train + tune 3 models, evaluate, save (~1 min)
streamlit run app.py            # web app (loads shipped models; trains if artifacts are missing)
python -m pytest -q             # tests
```
`python run_pipeline.py --quick` uses tiny tuning grids for a fast smoke test.
`scikit-learn` is pinned to the version used to create the checked-in model artifacts.

## Structure
| Path | Purpose |
|---|---|
| `estate/config.py` | paths (all relative to the project), schema, category lists |
| `estate/data_generator.py` | synthetic dataset (with deliberate missing values, duplicates, outliers) |
| `estate/preprocessing.py` | loading, cleaning, Marla/Kanal standardisation, feature engineering, shared pipeline, split |
| `estate/models/decision_tree.py` | **Participant 1** - training/tuning, tree text rules, tree plot, decision-path explanation |
| `estate/models/linear_regression.py` | **Participant 2** - coefficients, equation, relationship plot, per-feature contributions |
| `estate/models/random_forest.py` | **Participant 3** - tuning, tree stats, feature importance, per-tree predictions |
| `estate/train_models.py`, `evaluation.py` | same split, MAE/MSE/RMSE/R², comparison, figures, joblib persistence |
| `estate/eda.py`, `estate/viz_plotly.py` | Matplotlib/Seaborn EDA PNGs; interactive Plotly charts |
| `estate/predictor.py` | input validation, prediction, PKR/Lakh/Crore formatting |
| `app.py` | Streamlit app: Dashboard, Prediction, Comparison, DT / LR / RF analysis, Market Analytics |
| `artifacts/` | generated models (`models/`), metrics JSON, tuning tables, figures |

## Method (what to explain in the viva)
* **Same inputs for all models:** one cleaning step, one train/test split (80/20, stratified by society), one
  feature set. Imputation, encoding and scaling live inside each model's sklearn `Pipeline`, so they are fitted on
  training data only (no leakage). Scaling is applied only for Linear Regression.
* **Target:** models predict `log(1 + price)` and convert back to PKR (prices are right-skewed). Metrics are in PKR
  on the held-out test set. This is applied identically to all three models.
* **Tuning (training data only, cross-validated):** Decision Tree - grid over `max_depth`, `min_samples_split`,
  `min_samples_leaf` (5-fold); Random Forest - randomized search over trees/depth/leaf/features (3-fold);
  Linear Regression has no hyper-parameters (closed-form least squares).
* **Results are calculated, never hard-coded:** see `artifacts/metrics/metrics.json`. The best model is the one with the
  lowest test RMSE. On the shipped synthetic data Linear Regression wins because the synthetic price formula is close to
  log-linear; on real data (with interactions and noise) the ranking may well differ. The tuned Decision Tree is also
  very deep (it over-fits: train R² 0.985 vs test 0.943 in the shipped run) - a good talking point for the Random Forest.
* **Limitations:** synthetic data; society effects in Linear Regression are relative to each other; impurity-based
  importances favour high-cardinality/continuous features.
