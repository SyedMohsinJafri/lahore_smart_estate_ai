"""MODEL 3 - Random Forest Regressor. Independent training, prediction, explanation."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV

from .. import config as C
from . import base

KEY = "random_forest"
NAME = C.MODEL_NAMES[KEY]
PARTICIPANT = "Participant 3"
DESCRIPTION = ("Trains many decision trees, each on a random sample of the houses and a random subset of "
               "features, then averages their predictions. Averaging reduces over-fitting and is usually "
               "more accurate than one tree.")

PARAM_DIST = {
    "regressor__model__n_estimators": [100, 150, 200],
    "regressor__model__max_depth": [10, 14, 18],
    "regressor__model__min_samples_leaf": [2, 4, 8],
    "regressor__model__min_samples_split": [2, 6, 12],
    "regressor__model__max_features": ["sqrt", 0.5, 1.0],
}
QUICK_DIST = {
    "regressor__model__n_estimators": [30, 50],
    "regressor__model__max_depth": [8, 12],
    "regressor__model__min_samples_leaf": [2, 4],
    "regressor__model__max_features": ["sqrt", 0.5],
}


def train(X_train, y_train, quick=False, seed=C.RANDOM_STATE):
    """Randomised search over forest parameters, 3-fold CV on the training split only."""
    start = time.time()
    est = base.make_model(RandomForestRegressor(random_state=seed, n_jobs=1), scale=False)
    search = RandomizedSearchCV(est, QUICK_DIST if quick else PARAM_DIST, n_iter=4 if quick else 14,
                                cv=KFold(3, shuffle=True, random_state=seed), random_state=seed,
                                scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    base.get_estimator(best).set_params(n_jobs=-1)
    res = pd.DataFrame(search.cv_results_)
    cols = [c for c in res.columns if c.startswith("param_")]
    tuning = res[cols].rename(columns=lambda c: c.replace("param_regressor__model__", ""))
    tuning["cv_rmse_pkr"] = -res["mean_test_score"]
    return {
        "model": best,
        "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
        "cv_rmse": float(-search.best_score_),
        "tuning_table": tuning.sort_values("cv_rmse_pkr").reset_index(drop=True),
        "train_seconds": time.time() - start,
    }


def forest_of(model) -> RandomForestRegressor:
    return base.get_estimator(model)


def info(model) -> dict:
    trees = forest_of(model).estimators_
    depths = [t.tree_.max_depth for t in trees]
    return {"n_trees": len(trees), "mean_depth": float(np.mean(depths)), "max_depth": int(max(depths)),
            "mean_leaves": float(np.mean([t.tree_.n_leaves for t in trees]))}


def feature_importance(model, with_std: bool = True) -> pd.DataFrame:
    """Impurity importance aggregated per original feature, with spread across the trees."""
    names = base.transformed_feature_names(model)
    forest = forest_of(model)
    per_tree = np.array([t.feature_importances_ for t in forest.estimators_])
    groups = np.array([base.group_of(n) for n in names])
    out = pd.DataFrame({g: per_tree[:, groups == g].sum(axis=1) for g in dict.fromkeys(groups)})
    df = pd.DataFrame({"feature": out.columns, "importance": out.mean().values, "std": out.std().values})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def tree_predictions(model, X_row: pd.DataFrame) -> np.ndarray:
    """Prediction (PKR) of every individual tree for one property."""
    Xt = base.get_prep(model).transform(X_row)
    return np.array([np.expm1(t.predict(Xt)[0]) for t in forest_of(model).estimators_])


def explain_prediction(model, X_row: pd.DataFrame) -> dict:
    p = tree_predictions(model, X_row)
    return {"tree_predictions": p, "ensemble": float(np.expm1(np.mean(np.log1p(p)))),
            "min": float(p.min()), "max": float(p.max()), "median": float(np.median(p)),
            "n_trees": len(p)}
