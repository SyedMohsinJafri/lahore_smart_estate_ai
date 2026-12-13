"""MODEL 2 - Linear Regression. Independent training, prediction, explanation."""
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from .. import config as C
from . import base

KEY = "linear_regression"
NAME = C.MODEL_NAMES[KEY]
PARTICIPANT = "Participant 2"
DESCRIPTION = ("Fits one straight-line (linear) equation: log(price) = intercept + sum(weight x feature). "
               "Because the target is log-price, each coefficient is a percentage effect on price. "
               "Fast and very interpretable, but cannot capture complex non-linear patterns by itself.")


def train(X_train, y_train, quick=False, seed=C.RANDOM_STATE):
    start = time.time()
    model = base.make_model(LinearRegression(), scale=True)
    cv = cross_val_score(model, X_train, y_train, cv=KFold(5, shuffle=True, random_state=seed),
                         scoring="neg_root_mean_squared_error", n_jobs=-1)
    model.fit(X_train, y_train)
    return {"model": model, "best_params": {"fit_intercept": True, "note": "closed-form least squares, no tuning needed"},
            "cv_rmse": float(-cv.mean()), "tuning_table": None, "train_seconds": time.time() - start}


def _reg(model):
    return base.get_estimator(model)


def coefficients(model) -> pd.DataFrame:
    """Coefficients in log-price units, plus the approximate % effect on price.

    Numeric features are standardised, so a numeric coefficient is the effect of +1
    standard deviation. For one-hot columns the coefficient is the effect of that
    category (society / property-type effects are meaningful relative to each other).
    """
    names = base.transformed_feature_names(model)
    coef = _reg(model).coef_
    df = pd.DataFrame({"feature": [base.readable_name(n) for n in names],
                       "group": [base.group_of(n) for n in names],
                       "coefficient": coef,
                       "effect_on_price_pct": (np.expm1(coef)) * 100})
    return df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def intercept(model) -> float:
    return float(_reg(model).intercept_)


def feature_importance(model) -> pd.DataFrame:
    """Overall influence = sum of |coefficient| per original feature (scaled inputs)."""
    names = base.transformed_feature_names(model)
    return base.aggregate_importance(names, np.abs(_reg(model).coef_))


def explain_prediction(model, X_row: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution of THIS property to log-price (coef x scaled value), as % effect."""
    names = base.transformed_feature_names(model)
    Xt = base.get_prep(model).transform(X_row)[0]
    contrib = _reg(model).coef_ * Xt
    df = pd.DataFrame({"feature": [base.group_of(n) for n in names], "log_contribution": contrib})
    df = df.groupby("feature", as_index=False)["log_contribution"].sum()
    df["effect_on_price_pct"] = np.expm1(df["log_contribution"]) * 100
    return df.reindex(df["log_contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def equation_text(model, top_n: int = 6) -> str:
    c = coefficients(model).head(top_n)
    terms = " ".join(f"{'+' if v >= 0 else '-'} {abs(v):.3f}*[{f}]" for f, v in zip(c["feature"], c["coefficient"]))
    return f"log(1 + price) = {intercept(model):.3f} {terms} + ..."


def plot_relationship(model, X_test, y_test, path=None):
    """Two panels: top coefficients, and log(price) vs log(area) with the fitted trend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = coefficients(model).head(12).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].barh(c["feature"], c["coefficient"], color=["#2a9d8f" if v >= 0 else "#e76f51" for v in c["coefficient"]])
    axes[0].set_title("Largest regression coefficients (effect on log-price)")
    axes[0].set_xlabel("coefficient")
    x, y = np.log(X_test["area_marla"].astype(float)), np.log(y_test)
    axes[1].scatter(x, y, s=8, alpha=.35, color="#264653")
    slope, icpt = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    axes[1].plot(xs, slope * xs + icpt, color="#e76f51", lw=2.5,
                 label=f"trend: +1% area -> about +{slope:.2f}% price")
    axes[1].set_xlabel("log(area in Marla)")
    axes[1].set_ylabel("log(price PKR)")
    axes[1].set_title("Area vs price relationship")
    axes[1].legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
