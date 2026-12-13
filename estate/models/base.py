"""Shared helpers for all three models.

Every model is a  TransformedTargetRegressor( Pipeline[ preprocessor -> regressor ] ).
* The preprocessor is built by the same factory for all models (see preprocessing.py).
* The target is modelled as log(1 + price) and converted back to PKR, because house
  prices are strongly right-skewed and effects are multiplicative. Predictions and all
  metrics are in PKR. The same treatment is used for all three algorithms.
"""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from .. import config as C
from ..preprocessing import build_preprocessor

STEP_PREP, STEP_MODEL = "prep", "model"


def make_model(regressor, scale: bool) -> TransformedTargetRegressor:
    pipe = Pipeline([(STEP_PREP, build_preprocessor(scale)), (STEP_MODEL, regressor)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def fitted_pipeline(model) -> Pipeline:
    return model.regressor_


def get_prep(model):
    return fitted_pipeline(model).named_steps[STEP_PREP]


def get_estimator(model):
    return fitted_pipeline(model).named_steps[STEP_MODEL]


def transformed_feature_names(model):
    return list(get_prep(model).get_feature_names_out())


def group_of(feature_name: str) -> str:
    """Map an encoded column name (e.g. 'nom__society_DHA Lahore') to its original feature."""
    base = feature_name.split("__", 1)[-1]
    for col in C.NOMINAL_FEATURES:
        if base.startswith(col + "_"):
            return col
    return base


def aggregate_importance(names, values) -> pd.DataFrame:
    df = pd.DataFrame({"feature": [group_of(n) for n in names], "importance": values})
    return (df.groupby("feature", as_index=False)["importance"].sum()
              .sort_values("importance", ascending=False).reset_index(drop=True))


def readable_name(feature_name: str) -> str:
    base = feature_name.split("__", 1)[-1]
    for col in C.NOMINAL_FEATURES:
        if base.startswith(col + "_"):
            return f"{col} = {base[len(col) + 1:]}"
    return base


def describe_split(feature_name: str, threshold: float, went_left: bool, value=None) -> str:
    """Turn a tree split on an encoded column into a human-readable condition."""
    base = feature_name.split("__", 1)[-1]
    prefix = feature_name.split("__", 1)[0]
    if prefix == "nom":
        for col in C.NOMINAL_FEATURES:
            if base.startswith(col + "_"):
                cat = base[len(col) + 1:]
                return f"{col} {'is not' if went_left else 'is'} {cat}"
    if prefix == "ord":
        cats = C.CONDITIONS if base == "condition" else C.FURNISHING
        k = min(max(int(np.floor(threshold)), 0), len(cats) - 1)
        shown = f" (= {cats[int(value)]})" if value is not None and 0 <= int(value) < len(cats) else ""
        return f"{base}{shown} {'<=' if went_left else '>'} {cats[k]}"
    if prefix == "bin":
        return f"{base} = {'No' if went_left else 'Yes'}"
    shown = f" = {value:,.2f}".rstrip("0").rstrip(".") if value is not None else ""
    return f"{base}{shown} {'<=' if went_left else '>'} {threshold:,.2f}"
