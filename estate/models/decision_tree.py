"""MODEL 1 (PRIMARY) - Decision Tree Regressor. Independent training, prediction, explanation."""
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.tree import DecisionTreeRegressor, plot_tree

from .. import config as C
from . import base

KEY = "decision_tree"
NAME = C.MODEL_NAMES[KEY]
PARTICIPANT = "Participant 1"
DESCRIPTION = ("Learns a tree of yes/no questions about the property (e.g. 'area <= 9.5 marla?'). "
               "Each leaf holds a typical price. Easy to read and explain, but a single deep tree "
               "can over-fit.")

PARAM_GRID = {
    "regressor__model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
    "regressor__model__min_samples_split": [2, 5, 10, 20],
    "regressor__model__min_samples_leaf": [1, 2, 5, 10],
}
QUICK_GRID = {
    "regressor__model__max_depth": [4, 8],
    "regressor__model__min_samples_split": [2, 10],
    "regressor__model__min_samples_leaf": [2, 5],
}


def train(X_train, y_train, quick=False, seed=C.RANDOM_STATE):
    """Grid-search max_depth / min_samples_split / min_samples_leaf with 5-fold CV (train only)."""
    start = time.time()
    est = base.make_model(DecisionTreeRegressor(random_state=seed), scale=False)
    search = GridSearchCV(est, QUICK_GRID if quick else PARAM_GRID, cv=KFold(5, shuffle=True, random_state=seed),
                          scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    res = pd.DataFrame(search.cv_results_)
    tuning = pd.DataFrame({
        "max_depth": res["param_regressor__model__max_depth"].astype(str),
        "min_samples_split": res["param_regressor__model__min_samples_split"],
        "min_samples_leaf": res["param_regressor__model__min_samples_leaf"],
        "cv_rmse_pkr": -res["mean_test_score"],
    }).sort_values("cv_rmse_pkr").reset_index(drop=True)
    return {
        "model": search.best_estimator_,
        "best_params": {k.split("__")[-1]: (None if v is None else int(v)) for k, v in search.best_params_.items()},
        "cv_rmse": float(-search.best_score_),
        "tuning_table": tuning,
        "train_seconds": time.time() - start,
    }


# ------------------------------------------------------------------ introspection
def tree_of(model):
    return base.get_estimator(model)


def info(model) -> dict:
    t = tree_of(model).tree_
    return {"depth": int(t.max_depth), "n_leaves": int(t.n_leaves), "n_nodes": int(t.node_count)}


def feature_importance(model) -> pd.DataFrame:
    names = base.transformed_feature_names(model)
    return base.aggregate_importance(names, tree_of(model).feature_importances_)


def _price(value_log: float) -> float:
    return float(np.expm1(value_log))


def tree_text(model, max_depth: int = 4) -> str:
    """Readable IF/ELSE rules for the top `max_depth` levels (prices in PKR million)."""
    tree = tree_of(model).tree_
    names = base.transformed_feature_names(model)
    lines = []

    def walk(node, depth):
        pad = "|   " * depth
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:
            lines.append(f"{pad}-> PRICE ~ PKR {_price(tree.value[node][0][0]) / 1e6:,.1f}M  (n={tree.n_node_samples[node]})")
            return
        if depth >= max_depth:
            lines.append(f"{pad}... {tree.n_node_samples[node]} houses, typical PKR "
                         f"{_price(tree.value[node][0][0]) / 1e6:,.1f}M (deeper splits hidden)")
            return
        f, thr = names[tree.feature[node]], tree.threshold[node]
        lines.append(f"{pad}IF {base.describe_split(f, thr, True)}:")
        walk(left, depth + 1)
        lines.append(f"{pad}ELSE ({base.describe_split(f, thr, False)}):")
        walk(right, depth + 1)

    walk(0, 0)
    return "\n".join(lines)


def explain_prediction(model, X_row: pd.DataFrame) -> dict:
    """Decision path followed by one property, as readable conditions."""
    prep, tree_model = base.get_prep(model), tree_of(model)
    names = base.transformed_feature_names(model)
    Xt = prep.transform(X_row)
    path = tree_model.decision_path(Xt).indices
    tree = tree_model.tree_
    steps = []
    for node in path:
        if tree.children_left[node] == tree.children_right[node]:
            continue
        f, thr = names[tree.feature[node]], tree.threshold[node]
        val = Xt[0, tree.feature[node]]
        steps.append(base.describe_split(f, thr, bool(val <= thr), val if f.split("__")[0] in ("num", "ord") else None))
    leaf = path[-1]
    return {"steps": steps, "leaf_samples": int(tree.n_node_samples[leaf]),
            "leaf_price": _price(tree.value[leaf][0][0])}


def plot_tree_figure(model, display_depth: int = 3, path=None):
    """Matplotlib figure of the top of the tree, with node values shown in PKR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [base.readable_name(n) for n in base.transformed_feature_names(model)]
    fig, ax = plt.subplots(figsize=(26, 11))
    texts = plot_tree(tree_of(model), feature_names=names, max_depth=display_depth, filled=True,
                      rounded=True, fontsize=9, precision=1, impurity=False, ax=ax)
    for t in texts:
        s = t.get_text()
        m = re.search(r"value = (-?[\d.]+(?:e[+-]?\d+)?)", s)
        if m:
            price_m = np.expm1(float(m.group(1))) / 1e6
            s = s.replace(m.group(0), f"typical price = PKR {price_m:,.1f}M")
            t.set_text(s)
    ax.set_title(f"{NAME} - top {display_depth} levels (full tree depth {info(model)['depth']})", fontsize=16)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
