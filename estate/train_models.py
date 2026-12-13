"""Train, evaluate, compare and persist all three models independently."""
import json
import time

import joblib
import pandas as pd

from . import config as C
from . import evaluation as E
from .models import REGISTRY
from .preprocessing import clean_data, load_raw_data, split_data


def train_all(quick: bool = False, log=print) -> dict:
    C.ensure_dirs()
    raw, source = load_raw_data()
    clean, report = clean_data(raw)
    clean.to_csv(C.CLEANED_PATH, index=False)
    log(f"[data] {source}: {report['raw_rows']} raw rows -> {report['clean_rows']} clean rows")

    X_train, X_test, y_train, y_test = split_data(clean)
    log(f"[split] train={len(X_train)} test={len(X_test)} (same split for all three models)")

    results, preds = {}, pd.DataFrame({"actual": y_test.values}, index=range(len(y_test)))
    for key, mod in REGISTRY.items():
        log(f"[train] {mod.NAME} ...")
        out = mod.train(X_train, y_train, quick=quick)
        model = out["model"]
        pred_test, pred_train = model.predict(X_test), model.predict(X_train)
        results[key] = {
            "name": mod.NAME,
            "test": E.evaluate(y_test, pred_test),
            "train": E.evaluate(y_train, pred_train),
            "cv_rmse": out["cv_rmse"],
            "best_params": out["best_params"],
            "train_seconds": round(out["train_seconds"], 2),
        }
        preds[key] = pred_test
        joblib.dump(model, C.MODEL_DIR / f"{key}.joblib", compress=3)
        if out["tuning_table"] is not None:
            out["tuning_table"].head(25).to_csv(C.METRICS_DIR / f"{key}_tuning.csv", index=False)
        t = results[key]["test"]
        log(f"        test MAE={t['MAE']/1e6:.2f}M RMSE={t['RMSE']/1e6:.2f}M R2={t['R2']:.4f} "
            f"| best params: {out['best_params']}")

    for col in ["society", "property_type", "area_marla", "bedrooms", "bathrooms"]:
        preds[col] = X_test[col].values
    preds.to_csv(C.PREDICTIONS_PATH, index=False)

    best_key = min(results, key=lambda k: results[k]["test"]["RMSE"])
    summary = {
        "source": source,
        "is_synthetic": "SYNTHETIC" in source,
        "cleaning_report": report,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "models": results,
        "best_model": best_key,
        "best_model_name": C.MODEL_NAMES[best_key],
        "selection_rule": "lowest test RMSE",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    C.METRICS_PATH.write_text(json.dumps(summary, indent=2, default=str))

    make_figures(summary, preds, X_test, y_test, log)
    log(f"[done] best model by test RMSE: {summary['best_model_name']}")
    return summary


def make_figures(summary, preds, X_test, y_test, log=print):
    from .models import decision_tree as dt, linear_regression as lr, random_forest as rf

    models = {k: joblib.load(C.MODEL_DIR / f"{k}.joblib") for k in C.MODEL_KEYS}
    for key in C.MODEL_KEYS:
        E.actual_vs_predicted(preds["actual"], preds[key], key, C.FIG_DIR / f"actual_vs_predicted_{key}.png")
    mdf = pd.DataFrame({v["name"]: v["test"] for v in summary["models"].values()}).T
    E.comparison_chart(mdf, C.FIG_DIR / "model_comparison.png")
    E.error_analysis(preds, C.FIG_DIR / "error_analysis.png")
    dt.plot_tree_figure(models["decision_tree"], 3, C.FIG_DIR / "decision_tree.png")
    E.importance_chart(dt.feature_importance(models["decision_tree"]), "Decision Tree - feature importance",
                       C.FIG_DIR / "feature_importance_decision_tree.png", E.COLORS["decision_tree"])
    E.importance_chart(rf.feature_importance(models["random_forest"]), "Random Forest - feature importance",
                       C.FIG_DIR / "feature_importance_random_forest.png", E.COLORS["random_forest"], xerr=True)
    lr.plot_relationship(models["linear_regression"], X_test, y_test, C.FIG_DIR / "linear_regression_relationship.png")
    log(f"[figures] saved to {C.FIG_DIR}")
