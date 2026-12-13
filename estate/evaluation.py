"""Metrics and static (matplotlib) evaluation figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config as C

COLORS = {"decision_tree": "#2a9d8f", "linear_regression": "#e9c46a", "random_forest": "#e76f51"}


def evaluate(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def actual_vs_predicted(y_true, y_pred, key, path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(np.asarray(y_true) / 1e6, np.asarray(y_pred) / 1e6, s=10, alpha=.45, color=COLORS[key])
    lim = max(np.max(y_true), np.max(y_pred)) / 1e6
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect prediction")
    ax.set_xlabel("Actual price (PKR million)")
    ax.set_ylabel("Predicted price (PKR million)")
    ax.set_title(f"Actual vs predicted - {C.MODEL_NAMES[key]}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def comparison_chart(metrics_df: pd.DataFrame, path):
    """metrics_df index = model name; columns MAE, RMSE, R2."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, col, label in zip(axes, ["MAE", "RMSE", "R2"], ["MAE (PKR million)", "RMSE (PKR million)", "R² score"]):
        vals = metrics_df[col] / (1e6 if col != "R2" else 1)
        bars = ax.bar(range(len(vals)), vals, color=list(COLORS.values()))
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([n.replace(" Regressor", "\nRegressor").replace("Linear ", "Linear\n") for n in vals.index], fontsize=9)
        ax.set_title(label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}" if col == "R2" else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)
    fig.suptitle("Model performance on the held-out test set (lower is better for MAE/RMSE, higher for R²)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def error_analysis(pred_df: pd.DataFrame, path):
    """Residual distribution and residual-vs-actual for all three models."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for j, key in enumerate(C.MODEL_KEYS):
        res = (pred_df[key] - pred_df["actual"]) / 1e6
        axes[0, j].hist(res, bins=50, color=COLORS[key], edgecolor="white")
        axes[0, j].axvline(0, color="k", lw=1)
        axes[0, j].set_title(f"{C.MODEL_NAMES[key]}\nerror distribution")
        axes[0, j].set_xlabel("predicted - actual (PKR million)")
        pct = (pred_df[key] - pred_df["actual"]) / pred_df["actual"] * 100
        axes[1, j].scatter(pred_df["actual"] / 1e6, pct, s=8, alpha=.4, color=COLORS[key])
        axes[1, j].axhline(0, color="k", lw=1)
        axes[1, j].set_xlabel("actual price (PKR million)")
        axes[1, j].set_ylabel("percentage error (%)")
        axes[1, j].set_title("percentage error vs price")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def importance_chart(df: pd.DataFrame, title, path, color, xerr=False, top=15):
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(d["feature"], d["importance"], xerr=d["std"] if xerr and "std" in d else None, color=color)
    ax.set_title(title)
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
