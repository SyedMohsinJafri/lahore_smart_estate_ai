"""Exploratory data analysis: static Matplotlib/Seaborn figures (PNG) and, when Plotly is
installed, interactive HTML versions. The Streamlit app uses estate.viz_plotly directly."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as C

sns.set_theme(style="whitegrid")


def _m(df):
    d = df.copy()
    d["price_million"] = d[C.TARGET] / 1e6
    return d


def run_eda(clean: pd.DataFrame, out_dir=C.FIG_DIR) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _m(clean)
    saved = []

    def save(fig, name):
        p = out_dir / f"eda_{name}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=110)
        plt.close(fig)
        saved.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["price_million"], bins=60, kde=True, ax=ax, color="#2a9d8f")
    ax.set(title="House price distribution", xlabel="Price (PKR million)")
    save(fig, "price_distribution")

    order = df.groupby("society")["price_million"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=order.values, y=order.index, ax=ax, color="#264653")
    ax.set(title="Average price by society", xlabel="Average price (PKR million)", ylabel="")
    save(fig, "avg_price_by_society")

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df, x="area_marla", y="price_million", hue="society", s=18, alpha=.6, ax=ax, legend=False)
    ax.set(title="Area vs price", xlabel="Area (Marla)", ylabel="Price (PKR million)")
    save(fig, "area_vs_price")

    for col, name in [("bedrooms", "bedrooms_vs_price"), ("bathrooms", "bathrooms_vs_price")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(data=df.dropna(subset=[col]), x=col, y="price_million", ax=ax, color="#8ab17d")
        ax.set(title=f"{col.capitalize()} vs price", ylabel="Price (PKR million)")
        save(fig, name)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x="property_type", y="price_million", order=C.PROPERTY_TYPES, ax=ax, color="#e9c46a")
    ax.set(title="Property type comparison", xlabel="", ylabel="Price (PKR million)")
    save(fig, "property_type")

    num = df[["price_million", "area_marla", "covered_area_sqft", "bedrooms", "bathrooms", "floors", "house_age",
              "garage", "servant_quarter", "gas", "electricity"]].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(num, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation heatmap")
    save(fig, "correlation_heatmap")

    order = df.groupby("society")["price_million"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df, x="society", y="price_million", order=order, ax=ax, color="#f4a261")
    ax.set(title="Location-wise price comparison", xlabel="", ylabel="Price (PKR million)")
    ax.tick_params(axis="x", rotation=45)
    save(fig, "location_comparison")

    try:  # interactive copies if Plotly is available
        from . import viz_plotly
        for name, fig in viz_plotly.eda_figures(clean).items():
            fig.write_html(out_dir / f"eda_{name}_interactive.html", include_plotlyjs="cdn")
    except ImportError:
        pass
    return saved
