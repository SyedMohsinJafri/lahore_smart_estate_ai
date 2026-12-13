"""Interactive Plotly figures used by the Streamlit app (and optional HTML EDA export)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import config as C

MODEL_COLORS = {"decision_tree": "#2a9d8f", "linear_regression": "#e9c46a", "random_forest": "#e76f51"}


def _m(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["price_million"] = d[C.TARGET] / 1e6
    return d


def eda_figures(clean: pd.DataFrame) -> dict:
    d = _m(clean)
    avg = d.groupby("society", as_index=False)["price_million"].mean().sort_values("price_million")
    return {
        "price_distribution": px.histogram(d, x="price_million", nbins=60, title="House price distribution",
                                           labels={"price_million": "Price (PKR million)"}),
        "avg_price_by_society": px.bar(avg, x="price_million", y="society", orientation="h",
                                       title="Average price by society",
                                       labels={"price_million": "Average price (PKR million)", "society": ""}),
        "area_vs_price": px.scatter(d, x="area_marla", y="price_million", color="society", opacity=.6,
                                    title="Area vs price", labels={"area_marla": "Area (Marla)",
                                                                  "price_million": "Price (PKR million)"}),
        "location_comparison": px.box(d, x="society", y="price_million", title="Location-wise price comparison",
                                      labels={"price_million": "Price (PKR million)", "society": ""}),
    }


def price_histogram(df):
    return eda_figures(df)["price_distribution"]


def society_bar(df):
    return eda_figures(df)["avg_price_by_society"]


def area_scatter(df):
    return eda_figures(df)["area_vs_price"]


def location_box(df):
    return eda_figures(df)["location_comparison"]


def size_box(df):
    d = _m(df)
    d["plot_size"] = d["area_marla"].round().astype(int).astype(str) + " Marla"
    order = sorted(d["plot_size"].unique(), key=lambda s: int(s.split()[0]))
    return px.box(d, x="plot_size", y="price_million", category_orders={"plot_size": order},
                  title="Property size comparison", labels={"price_million": "Price (PKR million)", "plot_size": ""})


def price_per_marla_bar(df):
    d = _m(df)
    d["ppm"] = d["price_million"] / d["area_marla"]
    g = d.groupby("society", as_index=False)["ppm"].median().sort_values("ppm", ascending=False)
    return px.bar(g, x="society", y="ppm", title="Median price per Marla by society",
                  labels={"ppm": "PKR million per Marla", "society": ""})


def society_treemap(df):
    d = _m(df)
    g = d.groupby("society").agg(count=("price_million", "size"), avg=("price_million", "mean")).reset_index()
    return px.treemap(g, path=["society"], values="count", color="avg", color_continuous_scale="Tealrose",
                      title="Listings (size) and average price (colour) by society",
                      labels={"avg": "Avg price (PKR M)"})


def property_type_box(df):
    d = _m(df)
    return px.box(d, x="property_type", y="price_million", title="Property type comparison",
                  labels={"price_million": "Price (PKR million)", "property_type": ""})


def correlation_heatmap(df):
    cols = ["price_pkr", "area_marla", "covered_area_sqft", "bedrooms", "bathrooms", "floors", "house_age",
            "garage", "servant_quarter", "gas"]
    corr = df[cols].corr().round(2)
    return px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title="Correlation heatmap")


def importance_bar(df: pd.DataFrame, title: str, color: str, top: int = 12):
    d = df.head(top).iloc[::-1]
    err = d["std"] if "std" in d.columns else None
    fig = go.Figure(go.Bar(x=d.iloc[:, 1], y=d["feature"], orientation="h", marker_color=color,
                           error_x=dict(type="data", array=err) if err is not None else None))
    fig.update_layout(title=title, xaxis_title="importance", yaxis_title="", height=420,
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


def actual_vs_predicted(pred_df: pd.DataFrame, key: str):
    d = pd.DataFrame({"Actual (PKR M)": pred_df["actual"] / 1e6, "Predicted (PKR M)": pred_df[key] / 1e6,
                      "Society": pred_df["society"]})
    fig = px.scatter(d, x="Actual (PKR M)", y="Predicted (PKR M)", color="Society", opacity=.55,
                     title=f"Actual vs predicted - {C.MODEL_NAMES[key]}")
    lim = float(max(d["Actual (PKR M)"].max(), d["Predicted (PKR M)"].max()))
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color="black", dash="dash"),
                             name="perfect prediction"))
    return fig


def metric_bars(metrics: dict):
    """Grouped bar: MAE and RMSE (PKR million) per model."""
    rows = []
    for k, v in metrics["models"].items():
        rows.append({"Model": v["name"], "Metric": "MAE", "PKR million": v["test"]["MAE"] / 1e6})
        rows.append({"Model": v["name"], "Metric": "RMSE", "PKR million": v["test"]["RMSE"] / 1e6})
    return px.bar(pd.DataFrame(rows), x="Metric", y="PKR million", color="Model", barmode="group",
                  title="Error comparison (lower is better)")


def r2_bar(metrics: dict):
    d = pd.DataFrame({"Model": [v["name"] for v in metrics["models"].values()],
                      "R²": [v["test"]["R2"] for v in metrics["models"].values()]})
    fig = px.bar(d, x="Model", y="R²", color="Model", title="R² score (higher is better)", text_auto=".4f")
    fig.update_layout(showlegend=False, yaxis_range=[0, 1.05])
    return fig


def tree_prediction_hist(preds_pkr, ensemble_pkr: float):
    fig = px.histogram(x=preds_pkr / 1e6, nbins=30, title="Prediction of each individual tree in the forest",
                       labels={"x": "Predicted price (PKR million)"})
    fig.add_vline(x=ensemble_pkr / 1e6, line_dash="dash", line_color="black",
                  annotation_text="forest prediction")
    return fig


def contribution_bar(df: pd.DataFrame):
    d = df.head(10).iloc[::-1]
    return px.bar(d, x="effect_on_price_pct", y="feature", orientation="h",
                  color=d["effect_on_price_pct"] >= 0, color_discrete_map={True: "#2a9d8f", False: "#e76f51"},
                  title="How each feature moves THIS prediction (% vs baseline)",
                  labels={"effect_on_price_pct": "effect on price (%)", "feature": ""}).update_layout(showlegend=False)
