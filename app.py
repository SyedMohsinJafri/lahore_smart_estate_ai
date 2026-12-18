"""Lahore Smart Estate AI - Streamlit application.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from estate import config as C
from estate import predictor as P
from estate import viz_plotly as V
from estate.models import MODEL_NAMES, NAME_TO_KEY, REGISTRY
from estate.models import decision_tree as DT, linear_regression as LR, random_forest as RF

st.set_page_config(page_title="Lahore Smart Estate AI", page_icon="🏡", layout="wide")
st.markdown("""
<style>
.stApp {background:#f4f1e9; color:#202a35;}
.block-container {padding-top:2rem; padding-bottom:3rem; max-width:1500px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#121d2b 0%,#1b2938 100%); border-right:1px solid #b89a5a;}
[data-testid="stSidebar"] * {color:#f4f0e7;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#d7d2c8;}
[data-testid="stSidebar"] hr {border-color:rgba(207,177,112,.3);}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#c8c0b1;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.45rem .55rem; border-radius:8px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:rgba(213,182,110,.12);}
[data-testid="stSidebar"] [data-testid="stRadio"] input {accent-color:#d5b66e;}
.sidebar-brand {padding:.6rem 0 1.1rem; border-bottom:1px solid rgba(207,177,112,.35); margin-bottom:1.2rem;}
.sidebar-brand .brand-mark {font-size:.72rem; color:#d5b66e; letter-spacing:.22em; text-transform:uppercase;}
.sidebar-brand h2 {margin:.45rem 0 .2rem; color:#fff; font-family:Georgia,serif; font-size:1.4rem; font-weight:500;}
.sidebar-brand p {margin:0; color:#c8c0b1; font-size:.78rem;}
.hero {background:linear-gradient(115deg,#142130 0%,#24394a 68%,#30473f 100%); color:#f8f5ed;
       padding:2rem 2.2rem; border-radius:16px; margin-bottom:1.35rem;
       border:1px solid rgba(207,177,112,.65); box-shadow:0 12px 30px rgba(20,33,48,.15);}
.hero h1 {margin:0; font-family:Georgia,serif; font-size:2.35rem; font-weight:500; color:#f8f5ed; letter-spacing:.01em;}
.hero p {margin:.55rem 0 0; color:#e0d9ca; font-size:.98rem;}
.hero .eyebrow {color:#d5b66e; font-size:.7rem; font-weight:700; letter-spacing:.2em; text-transform:uppercase;}
.card {background:#fffdfa; border:1px solid #e3dccb; border-radius:14px; padding:1.2rem; height:100%;
       box-shadow:0 5px 16px rgba(31,42,53,.05);}
.price {font-size:2.2rem; font-weight:700; color:#98783c;}
h1, h2, h3 {font-family:Georgia,serif; color:#1e2b38;}
[data-testid="stMetric"] {background:#fffdfa; border:1px solid #e4ddcf; padding:1rem 1.1rem; border-radius:12px;
                          box-shadow:0 4px 14px rgba(31,42,53,.04);}
[data-testid="stMetricLabel"] {color:#69727a;}
[data-testid="stMetricValue"] {color:#1e2b38;}
.stButton > button, [data-testid="stFormSubmitButton"] button {background:#1d3040; color:#f8f5ed; border:1px solid #b89a5a;
       border-radius:9px; transition:all .2s ease;}
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {background:#98783c; color:white; border-color:#98783c;}
[data-testid="stAlert"] {border-radius:10px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data / model loading
def ensure_artifacts():
    """Train automatically on first launch (or if saved models can't be loaded)."""
    if not P.models_ready():
        with st.spinner("First run: training the models with memory-light settings..."):
            from estate.train_models import train_all
            train_all(quick=True)
    try:
        return P.load_models()
    except Exception:  # e.g. scikit-learn version changed -> retrain
        with st.spinner("Saved models are incompatible - retraining with memory-light settings..."):
            from estate.train_models import train_all
            train_all(quick=True)
        return P.load_models()


@st.cache_resource(show_spinner=False)
def get_models():
    return ensure_artifacts()


@st.cache_data(show_spinner=False)
def get_data():
    return pd.read_csv(C.CLEANED_PATH)


@st.cache_data(show_spinner=False)
def get_metrics():
    return P.load_metrics()


@st.cache_data(show_spinner=False)
def get_predictions():
    return pd.read_csv(C.PREDICTIONS_PATH)


models = get_models()
data, metrics, preds = get_data(), get_metrics(), get_predictions()
best_key = metrics["best_model"]


def lakh_crore_m(x):
    return f"PKR {x/1e7:,.2f} Cr"


def sample_input():
    return st.session_state.get("last_input", P.DEFAULT_INPUT)


def metric_row(key):
    t = metrics["models"][key]["test"]
    c = st.columns(5)
    c[0].metric("MAE", f"PKR {t['MAE']/1e6:,.2f} M")
    c[1].metric("MSE", f"{t['MSE']/1e12:,.1f} ×10¹²")
    c[2].metric("RMSE", f"PKR {t['RMSE']/1e6:,.2f} M")
    c[3].metric("R² score", f"{t['R2']:.4f}")
    c[4].metric("MAPE", f"{t['MAPE_pct']:.1f} %")


def show_img(name, caption=None):
    p = C.FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown(
    '<div class="sidebar-brand"><div class="brand-mark">Lahore · Pakistan</div>'
    '<h2>Smart Estate AI</h2><p>Property intelligence, refined.</p></div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("EXPLORE")
page = st.sidebar.radio("Choose a section", [
    "Dashboard", "House Price Prediction", "Model Comparison", "Decision Tree Analysis",
    "Linear Regression Analysis", "Random Forest Analysis", "Market Analytics"],
    label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption(f"Data: {metrics['source']}")
if metrics["is_synthetic"]:
    st.sidebar.warning("Synthetic demo data - prices are NOT real market values.")

st.markdown('<div class="hero"><div class="eyebrow">Real estate intelligence · Lahore</div>'
            '<h1>Lahore Smart Estate AI</h1><p>Thoughtful property insights powered by three complementary '
            'regression models.</p></div>',
            unsafe_allow_html=True)
if metrics["is_synthetic"]:
    st.warning("⚠️ This application is currently running on a **synthetic dataset** created for development and "
               "testing. Predictions illustrate the machine-learning workflow and are **not real market valuations**. "
               "Place a real CSV at `data/lahore_houses.csv` and run `python run_pipeline.py` to use real data.")

# ================================================================== A. Dashboard
if page == "Dashboard":
    c = st.columns(3)
    c[0].metric("Total properties", f"{len(data):,}")
    c[1].metric("Housing societies", data["society"].nunique())
    c[2].metric("Average price", f"PKR {data[C.TARGET].mean()/1e7:,.2f} Cr")
    c = st.columns(2)
    c[0].metric("Highest price", f"PKR {data[C.TARGET].max()/1e7:,.2f} Cr")
    c[1].metric("Lowest price", f"PKR {data[C.TARGET].min()/1e7:,.2f} Cr")
    st.caption("Counts are after cleaning (duplicates, missing targets and outliers removed).")

    st.subheader("Available housing societies")
    st.write(", ".join(sorted(data["society"].unique())))

    st.subheader("The three regression models")
    cols = st.columns(3)
    for col, (key, mod) in zip(cols, REGISTRY.items()):
        t = metrics["models"][key]["test"]
        with col:
            st.markdown(f"<div class='card'><b>{mod.PARTICIPANT}</b><h4>{mod.NAME}</h4><p>{mod.DESCRIPTION}</p>"
                        f"<p><b>R²:</b> {t['R2']:.4f} &nbsp; <b>RMSE:</b> PKR {t['RMSE']/1e6:,.2f} M</p></div>",
                        unsafe_allow_html=True)
    st.success(f"Best model on the test set (lowest RMSE): **{metrics['best_model_name']}**")
    with st.expander("Data cleaning report"):
        st.json(metrics["cleaning_report"])

# ================================================================== B. Prediction
elif page == "House Price Prediction":
    st.header("House Price Prediction")
    d0 = sample_input()
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        society = c1.selectbox("Society / location", C.SOCIETIES, index=C.SOCIETIES.index(d0["society"]))
        area_unit = c2.selectbox("Area unit", C.AREA_UNITS, index=C.AREA_UNITS.index(d0["area_unit"]))
        area_value = c3.number_input("Area", min_value=0.1, max_value=200.0, value=float(d0["area_value"]), step=0.5)
        covered = c1.number_input("Covered area (sq ft)", 100.0, 50000.0, float(d0["covered_area_sqft"]), 50.0)
        bedrooms = c2.number_input("Bedrooms", 1, 15, int(d0["bedrooms"]))
        bathrooms = c3.number_input("Bathrooms", 1, 15, int(d0["bathrooms"]))
        floors = c1.number_input("Floors", 1, 6, int(d0["floors"]))
        age = c2.number_input("House age (years)", 0, 100, int(d0["house_age"]))
        ptype = c3.selectbox("Property type", C.PROPERTY_TYPES, index=C.PROPERTY_TYPES.index(d0["property_type"]))
        cond = c1.selectbox("Property condition", C.CONDITIONS, index=C.CONDITIONS.index(d0["condition"]))
        furn = c2.selectbox("Furnishing status", C.FURNISHING, index=C.FURNISHING.index(d0["furnishing"]))
        model_name = c3.selectbox("Regression algorithm", MODEL_NAMES)
        g1, g2, g3, g4 = st.columns(4)
        garage = g1.checkbox("Garage", bool(d0["garage"]))
        servant = g2.checkbox("Servant quarter", bool(d0["servant_quarter"]))
        elec = g3.checkbox("Electricity", bool(d0["electricity"]))
        gas = g4.checkbox("Gas", bool(d0["gas"]))
        go_btn = st.form_submit_button("Predict House Price", type="primary")

    if go_btn:
        raw = {"society": society, "area_value": area_value, "area_unit": area_unit, "covered_area_sqft": covered,
               "bedrooms": bedrooms, "bathrooms": bathrooms, "floors": floors, "house_age": age,
               "property_type": ptype, "condition": cond, "furnishing": furn, "garage": int(garage),
               "servant_quarter": int(servant), "electricity": int(elec), "gas": int(gas)}
        try:
            inp = P.validate_input(raw)
            st.session_state["last_input"] = inp
            key = NAME_TO_KEY[model_name]
            price = P.predict(models[key], inp)
            fm = P.price_formats(price)
            st.subheader("Prediction result")
            st.markdown(f"<div class='card'><div>Predicted price</div><div class='price'>{fm['pkr']}</div>"
                        f"<div>{fm['lakh']} &nbsp;|&nbsp; {fm['crore']} &nbsp;|&nbsp; <b>{fm['mixed']}</b></div>"
                        f"<div style='margin-top:.5rem'>Algorithm: <b>{model_name}</b></div></div>",
                        unsafe_allow_html=True)
            if metrics["is_synthetic"]:
                st.caption("Estimate learned from synthetic demo data - not a real market valuation.")
            rmse = metrics["models"][key]["test"]["RMSE"]
            st.caption(f"Typical error of this model on unseen test houses: about PKR {rmse/1e6:,.1f} M (RMSE).")

            st.subheader("Important features affecting the prediction")
            mod = REGISTRY[key]
            expl = P.explain(key, models[key], inp)
            if key == DT.KEY:
                st.markdown("**Decision path for this property:**")
                for i, s in enumerate(expl["steps"], 1):
                    st.write(f"{i}. {s}")
                st.write(f"→ Leaf reached with {expl['leaf_samples']} training houses; typical price "
                         f"PKR {expl['leaf_price']/1e6:,.1f} M")
                st.plotly_chart(V.importance_bar(DT.feature_importance(models[key]), "Overall feature importance",
                                                 V.MODEL_COLORS[key]), use_container_width=True)
            elif key == LR.KEY:
                st.plotly_chart(V.contribution_bar(expl), use_container_width=True)
                st.dataframe(expl.round(3), use_container_width=True, hide_index=True)
            else:
                st.plotly_chart(V.importance_bar(RF.feature_importance(models[key]), "Overall feature importance",
                                                 V.MODEL_COLORS[key]), use_container_width=True)
                st.write(f"{expl['n_trees']} trees voted. Range: PKR {expl['min']/1e6:,.1f} M – "
                         f"{expl['max']/1e6:,.1f} M, median PKR {expl['median']/1e6:,.1f} M.")
                st.plotly_chart(V.tree_prediction_hist(expl["tree_predictions"], price), use_container_width=True)

            st.subheader("Same property, all three algorithms")
            allp = P.predict_all(models, inp)
            st.dataframe(pd.DataFrame({
                "Algorithm": [C.MODEL_NAMES[k] for k in allp],
                "Predicted price (PKR)": [f"{v:,.0f}" for v in allp.values()],
                "Lakh": [f"{v/1e5:,.2f}" for v in allp.values()],
                "Crore": [f"{v/1e7:,.3f}" for v in allp.values()]}), use_container_width=True, hide_index=True)
        except ValueError as e:
            for line in str(e).splitlines():
                st.error(line)
        except Exception as e:  # keep the app alive on unexpected errors
            st.error(f"Prediction failed: {e}")

# ================================================================== C. Comparison
elif page == "Model Comparison":
    st.header("Model Comparison")
    st.caption("All three models: same cleaned data, same train/test split, same preprocessing features, "
               "evaluated on the same held-out test set.")
    rows = []
    for k, v in metrics["models"].items():
        t, tr = v["test"], v["train"]
        rows.append({"Model": v["name"], "MAE (PKR)": round(t["MAE"]), "MSE": f"{t['MSE']:.3e}",
                     "RMSE (PKR)": round(t["RMSE"]), "R² (test)": round(t["R2"], 4),
                     "R² (train)": round(tr["R2"], 4), "CV RMSE (PKR)": round(v["cv_rmse"]),
                     "Train time (s)": v["train_seconds"]})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.success(f"🏆 Best-performing model ({metrics['selection_rule']}): **{metrics['best_model_name']}**. "
               "All three models remain available in the prediction page.")
    if metrics["is_synthetic"]:
        st.info("Rankings reflect the synthetic data's pricing formula; results on real data may differ.")
    a, b = st.columns(2)
    a.plotly_chart(V.metric_bars(metrics), use_container_width=True)
    b.plotly_chart(V.r2_bar(metrics), use_container_width=True)
    st.subheader("Actual vs predicted")
    cols = st.columns(3)
    for col, k in zip(cols, C.MODEL_KEYS):
        col.plotly_chart(V.actual_vs_predicted(preds, k), use_container_width=True)
    st.subheader("Prediction error analysis")
    show_img("error_analysis.png")

# ================================================================== D. Decision tree
elif page == "Decision Tree Analysis":
    st.header("Decision Tree Analysis  ·  Participant 1 (primary algorithm)")
    st.write(DT.DESCRIPTION)
    m = models[DT.KEY]
    i = DT.info(m)
    c = st.columns(4)
    c[0].metric("Tree depth", i["depth"])
    c[1].metric("Leaf nodes", f"{i['n_leaves']:,}")
    c[2].metric("Total nodes", f"{i['n_nodes']:,}")
    c[3].metric("Tuned parameters", ", ".join(f"{k}={v}" for k, v in metrics["models"][DT.KEY]["best_params"].items()))
    st.subheader("Performance")
    metric_row(DT.KEY)
    st.subheader("Decision tree visualisation")
    show_img("decision_tree.png", "Top levels shown; the full tree is much deeper. Colour = typical price.")
    st.subheader("Splitting conditions (top levels)")
    depth = st.slider("Levels to show", 1, 6, 3)
    st.code(DT.tree_text(m, depth), language="text")
    st.subheader("Feature importance")
    st.plotly_chart(V.importance_bar(DT.feature_importance(m), "Decision Tree feature importance", V.MODEL_COLORS[DT.KEY], 15),
                    use_container_width=True)
    st.subheader("Prediction explanation")
    inp = sample_input()
    st.caption("Uses the last property entered on the prediction page (or a default DHA house).")
    st.json({k: v for k, v in inp.items()})
    try:
        ex = P.explain(DT.KEY, m, inp)
        for n, s in enumerate(ex["steps"], 1):
            st.write(f"{n}. {s}")
        st.success(f"Leaf price ≈ PKR {ex['leaf_price']:,.0f} (from {ex['leaf_samples']} similar training houses)")
    except ValueError as e:
        st.error(str(e))
    with st.expander("Hyper-parameter tuning results (best 25 by cross-validated RMSE)"):
        p = C.METRICS_DIR / "decision_tree_tuning.csv"
        if p.exists():
            st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)

# ================================================================== E. Linear regression
elif page == "Linear Regression Analysis":
    st.header("Linear Regression Analysis  ·  Participant 2")
    st.write(LR.DESCRIPTION)
    m = models[LR.KEY]
    st.code(LR.equation_text(m), language="text")
    st.subheader("Regression performance")
    metric_row(LR.KEY)
    st.subheader("Regression coefficients")
    st.caption("Numeric features are standardised: the effect is for +1 standard deviation. Category rows "
               "(society, property type) are comparable with each other. Effect % = e^coef − 1.")
    coefs = LR.coefficients(m)
    st.dataframe(coefs.round(4), use_container_width=True, hide_index=True)
    st.subheader("Regression relationships")
    show_img("linear_regression_relationship.png")
    st.plotly_chart(V.actual_vs_predicted(preds, LR.KEY), use_container_width=True)
    st.subheader("Prediction results for a property")
    inp = sample_input()
    try:
        price = P.predict(m, inp)
        st.metric("Predicted price", P.price_formats(price)["pkr"], P.price_formats(price)["mixed"])
        st.plotly_chart(V.contribution_bar(P.explain(LR.KEY, m, inp)), use_container_width=True)
    except ValueError as e:
        st.error(str(e))

# ================================================================== F. Random forest
elif page == "Random Forest Analysis":
    st.header("Random Forest Analysis  ·  Participant 3")
    st.write(RF.DESCRIPTION)
    m = models[RF.KEY]
    i = RF.info(m)
    c = st.columns(4)
    c[0].metric("Number of trees", i["n_trees"])
    c[1].metric("Average tree depth", f"{i['mean_depth']:.1f}")
    c[2].metric("Deepest tree", i["max_depth"])
    c[3].metric("Avg leaves / tree", f"{i['mean_leaves']:.0f}")
    st.caption("Tuned parameters: " + ", ".join(f"{k}={v}" for k, v in metrics["models"][RF.KEY]["best_params"].items()))
    st.subheader("Model performance")
    metric_row(RF.KEY)
    st.subheader("Feature importance")
    st.plotly_chart(V.importance_bar(RF.feature_importance(m), "Random Forest feature importance (± std across trees)",
                                     V.MODEL_COLORS[RF.KEY], 15), use_container_width=True)
    st.subheader("Actual vs predicted")
    st.plotly_chart(V.actual_vs_predicted(preds, RF.KEY), use_container_width=True)
    st.subheader("Many trees, one prediction")
    inp = sample_input()
    try:
        ex = P.explain(RF.KEY, m, inp)
        st.write(f"For the current property, {ex['n_trees']} trees predict between PKR {ex['min']/1e6:,.1f} M and "
                 f"{ex['max']/1e6:,.1f} M; combining them gives **PKR {ex['ensemble']:,.0f}**.")
        st.plotly_chart(V.tree_prediction_hist(ex["tree_predictions"], ex["ensemble"]), use_container_width=True)
    except ValueError as e:
        st.error(str(e))

# ================================================================== G. Market analytics
else:
    st.header("Market Analytics")
    soc = st.multiselect("Societies", sorted(data["society"].unique()), default=sorted(data["society"].unique()))
    lo, hi = float(data[C.TARGET].min() / 1e6), float(data[C.TARGET].max() / 1e6)
    rng = st.slider("Price range (PKR million)", lo, hi, (lo, hi))
    f = data[data["society"].isin(soc) & data[C.TARGET].between(rng[0] * 1e6, rng[1] * 1e6)]
    if f.empty:
        st.warning("No properties match the selected filters.")
    else:
        st.caption(f"{len(f):,} properties selected")
        a, b = st.columns(2)
        a.plotly_chart(V.society_bar(f), use_container_width=True)
        b.plotly_chart(V.price_histogram(f), use_container_width=True)
        a, b = st.columns(2)
        a.plotly_chart(V.size_box(f), use_container_width=True)
        b.plotly_chart(V.price_per_marla_bar(f), use_container_width=True)
        st.plotly_chart(V.area_scatter(f), use_container_width=True)
        st.plotly_chart(V.location_box(f), use_container_width=True)
        a, b = st.columns(2)
        a.plotly_chart(V.society_treemap(f), use_container_width=True)
        b.plotly_chart(V.property_type_box(f), use_container_width=True)
        st.plotly_chart(V.correlation_heatmap(f), use_container_width=True)
