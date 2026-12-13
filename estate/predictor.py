"""Loading saved models, validating user input, predicting and explaining."""
import json

import joblib
import pandas as pd

from . import config as C
from .models import REGISTRY
from .preprocessing import prepare_features

DEFAULT_INPUT = {
    "society": "DHA Lahore", "area_value": 10.0, "area_unit": "Marla", "covered_area_sqft": 2800.0,
    "bedrooms": 5, "bathrooms": 5, "floors": 2, "house_age": 3, "property_type": "House",
    "condition": "Good", "furnishing": "Unfurnished", "garage": 1, "servant_quarter": 0,
    "electricity": 1, "gas": 1,
}


def models_ready() -> bool:
    return C.METRICS_PATH.exists() and all((C.MODEL_DIR / f"{k}.joblib").exists() for k in C.MODEL_KEYS)


def load_models() -> dict:
    missing = [k for k in C.MODEL_KEYS if not (C.MODEL_DIR / f"{k}.joblib").exists()]
    if missing:
        raise FileNotFoundError(f"Trained models not found ({', '.join(missing)}). Run: python run_pipeline.py")
    return {k: joblib.load(C.MODEL_DIR / f"{k}.joblib") for k in C.MODEL_KEYS}


def load_metrics() -> dict:
    if not C.METRICS_PATH.exists():
        raise FileNotFoundError("metrics.json not found. Run: python run_pipeline.py")
    return json.loads(C.METRICS_PATH.read_text())


def known_societies() -> list:
    return list(C.SOCIETIES)


# ------------------------------------------------------------------ validation
def validate_input(inp: dict) -> dict:
    """Return a cleaned copy of the input or raise ValueError listing every problem."""
    errors, d = [], dict(inp)

    def num(name, lo, hi, label, integer=False):
        try:
            v = float(d.get(name))
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            return
        if not (lo <= v <= hi):
            errors.append(f"{label} must be between {lo:g} and {hi:g}.")
        d[name] = int(round(v)) if integer else v

    def choice(name, options, label):
        if d.get(name) not in options:
            errors.append(f"{label} must be one of: {', '.join(options)}.")

    choice("society", C.SOCIETIES, "Society")
    choice("area_unit", C.AREA_UNITS, "Area unit")
    choice("property_type", C.PROPERTY_TYPES, "Property type")
    choice("condition", C.CONDITIONS, "Property condition")
    choice("furnishing", C.FURNISHING, "Furnishing status")
    if d.get("area_unit") == "Kanal":
        num("area_value", 0.2, 10, "Area (Kanal)")
    else:
        num("area_value", 1, 200, "Area (Marla)")
    num("covered_area_sqft", 100, 50000, "Covered area (sq ft)")
    num("bedrooms", 1, 15, "Bedrooms", True)
    num("bathrooms", 1, 15, "Bathrooms", True)
    num("floors", 1, 6, "Floors", True)
    num("house_age", 0, 100, "House age (years)", True)
    for b in C.BINARY_RAW:
        d[b] = 1 if d.get(b) in (1, True, "Yes", "yes", 1.0) else 0

    if not errors:
        area_marla = d["area_value"] * (C.KANAL_IN_MARLA if d["area_unit"] == "Kanal" else 1)
        sqft = area_marla * C.MARLA_SQFT
        if d["covered_area_sqft"] > 4 * sqft:
            errors.append(f"Covered area ({d['covered_area_sqft']:,.0f} sq ft) is more than 4x the plot area "
                          f"({sqft:,.0f} sq ft). Please check the values.")
        if d["covered_area_sqft"] < 0.15 * sqft:
            errors.append("Covered area is unrealistically small compared with the plot area.")
    if errors:
        raise ValueError("\n".join(errors))
    return d


def input_to_features(inp: dict) -> pd.DataFrame:
    return prepare_features(pd.DataFrame([validate_input(inp)]))


# ------------------------------------------------------------------ prediction
def predict(model, inp: dict) -> float:
    return float(model.predict(input_to_features(inp))[0])


def predict_all(models: dict, inp: dict) -> dict:
    X = input_to_features(inp)
    return {k: float(m.predict(X)[0]) for k, m in models.items()}


def explain(key: str, model, inp: dict):
    """Model-specific explanation for one property (see each model module)."""
    return REGISTRY[key].explain_prediction(model, input_to_features(inp))


def top_features(key: str, model, n: int = 8) -> pd.DataFrame:
    """Global feature influence for the selected model (feature, importance)."""
    return REGISTRY[key].feature_importance(model).head(n)


# ------------------------------------------------------------------ formatting
def price_formats(price: float) -> dict:
    crore, lakh = price / 1e7, price / 1e5
    cr_whole = int(price // 1e7)
    lakh_rem = (price - cr_whole * 1e7) / 1e5
    mixed = (f"{cr_whole} Crore {lakh_rem:,.0f} Lakh" if cr_whole else f"{lakh_rem:,.1f} Lakh")
    return {"pkr": f"PKR {price:,.0f}", "lakh": f"{lakh:,.2f} Lakh", "crore": f"{crore:,.3f} Crore", "mixed": mixed}
