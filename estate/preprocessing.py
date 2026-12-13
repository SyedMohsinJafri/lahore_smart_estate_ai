"""Data loading, cleaning, feature engineering and the shared preprocessing pipeline.

Leakage prevention
------------------
* Everything that LEARNS from data (imputation values, encoders, scalers) lives in a
  scikit-learn ColumnTransformer inside each model pipeline, so it is fitted on the
  training split only (and only on the training folds during cross-validation).
* Row-level steps done before the split (unit conversion, duplicate removal, dropping
  rows without a price, outlier removal) use no statistics shared with the test set
  for modelling; they only remove invalid rows. Outliers are detected per society
  using the target's price-per-marla, which is used ONLY to drop rows and is never
  a model feature.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C
from .data_generator import write_synthetic_csv


# --------------------------------------------------------------------------- loading
def load_raw_data():
    """Return (dataframe, source_label). Real CSV wins; otherwise the synthetic one."""
    if C.REAL_DATASET_PATH.exists():
        df = pd.read_csv(C.REAL_DATASET_PATH)
        label = f"REAL dataset ({C.REAL_DATASET_PATH.name})"
    else:
        if not C.SYNTHETIC_DATASET_PATH.exists():
            write_synthetic_csv()
        df = pd.read_csv(C.SYNTHETIC_DATASET_PATH)
        label = "SYNTHETIC dataset (generated for development/testing - NOT real market data)"
    missing = [c for c in C.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df, label


# --------------------------------------------------------------------------- cleaning
_YES = {"1", "yes", "y", "true", "t", "available"}
_NO = {"0", "no", "n", "false", "f", "none", "not available"}


def _to_binary(s: pd.Series) -> pd.Series:
    def conv(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip().lower()
        if t in _YES or t == "1.0":
            return 1.0
        if t in _NO or t == "0.0":
            return 0.0
        return np.nan
    return s.map(conv).astype(float)


def _canonical(s: pd.Series, allowed) -> pd.Series:
    lookup = {a.lower(): a for a in allowed}
    return s.map(lambda v: lookup.get(str(v).strip().lower(), np.nan) if pd.notna(v) else np.nan)


def _clean_text_cols(df: pd.DataFrame) -> pd.DataFrame:
    df["society"] = df["society"].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    df["property_type"] = _canonical(df["property_type"], C.PROPERTY_TYPES)
    df["condition"] = _canonical(df["condition"], C.CONDITIONS)
    df["furnishing"] = _canonical(df["furnishing"], C.FURNISHING)
    df["area_unit"] = _canonical(df["area_unit"], C.AREA_UNITS)
    return df


def add_area_marla(df: pd.DataFrame) -> pd.DataFrame:
    """Area unit standardisation: everything expressed in Marla (1 Kanal = 20 Marla)."""
    df = df.copy()
    factor = df["area_unit"].map({"Marla": 1.0, "Kanal": float(C.KANAL_IN_MARLA)})
    df["area_marla"] = pd.to_numeric(df["area_value"], errors="coerce") * factor
    return df


def clean_data(raw: pd.DataFrame):
    """Return (clean_df, report). `clean_df` still has NaNs in features (imputed later)."""
    report = {"raw_rows": int(len(raw))}
    df = raw[[c for c in C.RAW_COLUMNS]].copy()

    df = _clean_text_cols(df)
    for c in C.BINARY_RAW:
        df[c] = _to_binary(df[c])
    for c in ["area_value", "covered_area_sqft", "bedrooms", "bathrooms", "floors",
              "house_age", C.TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = before - len(df)

    report["missing_values_before_imputation"] = {
        k: int(v) for k, v in df.isna().sum().items() if v > 0}

    df = add_area_marla(df)
    before = len(df)
    df = df[df[C.TARGET].notna() & (df[C.TARGET] > 0) & df["area_marla"].notna()
            & df["society"].notna() & df["property_type"].notna()]
    report["dropped_missing_target_or_key_fields"] = before - len(df)

    # domain plausibility rules
    before = len(df)
    sqft = df["area_marla"] * C.MARLA_SQFT
    ok = (df["area_marla"].between(1, 200)) & (df["bedrooms"].fillna(1).between(1, 15)) \
        & (df["bathrooms"].fillna(1).between(1, 15)) & (df["floors"].fillna(1).between(1, 6)) \
        & (df["house_age"].fillna(0).between(0, 100)) \
        & ~((df["covered_area_sqft"] > 4 * sqft) | (df["covered_area_sqft"] < 0.15 * sqft))
    df = df[ok]
    report["dropped_implausible_values"] = before - len(df)

    # statistical outliers: IQR fence (factor 2) on log(price per marla) within each
    # society + property-type group
    before = len(df)
    lppm = np.log(df[C.TARGET] / df["area_marla"])
    grp = lppm.groupby([df["society"], df["property_type"]])
    q1 = grp.transform(lambda s: s.quantile(0.25))
    q3 = grp.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    keep = (lppm >= q1 - 2 * iqr) & (lppm <= q3 + 2 * iqr)
    df = df[keep].reset_index(drop=True)
    report["outliers_removed_iqr"] = before - len(df)
    report["clean_rows"] = int(len(df))
    return df, report


# --------------------------------------------------------------------------- features
def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature engineering. Used identically in training and at prediction time.

    Accepts raw-schema columns (area_value + area_unit, or an existing area_marla) and
    returns exactly C.MODEL_FEATURES.
    """
    d = df.copy()
    if "area_marla" not in d.columns:
        d = add_area_marla(d)
    for c in C.BINARY_RAW:
        d[c] = _to_binary(d[c])
    for c in ["covered_area_sqft", "bedrooms", "bathrooms", "floors", "house_age", "area_marla"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)

    area_sqft = d["area_marla"] * C.MARLA_SQFT
    d["log_area_marla"] = np.log(d["area_marla"])
    d["log_covered_area"] = np.log(d["covered_area_sqft"])
    d["coverage_ratio"] = d["covered_area_sqft"] / area_sqft
    d["bath_per_bed"] = d["bathrooms"] / d["bedrooms"].replace(0, np.nan)
    d["amenity_score"] = d[C.BINARY_RAW].fillna(0).sum(axis=1)

    for c in C.ORDINAL_FEATURES + C.NOMINAL_FEATURES:
        d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d[C.MODEL_FEATURES]


def build_preprocessor(scale: bool) -> ColumnTransformer:
    """Same features/imputation/encoding for every model.

    `scale=True` only adds StandardScaler on numeric columns (needed so Linear
    Regression coefficients are comparable); trees do not need it, and leaving it
    off keeps tree split thresholds in real units (e.g. "area_marla <= 9.5").
    """
    num = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num), C.NUMERIC_FEATURES),
        ("ord", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(categories=[C.CONDITIONS, C.FURNISHING],
                                   handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), C.ORDINAL_FEATURES),
        ("nom", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), C.NOMINAL_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), C.BINARY_FEATURES),
    ])


def split_data(df: pd.DataFrame, test_size=C.TEST_SIZE, seed=C.RANDOM_STATE):
    """One split, shared by all three models."""
    X = prepare_features(df)
    y = df[C.TARGET].astype(float)
    try:
        return train_test_split(X, y, test_size=test_size, random_state=seed,
                                stratify=df["society"])
    except ValueError:  # a society too small to stratify (possible with real data)
        return train_test_split(X, y, test_size=test_size, random_state=seed)
