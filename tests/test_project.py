"""Run with:  python -m pytest -q   (from the project root, after `python run_pipeline.py --quick`)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from estate import config as C  # noqa: E402
from estate import predictor as P  # noqa: E402
from estate.data_generator import generate_synthetic_data  # noqa: E402
from estate.models import REGISTRY  # noqa: E402
from estate.preprocessing import clean_data, prepare_features, split_data  # noqa: E402


@pytest.fixture(scope="module")
def clean():
    return clean_data(generate_synthetic_data(1500, seed=1))[0]


def test_cleaning_removes_problems(clean):
    raw = generate_synthetic_data(1500, seed=1)
    c, rep = clean_data(raw)
    assert rep["duplicates_removed"] > 0 and len(c) < len(raw)
    assert c[C.TARGET].notna().all() and (c["area_marla"] > 0).all()


def test_kanal_converted_to_marla():
    df = pd.DataFrame([{**P.DEFAULT_INPUT, "area_value": 1, "area_unit": "Kanal"}])
    assert prepare_features(df)["area_marla"].iloc[0] == 20


def test_features_consistent(clean):
    X = prepare_features(clean)
    assert list(X.columns) == C.MODEL_FEATURES


def test_split_is_shared_and_disjoint(clean):
    X_tr, X_te, y_tr, y_te = split_data(clean)
    assert not set(X_tr.index) & set(X_te.index)


@pytest.fixture(scope="module")
def trained(clean):
    X_tr, X_te, y_tr, y_te = split_data(clean)
    return {k: m.train(X_tr, y_tr, quick=True)["model"] for k, m in REGISTRY.items()}, X_te, y_te


def test_three_models_predict_independently(trained):
    models, X_te, y_te = trained
    preds = {k: m.predict(X_te) for k, m in models.items()}
    assert len(models) == 3 and all(np.isfinite(p).all() and (p > 0).all() for p in preds.values())
    assert not np.allclose(preds["decision_tree"], preds["linear_regression"])
    assert not np.allclose(preds["decision_tree"], preds["random_forest"])


def test_predict_and_explain_all(trained):
    models, _, _ = trained
    out = P.predict_all(models, P.DEFAULT_INPUT)
    assert set(out) == set(C.MODEL_KEYS) and all(v > 1e6 for v in out.values())
    for k, m in models.items():
        assert P.explain(k, m, P.DEFAULT_INPUT) is not None
        assert len(P.top_features(k, m)) > 0


def test_unknown_society_does_not_crash_features():
    X = prepare_features(pd.DataFrame([{**P.DEFAULT_INPUT, "society": "Somewhere New"}]))
    assert X.shape[0] == 1


@pytest.mark.parametrize("change", [{"society": "Mars"}, {"bedrooms": 0}, {"area_value": -5},
                                    {"covered_area_sqft": 900000}, {"area_unit": "Acre"}, {"house_age": "x"}])
def test_validation_rejects_bad_input(change):
    with pytest.raises(ValueError):
        P.validate_input({**P.DEFAULT_INPUT, **change})


def test_price_formats():
    f = P.price_formats(25_000_000)
    assert f["crore"].startswith("2.500") and f["lakh"].startswith("250.00") and f["mixed"] == "2 Crore 50 Lakh"
