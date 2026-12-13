"""Synthetic Lahore housing dataset generator.

!!! IMPORTANT !!!
The data produced here is SYNTHETIC. It is generated from a hand-written pricing
formula with random noise so the project can be developed and tested without a
licensed market dataset. It is NOT real market data and must never be presented
as such. Society price levels are only rough, illustrative orders of magnitude.

To use genuine data, place a CSV with the columns listed in estate.config.RAW_COLUMNS
at data/lahore_houses.csv - it will be used automatically instead of this file.

The generator also injects a few missing values, duplicate rows and outliers on
purpose, so the preprocessing stage has real cleaning work to demonstrate.
"""
import numpy as np
import pandas as pd

from . import config as C

# Illustrative land value per Marla, in PKR million (synthetic assumption)
LAND_RATE_M = {
    "DHA Lahore": 8.5, "Gulberg": 9.0, "Model Town": 7.5, "Garden Town": 6.0,
    "Johar Town": 5.2, "Askari": 4.8, "Lake City": 4.8, "Faisal Town": 4.6,
    "Bahria Town": 4.2, "Wapda Town": 3.8, "Valencia Town": 3.6,
    "LDA Avenue": 3.3, "Iqbal Town": 3.2, "Township": 2.6,
}
PREMIUM_GAS = {"DHA Lahore", "Bahria Town", "Askari", "Lake City", "Gulberg", "Model Town"}


def generate_synthetic_data(n_rows: int = 6000, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows

    society_w = np.array([14, 12, 12, 5, 6, 8, 6, 6, 8, 7, 4, 6, 6, 5], dtype=float)
    society = rng.choice(C.SOCIETIES, n, p=society_w / society_w.sum())
    ptype = rng.choice(C.PROPERTY_TYPES, n, p=[0.62, 0.14, 0.12, 0.12])

    sizes = np.array([3, 5, 7, 10, 12, 15, 20, 30, 40])
    size_p = np.array([.05, .20, .10, .25, .04, .05, .20, .06, .05])
    area_marla = rng.choice(sizes, n, p=size_p / size_p.sum()).astype(float)
    use_kanal = (area_marla >= 20) & (rng.random(n) < 0.85)
    area_unit = np.where(use_kanal, "Kanal", "Marla")
    area_value = np.where(use_kanal, area_marla / C.KANAL_IN_MARLA, area_marla)

    portion = np.isin(ptype, ["Upper Portion", "Lower Portion"])
    floors = rng.choice([1, 2, 3], n, p=[.35, .50, .15])
    floors = np.where(portion, 1, floors)
    area_sqft = area_marla * C.MARLA_SQFT
    covered = area_sqft * rng.uniform(0.50, 0.85, n) * (1 + 0.8 * (floors - 1))
    covered = np.where(portion, covered * 0.5, covered)
    covered = np.round(np.clip(covered, 400, None), -1)

    bedrooms = np.clip(np.round(covered / 520 + rng.normal(0, 0.7, n)), 1, 9).astype(int)
    bathrooms = np.clip(bedrooms + rng.choice([-1, 0, 1], n, p=[.2, .5, .3]), 1, 9).astype(int)
    house_age = np.minimum(rng.exponential(9, n).astype(int), 45)

    score = rng.normal(1.9 - house_age / 12, 0.7)
    cond_idx = np.clip(np.round(score), 0, 3).astype(int)
    condition = np.array(C.CONDITIONS)[cond_idx]
    furnishing = rng.choice(C.FURNISHING, n, p=[.70, .20, .10])

    big = area_marla >= 10
    garage = (rng.random(n) < np.where(big, 0.80, 0.35)).astype(int)
    servant = (rng.random(n) < np.where(area_marla >= 20, 0.75, np.where(big, 0.30, 0.03))).astype(int)
    electricity = (rng.random(n) < 0.99).astype(int)
    gas = (rng.random(n) < np.where(np.isin(society, list(PREMIUM_GAS)), 0.95, 0.70)).astype(int)

    # ---- pricing formula (synthetic) ----
    land_rate = np.array([LAND_RATE_M[s] for s in society]) * 1e6
    land = area_marla * land_rate * (area_marla / 10.0) ** -0.06
    cond_f = np.array([0.65, 0.85, 1.00, 1.20])[cond_idx]
    build = covered * 6000 * cond_f * np.clip(1 - 0.015 * house_age, 0.45, 1)
    total = land + build
    total *= np.where(ptype == "Villa", 1.12, 1.0)
    total *= np.where(np.isin(ptype, ["Upper Portion", "Lower Portion"]), 0.55, 1.0)
    total *= np.select([furnishing == "Furnished", furnishing == "Semi-Furnished"], [1.06, 1.03], 1.0)
    total += garage * 0.8e6 + servant * 1.2e6 + gas * 0.4e6 - (1 - electricity) * 0.5e6
    total *= rng.lognormal(0, 0.07, n)
    price = np.round(total / 50_000) * 50_000

    df = pd.DataFrame({
        "society": society, "property_type": ptype,
        "area_value": area_value, "area_unit": area_unit,
        "covered_area_sqft": covered, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "floors": floors, "house_age": house_age, "condition": condition,
        "furnishing": furnishing, "garage": garage, "servant_quarter": servant,
        "electricity": electricity, "gas": gas, C.TARGET: price.astype(float),
    })

    # ---- deliberately dirty the data (for the preprocessing demo) ----
    dirty = df.copy()
    for col, frac in [("house_age", .02), ("covered_area_sqft", .015), ("condition", .02),
                      ("furnishing", .02), ("bathrooms", .015), ("floors", .01), ("gas", .01)]:
        idx = rng.choice(n, int(n * frac), replace=False)
        dirty[col] = dirty[col].astype(object) if dirty[col].dtype.kind in "OU" else dirty[col].astype(float)
        dirty.loc[idx, col] = np.nan
    dirty.loc[rng.choice(n, 20, replace=False), C.TARGET] = np.nan
    out_idx = rng.choice(n, 25, replace=False)
    dirty.loc[out_idx[:12], C.TARGET] *= rng.uniform(5, 9, 12)        # absurd prices
    dirty.loc[out_idx[12:], "covered_area_sqft"] *= 10                  # typo-style errors
    dirty = pd.concat([dirty, dirty.sample(60, random_state=seed)], ignore_index=True)  # duplicates
    dirty = dirty.sample(frac=1, random_state=seed).reset_index(drop=True)
    dirty["data_source"] = "SYNTHETIC"
    return dirty


def write_synthetic_csv(n_rows: int = 6000, path=C.SYNTHETIC_DATASET_PATH) -> pd.DataFrame:
    C.ensure_dirs()
    df = generate_synthetic_data(n_rows)
    df.to_csv(path, index=False)
    return df
