from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent

NUMERIC = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
           "hour", "hour_sin", "hour_cos", "is_peak",
           "rest_rating", "avg_prep_min", "price_tier", "rest_freq",
           "dist_x_rain", "dist_x_heavy_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


@lru_cache(maxsize=1)
def _restaurants():
    r = pd.read_csv(ROOT / "data" / "restaurants.csv")
    return r.rename(columns={"rating": "rest_rating"})


def get_freq_counts(train):
    """Number of training orders per restaurant (uses no target)."""
    return train["restaurant_id"].value_counts().to_dict()


def build_features(df, freq_counts):
    """Raw orders -> model features. Returns ONLY the allowed feature columns,
    so leaky columns can never reach the model."""
    d = df.reset_index(drop=True).copy()
    d = d.merge(_restaurants(), on="restaurant_id", how="left", validate="many_to_one")

    ts = pd.to_datetime(d["order_ts"])
    d["hour"] = ts.dt.hour
    d["is_peak"] = d["hour"].between(19, 21).astype(int)
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)

    d["rest_freq"] = d["restaurant_id"].map(freq_counts).fillna(0)

    d["dist_x_rain"] = d["distance_km"] * (d["weather"] == "rain").astype(int)
    d["dist_x_heavy_rain"] = d["distance_km"] * (d["weather"] == "heavy_rain").astype(int)
    d["distance_band"] = pd.cut(d["distance_km"], bins=[0, 3, 6, np.inf],
                                labels=["short", "medium", "long"]).astype(object)

    for c in CATEGORICAL:
        d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d[NUMERIC + CATEGORICAL]


def make_preprocessor(linear):
    """linear=True: drop='first' dummies (full-rank design for the linear family).
    linear=False: full one-hot (trees)."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="first" if linear else None,
                                         handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def build_pipeline(model, freq_counts, linear):
    """build_features is the FIRST step, so the training counts travel inside the pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_split(train):
    """The one ETA validation split (80/20, seed 42) reused everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=42)