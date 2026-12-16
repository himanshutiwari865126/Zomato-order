"""Feature engineering shared by training and serving, so the two cannot drift apart."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# prep_time_min is deliberately absent: the measured kitchen time is not known when the estimate is shown.
NUMERIC = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "rating",
           "avg_prep_min", "price_tier", "hour", "is_peak", "hour_sin", "hour_cos",
           "restaurant_freq", "distance_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
RAW_INPUTS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
              "rider_load", "weather", "payment_mode", "promo_used"]
BAND_EDGES = [-np.inf, 3.0, 6.0, np.inf]
BAND_LABELS = ["short", "medium", "long"]


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    return pd.read_csv("data/restaurants.csv").set_index("restaurant_id")


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Turn raw order columns into model features. Row order is preserved."""
    d = df.reset_index(drop=True)
    out = pd.DataFrame(index=d.index)
    for c in ["items", "order_value_inr", "distance_km", "rider_load", "promo_used"]:
        out[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    rest = _restaurants()
    for c in ["rating", "avg_prep_min", "price_tier"]:
        out[c] = d["restaurant_id"].map(rest[c]).astype(float)
    out["cuisine"] = d["restaurant_id"].map(rest["cuisine"]).astype(object)
    ts = pd.to_datetime(d["order_ts"], format="ISO8601")
    hour = ts.dt.hour
    out["hour"] = hour.astype(float)
    out["is_peak"] = hour.between(19, 21).astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["restaurant_freq"] = d["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    rain = d["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"] * rain
    for c in ["city", "weather", "payment_mode"]:
        out[c] = d[c].astype(object)
    band = pd.cut(out["distance_km"], BAND_EDGES, labels=BAND_LABELS)
    out["distance_band"] = band.astype(object)
    out = out[NUMERIC + CATEGORICAL]
    out[CATEGORICAL] = out[CATEGORICAL].where(out[CATEGORICAL].notna(), np.nan)
    return out


def freq_counts_from(train: pd.DataFrame) -> dict:
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """drop='first' for linear-family models; full one-hot for trees."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first" if linear else None,
                                             handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def make_steps(freq_counts: dict, linear: bool) -> list:
    return [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("pre", make_preprocessor(linear))]


def make_pipeline(model, freq_counts: dict, linear: bool) -> Pipeline:
    return Pipeline([*make_steps(freq_counts, linear), ("model", model)])


def eta_validation_split(train: pd.DataFrame):
    """The single ETA validation split (80/20, seed 42) used everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=42)
