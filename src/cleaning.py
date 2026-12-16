"""Part A: cleaning, outlier flags and imputation. Statistics are learned on training data only."""
import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path="data/orders.csv") -> pd.DataFrame:
    """Keep the text 'NA' as text so that cleaning step 2 handles it explicitly."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    if log is not None:
        log.append({"step": step, "rows": len(df), "missing_cells": missing_cells(df)})


def clean_orders(df: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """Apply cleaning steps 1 to 4 in order, appending one log row after each."""
    _log(log, "raw", df)
    out = df.drop_duplicates(keep="first").copy()
    _log(log, "1 remove exact duplicates", out)

    city = out["city"].str.strip().str.title()
    out["city"] = city.replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].str.strip().replace("NA", np.nan)
    _log(log, "2 standardise strings", out)

    value = out["order_value_inr"].astype(str).str.replace("INR", "", regex=False)
    out["order_value_inr"] = value.str.replace(",", "", regex=False).str.strip().astype(float)
    day_first = out["order_ts"].str.contains("/")
    ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[us]")
    ts[~day_first] = pd.to_datetime(out.loc[~day_first, "order_ts"], format="%Y-%m-%d %H:%M")
    ts[day_first] = pd.to_datetime(out.loc[day_first, "order_ts"], format="%d/%m/%Y %H:%M")
    out["order_ts"] = ts
    _log(log, "3 correct types", out)

    impossible = (out["items"] == 0) | (out["distance_km"] < 0)
    out = out[~impossible].reset_index(drop=True)
    _log(log, "4 remove impossible values", out)
    return out


def check_clean(df: pd.DataFrame) -> None:
    assert not df.duplicated().any(), "duplicate rows remain"
    assert sorted(df["city"].unique()) == CITIES, "unexpected city values"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamp"
    assert df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), "timestamp out of window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value not numeric"


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """IQR fences from the training set, applied to both; rows are flagged, never removed."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = (~d["order_value_inr"].between(low, high)).astype(int)
    return train, test, (float(low), float(high))


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Training medians (numeric) and training mode (weather) applied to both sets."""
    fill = {c: float(train[c].median()) for c in NUMERIC_IMPUTE}
    fill["weather"] = train["weather"].mode()[0]
    train_i, test_i = train.fillna(fill), test.fillna(fill)
    assert train_i.isna().sum().sum() == 0 and test_i.isna().sum().sum() == 0
    return train_i, test_i, fill
