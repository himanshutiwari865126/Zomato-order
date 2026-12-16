"""KS test and Population Stability Index against the training data."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_from_shares(expected, actual) -> float:
    e = np.where(expected == 0, EPS, expected)
    a = np.where(actual == 0, EPS, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(ref, cur, bins: int = 10):
    ref, cur = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]  # open-ended outer bins so shifted values are still counted
    n = len(inner) + 1
    count = lambda x: np.bincount(np.searchsorted(inner, x, side="left"), minlength=n) / len(x)
    return psi_from_shares(count(ref), count(cur)), n


def weather_psi(ref, cur) -> float:
    share = lambda s: s.fillna("missing").value_counts(normalize=True).reindex(WEATHER, fill_value=0).to_numpy()
    return psi_from_shares(share(ref), share(cur))


def flag(psi: float) -> str:
    return "no drift" if psi < 0.1 else "monitor" if psi <= 0.2 else "significant drift"


def report(ref: pd.DataFrame, cur: pd.DataFrame, model_features: list) -> pd.DataFrame:
    rows = []
    for c in NUMERIC:
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna())
        psi, n = numeric_psi(ref[c], cur[c])
        rows.append({"feature": c, "model_feature": "yes" if c in model_features else "not a model feature",
                     "ks_stat": ks.statistic, "ks_p": f"{ks.pvalue:.3g}", "psi": psi, "bins": n, "flag": flag(psi)})
    psi = weather_psi(ref["weather"], cur["weather"])
    rows.append({"feature": "weather", "model_feature": "yes", "ks_stat": np.nan, "ks_p": "", "psi": psi,
                 "bins": 4, "flag": flag(psi)})
    return pd.DataFrame(rows)


def shifted_copy(test: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    out = test.copy()
    out["distance_km"] = out["distance_km"] + 4
    target = int(round(0.25 * len(out)))
    heavy = out["weather"] == "heavy_rain"
    pick = np.random.default_rng(seed).choice(out.index[~heavy], target - int(heavy.sum()), replace=False)
    out.loc[pick, "weather"] = "heavy_rain"
    assert (out["weather"] == "heavy_rain").sum() == target
    return out
