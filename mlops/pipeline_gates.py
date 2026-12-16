"""Release gates for data, models and outputs. Exit status is non-zero if any gate fails."""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import CATEGORICAL, NUMERIC, build_features

MIN_MINORITY_SHARE = 0.05  # configurable: relax for naturally rare events


def data_gate(train: pd.DataFrame, eta, min_share: float) -> list:
    problems = []
    feats = build_features(train, eta["features"].kw_args["freq_counts"])
    imputed = feats.copy()
    for name, pipe, cols in eta["pre"].transformers_:
        if name in ("num", "cat"):
            imputed[cols] = pipe.named_steps["impute"].transform(feats[cols])
    if imputed[NUMERIC + CATEGORICAL].isna().any().any():
        problems.append("missing values remain after pipeline imputation")
    expected = len(NUMERIC) + len(CATEGORICAL)
    if feats.shape[1] != expected:
        problems.append(f"feature count {feats.shape[1]} != {expected}")
    if not set(train["cancelled"].dropna().unique()) == {0, 1} or train["cancelled"].isna().any():
        problems.append("cancelled is not a binary target")
    constant = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if constant:
        problems.append(f"constant feature(s): {constant}")
    share = train["cancelled"].value_counts(normalize=True).min()
    if share < min_share:
        problems.append(f"minority share {share:.4f} below {min_share}")
    return problems


def model_gate(train, test, eta, cancel) -> list:
    problems = []
    y = test["delivery_time_min"]
    base = root_mean_squared_error(y, np.full(len(y), train["delivery_time_min"].mean()))
    rmse = root_mean_squared_error(y, eta.predict(test))
    if rmse > 0.7 * base:
        problems.append(f"ETA RMSE {rmse:.3f} is not 30% below baseline {base:.3f}")
    prob = cancel.predict_proba(test)[:, 1]
    if np.isnan(prob).any():
        problems.append("NaN probabilities")
    else:
        ap, rate = average_precision_score(test["cancelled"], prob), test["cancelled"].mean()
        if ap < 2 * rate:
            problems.append(f"PR-AUC {ap:.3f} below twice the positive rate {rate:.3f}")
    return problems


def output_gate(test, eta, cancel) -> list:
    problems = []
    if not set(np.unique(cancel.predict(test))) <= {0, 1}:
        problems.append("cancel labels outside {0, 1}")
    if not (eta.predict(test) > 0).all():
        problems.append("non-positive ETA prediction")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--min-minority-share", type=float, default=MIN_MINORITY_SHARE)
    args = ap.parse_args()
    train, test = pd.read_csv(args.data), pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    failed = False
    for name, gate in [("data-quality", lambda: data_gate(train, eta, args.min_minority_share)),
                       ("model", lambda: model_gate(train, test, eta, cancel)),
                       ("output", lambda: output_gate(test, eta, cancel))]:
        problems = gate()
        failed |= bool(problems)
        print(f"{name} gate: " + ("FAIL - " + "; ".join(problems) if problems else "PASS"))
    print("RELEASE BLOCKED" if failed else "RELEASE OK")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
