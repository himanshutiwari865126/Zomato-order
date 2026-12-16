"""Business cost of cancellation flags."""
import numpy as np
import pandas as pd

COST_FN, COST_FP = 120, 15


def cost_per_1000(y, pred, cost_fn=COST_FN, cost_fp=COST_FP) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    fn = np.sum((y == 1) & (pred == 0))
    fp = np.sum((y == 0) & (pred == 1))
    return float((cost_fn * fn + cost_fp * fp) / len(y) * 1000)


def sweep_thresholds(y, prob, cost_fn=COST_FN, cost_fp=COST_FP) -> pd.DataFrame:
    grid = np.arange(5, 96) / 100
    return pd.DataFrame({"threshold": grid,
                         "cost": [cost_per_1000(y, prob >= t, cost_fn, cost_fp) for t in grid]})
