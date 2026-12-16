"""Send 200 simulated requests through the API and report latency and monitoring figures."""
import os

import pandas as pd
from fastapi.testclient import TestClient

from app.main import LOG_PATH, app
from mlops.monitoring import monitor
from src.features import RAW_INPUTS

if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)
rows = pd.read_csv("data/test.csv").dropna().sample(200, random_state=42)
with TestClient(app) as client:
    for i, (_, row) in enumerate(rows.iterrows()):
        if i % 10 == 9:
            r = client.post("/support/ask", json={"question": "How long are gift cards valid?"})
        else:
            path = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            r = client.post(path, json={k: (v.item() if hasattr(v, "item") else v)
                                        for k, v in row[RAW_INPUTS].items()})
        assert r.status_code == 200
s = monitor.snapshot()
print("counter total_predictions:", s["total_predictions"], "| total_errors:", s["total_errors"])
print(f"gauge flag_share_last_100: {s['flag_share_last_100']:.2f}")
print("latency_ms:", ", ".join(f"{k.upper()}={v:.2f}" for k, v in s["latency_ms"].items()))
print("20 sample log lines:")
print("".join(open(LOG_PATH).readlines()[:20]), end="")
