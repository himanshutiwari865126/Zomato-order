"""In-process counter, gauge and latency distribution."""
from collections import deque

import numpy as np


class Monitor:
    def __init__(self, window: int = 100, keep: int = 10000):
        self.total_predictions = 0               # counter
        self.total_errors = 0                    # counter
        self.recent_flags = deque(maxlen=window)  # gauge source
        self.latencies_ms = deque(maxlen=keep)   # latency distribution

    def record(self, latency_ms: float, flagged: int | None = None) -> None:
        self.total_predictions += 1
        self.latencies_ms.append(latency_ms)
        if flagged is not None:
            self.recent_flags.append(flagged)

    def error(self) -> None:
        self.total_errors += 1

    def flag_share(self) -> float:
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def percentiles(self) -> dict:
        if not self.latencies_ms:
            return {}
        return {f"p{q}": float(np.percentile(self.latencies_ms, q)) for q in (50, 95, 99)}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flag_share_last_100": self.flag_share(), "latency_ms": self.percentiles()}


monitor = Monitor()
