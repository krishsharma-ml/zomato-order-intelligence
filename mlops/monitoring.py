import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "predictions.jsonl"


class Metrics:
    """Counter (predictions, errors), gauge (share of the last 100 cancel-risk predictions flagged), latency distribution."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.total_predictions, self.total_errors = 0, 0
        self.latencies_ms = []
        self.recent_flags = deque(maxlen=100)

    def record(self, latency_ms, error=False, flagged=None):
        with self._lock:
            if error:
                self.total_errors += 1
                return
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self.recent_flags.append(int(flagged))

    def flagged_share_last_100(self):
        return float(np.mean(self.recent_flags)) if self.recent_flags else None

    def percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        a = np.array(self.latencies_ms)
        return {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100_cancel_predictions": self.flagged_share_last_100(),
                "latency_ms": self.percentiles()}


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per prediction. Never the raw request body, personal data or any key."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")