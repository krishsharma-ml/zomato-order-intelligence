import os

import pandas as pd
from fastapi.testclient import TestClient

import mlops.monitoring as mon
from app.main import app
from app.payloads import complete_rows, row_to_payload

if mon.LOG_PATH.exists():
    os.remove(mon.LOG_PATH)                         # start a clean log for the simulation
rows = complete_rows(pd.read_csv("data/test.csv"), 100)
payloads = [row_to_payload(r) for _, r in rows.iterrows()]

with TestClient(app) as client:
    mon.METRICS.reset()
    for p in payloads:                              # 100 ETA + 100 cancel-risk = 200 simulated requests
        assert client.post("/predict/eta", json=p).status_code == 200
        assert client.post("/predict/cancel-risk", json=p).status_code == 200
    snap = client.get("/metrics").json()

print("metrics snapshot:", snap)
lat = snap["latency_ms"]
print(f"200 requests: P50 = {lat['p50']:.2f} ms | P95 = {lat['p95']:.2f} ms | P99 = {lat['p99']:.2f} ms")
lines = open(mon.LOG_PATH, encoding="utf-8").read().splitlines()
assert len(lines) == 200
print("\n20 sample log lines:")
print("\n".join(lines[-20:]))