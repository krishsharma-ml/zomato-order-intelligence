# Verification log

## 1. API checks (tests/api_checks.py)

Command: `PYTHONPATH=. python tests/api_checks.py` (the last check runs the real assistant, so models load first).

```
both saved pipelines start with build_features: OK
GET /, /health, /info, /metrics return 200: OK
valid /predict/eta and /predict/cancel-risk return 200: OK
invalid body (items = 0, weather = snow) returns 422: OK
row 1: ETA api=49.919144 offline=49.919144 | cancel prob api=0.020219 offline=0.020219 | max diff 0.0e+00
row 2: ETA api=59.175922 offline=59.175922 | cancel prob api=0.190549 offline=0.190549 | max diff 0.0e+00
row 3: ETA api=57.352898 offline=57.352898 | cancel prob api=0.011207 offline=0.011207 | max diff 0.0e+00
row 4: ETA api=37.533156 offline=37.533156 | cancel prob api=0.007212 offline=0.007212 | max diff 0.0e+00
row 5: ETA api=58.283373 offline=58.283373 | cancel prob api=0.518957 offline=0.518957 | max diff 0.0e+00
injection attempt refused: {'input': 'block', 'reason': 'prompt injection', 'similarity_guard': 'not reached', 'output_changed': False}
valid /support/ask returns 200: Yes, if your food arrived 40 minutes after the promised delivery time, you would receive a delay cre | sources: ['ZPOL-DL-01', 'ZPOL-QL-01', 'ZPOL-RF-01']
ALL API CHECKS PASSED
```

The API and the offline pipelines agree to within 1e-9 (the maximum difference is exactly 0), a bad body returns 422, and the injection attempt is refused. Loading-progress lines and Hugging Face warnings were removed from this paste.

## 2. Latency (200 simulated requests)

Command: `PYTHONPATH=. python scripts/partE_latency.py` (100 ETA and 100 cancel-risk requests through the test client).

```
metrics snapshot: {'total_predictions': 200, 'total_errors': 0, 'flagged_share_last_100_cancel_predictions': 0.25, 'latency_ms': {'p50': 11.181149980984628, 'p95': 19.510740012628958, 'p99': 21.768726970767588}}
200 requests: P50 = 11.18 ms | P95 = 19.51 ms | P99 = 21.77 ms
```

20 sample lines from logs/predictions.jsonl (timestamp, model version, endpoint, prediction, confidence, latency; no request body and no personal data; the ETA lines have a null confidence because a regression has no probability):

```
{"timestamp": "2026-12-15T09:22:21.294407+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 53.16, "confidence": null, "latency_ms": 15.373}
{"timestamp": "2026-12-15T09:22:21.309449+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9631, "latency_ms": 10.777}
{"timestamp": "2026-12-15T09:22:21.329410+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 32.6, "confidence": null, "latency_ms": 15.174}
{"timestamp": "2026-12-15T09:22:21.350998+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9738, "latency_ms": 17.141}
{"timestamp": "2026-12-15T09:22:21.375033+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 55.4, "confidence": null, "latency_ms": 19.429}
{"timestamp": "2026-12-15T09:22:21.397027+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9237, "latency_ms": 16.653}
{"timestamp": "2026-12-15T09:22:21.421030+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 41.57, "confidence": null, "latency_ms": 17.92}
{"timestamp": "2026-12-15T09:22:21.445053+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9655, "latency_ms": 19.51}
{"timestamp": "2026-12-15T09:22:21.467516+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 55.84, "confidence": null, "latency_ms": 18.566}
{"timestamp": "2026-12-15T09:22:21.491897+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9717, "latency_ms": 18.509}
{"timestamp": "2026-12-15T09:22:21.512894+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 50.62, "confidence": null, "latency_ms": 16.348}
{"timestamp": "2026-12-15T09:22:21.535894+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.7679, "latency_ms": 18.476}
{"timestamp": "2026-12-15T09:22:21.561757+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 39.77, "confidence": null, "latency_ms": 20.097}
{"timestamp": "2026-12-15T09:22:21.584722+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9689, "latency_ms": 18.954}
{"timestamp": "2026-12-15T09:22:21.610722+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 60.05, "confidence": null, "latency_ms": 21.124}
{"timestamp": "2026-12-15T09:22:21.635874+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.8433, "latency_ms": 20.324}
{"timestamp": "2026-12-15T09:22:21.659724+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 77.5, "confidence": null, "latency_ms": 19.126}
{"timestamp": "2026-12-15T09:22:21.682086+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9265, "latency_ms": 17.979}
{"timestamp": "2026-12-15T09:22:21.706085+00:00", "model_version": "eta_pipeline-43c4d622", "endpoint": "/predict/eta", "prediction": 43.95, "confidence": null, "latency_ms": 18.084}
{"timestamp": "2026-12-15T09:22:21.728083+00:00", "model_version": "cancel_pipeline-d3826f7e", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.985, "latency_ms": 17.067}
```

Why the P99 matters more than the average: the slowest 1% of requests are the ones users actually notice, and an average hides those slow cases, which can cause timeouts.
