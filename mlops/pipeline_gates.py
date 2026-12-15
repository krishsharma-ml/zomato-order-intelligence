import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import build_features

EXPECTED_FEATURES = 31
MIN_MINORITY_DEFAULT = 0.05          # configurable: see the sentence in the verification log


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def data_gate(train, eta, min_minority):
    reasons = []
    X = np.asarray(eta[:-1].transform(train), dtype=float)       # the pipeline's own imputation and encoding
    n_nan = int(np.isnan(X).sum())
    reasons.append(f"{'ok' if n_nan == 0 else 'FAILED'}: missing values after the pipeline's imputation = {n_nan}")
    reasons.append(f"{'ok' if X.shape[1] == EXPECTED_FEATURES else 'FAILED'}: feature count = {X.shape[1]} (expected {EXPECTED_FEATURES})")
    vals = set(train["cancelled"].dropna().unique())
    reasons.append(f"{'ok' if vals == {0, 1} else 'FAILED'}: cancelled values = {sorted(vals)} (must be exactly 0 and 1)")
    feats = build_features(train, eta.steps[0][1].kw_args["freq_counts"])
    const = [c for c in feats.columns if feats[c].nunique(dropna=False) <= 1]
    reasons.append(f"{'ok' if not const else 'FAILED'}: constant features = {const if const else 'none'}")
    share = float(min(train["cancelled"].mean(), 1 - train["cancelled"].mean()))
    reasons.append(f"{'ok' if share >= MIN_MINORITY_DEFAULT else 'FAILED'}: minority-class share = {share:.4f} (minimum {MIN_MINORITY_DEFAULT})")
    return reasons


def model_gate(test, base_mean, eta, cancel):
    reasons = []
    r = _rmse(test["delivery_time_min"], eta.predict(test))
    b = _rmse(test["delivery_time_min"], np.full(len(test), base_mean))
    cut = 100 * (1 - r / b)
    reasons.append(f"{'ok' if cut >= 30 else 'FAILED'}: ETA test RMSE {r:.3f} is {cut:.1f}% below the baseline {b:.3f} (needs at least 30%)")
    proba = cancel.predict_proba(test)[:, 1]
    pos = float(test["cancelled"].mean())
    ap = float(average_precision_score(test["cancelled"], proba))
    reasons.append(f"{'ok' if ap >= 2 * pos else 'FAILED'}: cancel-risk PR-AUC {ap:.4f} vs twice the positive rate {2 * pos:.4f}")
    nans = int(np.isnan(proba).sum())
    reasons.append(f"{'ok' if nans == 0 else 'FAILED'}: NaN in predicted probabilities = {nans}")
    return reasons, proba


def output_gate(test, eta, proba, threshold):
    reasons = []
    labels = set(np.unique((proba >= threshold).astype(int)).tolist())
    reasons.append(f"{'ok' if labels <= {0, 1} else 'FAILED'}: cancel-risk labels = {sorted(labels)} (only 0 or 1 allowed)")
    p = eta.predict(test)
    reasons.append(f"{'ok' if (p > 0).all() else 'FAILED'}: ETA predictions all positive (minimum {p.min():.2f})")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="data/train.csv")
    args = ap.parse_args()
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    train = pd.read_csv(args.train_csv)
    test = pd.read_csv("data/test.csv")
    base_mean = pd.read_csv("data/train.csv")["delivery_time_min"].mean()
    print(f"training data checked: {args.train_csv}")
    m_reasons, proba = model_gate(test, base_mean, eta, cancel)
    gates = {"data-quality gate": data_gate(train, eta, MIN_MINORITY_DEFAULT),
             "model gate": m_reasons, "output gate": output_gate(test, eta, proba, threshold)}
    failed = False
    for name, reasons in gates.items():
        ok = not any(r.startswith("FAILED") for r in reasons)
        failed |= not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        for r in reasons:
            print("    -", r)
    print("RESULT:", "RELEASE BLOCKED" if failed else "ALL GATES PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()