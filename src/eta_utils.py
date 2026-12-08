import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score

LOG_PATH = Path("experiments/experiment_log.csv")
LOG_COLS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean",
            "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def data_hash(path="data/train.csv"):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cv_rmse(pipe, X, y):
    """5-fold CV on the training set only (shuffle, seed 42)."""
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    s = -cross_val_score(pipe, X, y, cv=folds, scoring="neg_root_mean_squared_error")
    return float(s.mean()), float(s.std())


def log_run(run_id, model, params, cv_mean, cv_std, val, notes="", test=None):
    """One row per run. test=(rmse, mae, r2) is only given for the FINAL row."""
    row = {"run_id": run_id, "model": model, "data_version": data_hash(),
           "params_json": json.dumps(params, sort_keys=True),
           "cv_rmse_mean": round(cv_mean, 4), "cv_rmse_std": round(cv_std, 4),
           "val_rmse": round(val, 4),
           "test_rmse": test[0] if test else None,
           "test_mae": test[1] if test else None,
           "test_r2": test[2] if test else None,
           "notes": notes}
    LOG_PATH.parent.mkdir(exist_ok=True)
    if LOG_PATH.exists():
        old = pd.read_csv(LOG_PATH)
        old = old[old["run_id"] != run_id]          # re-running replaces the row
        df = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df[LOG_COLS].to_csv(LOG_PATH, index=False)


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(
            f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def write_section(name, text, path="reports/partB_eta_model.md"):
    """Put generated tables into the report between marker comments, so re-running
    the script replaces only that block and never touches your own writing."""
    p = Path(path)
    body = p.read_text(encoding="utf-8") if p.exists() else ""
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    block = f"{begin}\n{text}\n{end}"
    if begin in body and end in body:
        body = body.split(begin)[0] + block + body.split(end, 1)[1]
    else:
        body = body.rstrip("\n") + "\n\n" + block + "\n"
    p.write_text(body, encoding="utf-8")