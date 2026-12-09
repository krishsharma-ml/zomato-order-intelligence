import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from src.features import build_pipeline, eta_split, get_freq_counts
from src.eta_models import LINEAR, make_model
from src.eta_utils import LOG_PATH, log_run, md, rmse, write_section

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
ytr, yte = train["delivery_time_min"], test["delivery_time_min"]
freq = get_freq_counts(train)
tr80, val20 = eta_split(train)

# choose by lowest CV RMSE among logged runs (the test set plays no part)
log = pd.read_csv(LOG_PATH)
cands = log[log["run_id"] != "FINAL"]
row = cands.loc[cands["cv_rmse_mean"].idxmin()]
name, params = row["model"], json.loads(row["params_json"])
print("chosen:", row["run_id"], name, params, "cv_rmse:", row["cv_rmse_mean"])
linear = name in LINEAR

# val_rmse: fit on the 80% part, score on the 20% ETA validation split
p80 = build_pipeline(make_model(name, params), freq, linear=linear).fit(tr80, tr80["delivery_time_min"])
val = rmse(val20["delivery_time_min"], p80.predict(val20))

# refit on the whole training set, then touch the test set once
final = build_pipeline(make_model(name, params), freq, linear=linear).fit(train, ytr)
pred = final.predict(test)
t_rmse, t_mae, t_r2 = rmse(yte, pred), mean_absolute_error(yte, pred), r2_score(yte, pred)
base_rmse = rmse(yte, np.full(len(yte), ytr.mean()))
cut = 100 * (1 - t_rmse / base_rmse)
print(f"FINAL test RMSE={t_rmse:.4f} MAE={t_mae:.4f} R2={t_r2:.4f}")
print(f"baseline RMSE={base_rmse:.4f}; reduction={cut:.1f}% -> 30% target met: {cut >= 30}")
log_run("FINAL", name, params, float(row["cv_rmse_mean"]), float(row["cv_rmse_std"]), val,
        f"chosen by lowest CV RMSE ({row['run_id']}); refit on the whole training set",
        test=(round(t_rmse, 4), round(t_mae, 4), round(t_r2, 4)))

# ---- residual and segment analysis (test set) ----
res = yte.to_numpy() - pred
overall = pd.DataFrame([("all test orders", len(res), float(res.mean()), float(res.std(ddof=1)), t_rmse)],
                       columns=["segment", "n", "residual_mean", "residual_std", "rmse"])


def seg(label, mask):
    r = res[mask]
    return (label, int(mask.sum()), float(r.mean()), float(r.std(ddof=1)), float(np.sqrt((r ** 2).mean())))


cols = ["segment", "n", "residual_mean", "residual_std", "rmse"]
city_df = pd.DataFrame([seg(c, (test["city"] == c).to_numpy()) for c in sorted(test["city"].unique())], columns=cols)
band = pd.cut(test["distance_km"], bins=[0, 3, 6, np.inf], labels=["short (<=3 km)", "medium (3-6 km)", "long (>6 km)"])
rows = [seg(str(b), (band == b).to_numpy()) for b in band.cat.categories]
rows.append(seg("distance missing", test["distance_km"].isna().to_numpy()))
band_df = pd.DataFrame(rows, columns=cols)
print(overall.to_string(index=False)); print(city_df.to_string(index=False)); print(band_df.to_string(index=False))

# ---- save the artefact ----
os.makedirs("models", exist_ok=True)
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
assert size_mb < 25, "model file too large"
back = joblib.load(path)
assert np.allclose(back.predict(test.head(5)), final.predict(test.head(5)))
print(f"saved {path}: {size_mb:.2f} MB; SHA-256 {sha}; reload + 5-row prediction OK")

write_section("final", "## Final model, test results and error analysis\n\n"
              f"Chosen by lowest cross-validated RMSE: **{name}** with parameters {params}.\n\n"
              f"- Baseline (training mean) test RMSE: {base_rmse:.4f} minutes\n"
              f"- Final model test RMSE: {t_rmse:.4f}; MAE {t_mae:.4f}; R2 {t_r2:.4f} (FINAL row of the experiment log)\n"
              f"- Reduction against the baseline: {cut:.1f}% (target: at least 30%): "
              f"{'met' if cut >= 30 else 'NOT met'}\n"
              f"- Validation RMSE of the chosen configuration (fit on the 80% part): {val:.4f}\n\n"
              "Residual = actual minus predicted.\n\n### Overall\n\n" + md(overall) +
              "\n\n### By city\n\n" + md(city_df) +
              "\n\n### By distance band (cut points 3 km and 6 km)\n\n" + md(band_df) +
              "\n\n### Artefact\n\n"
              f"`models/eta_pipeline.joblib`, {size_mb:.2f} MB, SHA-256: `{sha}`. "
              "A model file must never be loaded from an untrusted source, because loading a pickle can run code.\n")
              