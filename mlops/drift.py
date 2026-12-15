from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.eta_utils import md, write_section

write_section = partial(write_section, path="reports/partE_serving_and_responsible_ai.md")
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL = {"prep_time_min"}          # excluded by the leakage register (known only after cooking)
CATS = ["clear", "rain", "heavy_rain", "missing"]


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def _shares(counts):
    s = counts / counts.sum()
    s = s.astype(float)
    s[s == 0] += 1e-4                      # empty bins
    return s


def psi_numeric(ref, act):
    ref, act = ref.dropna().to_numpy(float), act.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))     # 10 bins on the reference quantiles, duplicates dropped
    bins = len(edges) - 1
    if bins <= 1:
        return 0.0, 1                       # a single bin: PSI is 0 by definition
    inner = edges[1:-1]
    e = _shares(np.bincount(np.searchsorted(inner, ref, side="right"), minlength=bins))
    a = _shares(np.bincount(np.searchsorted(inner, act, side="right"), minlength=bins))
    return float(np.sum((a - e) * np.log(a / e))), bins


def psi_weather(ref, act):
    f = lambda s: _shares(s.fillna("missing").value_counts().reindex(CATS, fill_value=0).to_numpy())
    e, a = f(ref), f(act)
    return float(np.sum((a - e) * np.log(a / e))), len(CATS)


def drift_table(ref, cur):
    rows = []
    for c in NUMERIC:
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna())
        psi, bins = psi_numeric(ref[c], cur[c])
        rows.append({"feature": c, "role": "not a model feature" if c in NOT_MODEL else "model feature",
                     "ks_statistic": ks.statistic, "ks_p_value": ks.pvalue, "psi": psi, "bins": bins, "flag": flag(psi)})
    psi, bins = psi_weather(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (4 categories)", "role": "model feature", "ks_statistic": "-", "ks_p_value": "-",
                 "psi": psi, "bins": bins, "flag": flag(psi)})
    return pd.DataFrame(rows)


def shifted_copy(test):
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    heavy = (s["weather"] == "heavy_rain").to_numpy()
    need = target - int(heavy.sum())
    pick = np.random.default_rng(42).choice(np.flatnonzero(~heavy), size=need, replace=False)
    s.iloc[pick, s.columns.get_loc("weather")] = "heavy_rain"
    assert int((s["weather"] == "heavy_rain").sum()) == target
    print(f"shifted copy: heavy_rain {int(heavy.sum())} -> {target} of {len(s)} rows ({need} rows relabelled)")
    return s


if __name__ == "__main__":
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    print("missing weather: train", int(train.weather.isna().sum()), "of", len(train), "| test", int(test.weather.isna().sum()), "of", len(test))
    a, b = drift_table(train, test), drift_table(train, shifted_copy(test))
    print("\n(a) train vs test\n", a.to_string(index=False))
    print("\n(b) train vs shifted test\n", b.to_string(index=False))
    write_section("title", "# Part E: serving, MLOps and responsible AI\n")
    write_section("drift", "## Drift detection\n\nReference = data/train.csv. PSI uses 10 bins on the reference quantiles "
                  "(duplicate edges dropped, so the real number of bins is shown; 1e-4 added to empty bins); a single bin gives PSI 0. "
                  "Weather PSI uses the categories clear, rain, heavy_rain and missing. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, "
                  "above 0.2 significant drift. prep_time_min is monitored as a data input but is not a model feature.\n\n"
                  "### (a) Training data vs the test set\n\n" + md(a) +
                  "\n\n### (b) Training data vs a shifted test set (distance_km + 4, heavy_rain raised to 25% of rows)\n\n" + md(b) + "\n")