import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from src.features import get_freq_counts, build_pipeline, eta_split, NUMERIC, CATEGORICAL
from src.eta_utils import rmse, cv_rmse, log_run, write_section, md

train = pd.read_csv("data/train.csv")
y = train["delivery_time_min"]
freq = get_freq_counts(train)
tr80, val20 = eta_split(train)          # the one ETA validation split


def evaluate(run_id, name, model, params, linear, notes=""):
    pipe = build_pipeline(model, freq, linear=linear)
    cv_m, cv_s = cv_rmse(pipe, train, y)
    pipe.fit(tr80, tr80["delivery_time_min"])
    v = rmse(val20["delivery_time_min"], pipe.predict(val20))
    log_run(run_id, name, params, cv_m, cv_s, v, notes)
    return cv_m, cv_s, v


# ---- linear regression ----
cv_m, cv_s, v = evaluate("lin_01", "LinearRegression", LinearRegression(), {}, True,
                         "plain linear model, drop='first' dummies")
print(f"LinearRegression  cv_rmse={cv_m:.4f} (+/-{cv_s:.4f})  val_rmse={v:.4f}")

full = build_pipeline(LinearRegression(), freq, linear=True).fit(train, y)
names = full["prep"].get_feature_names_out()
coef = full["model"].coef_
scale = dict(zip(NUMERIC, full["prep"].named_transformers_["num"]["sc"].scale_))
enc = full["prep"].named_transformers_["cat"]["oh"]
baseline = {c: enc.categories_[i][enc.drop_idx_[i]] for i, c in enumerate(CATEGORICAL)}

top = pd.Series(coef, index=names).abs().sort_values(ascending=False).head(3).index
rows = []
for n in top:
    c = pd.Series(coef, index=names)[n]
    if n.startswith("num__"):
        f = n[5:]
        meaning = f"{c / scale[f]:+.3f} min for each +1 unit of {f}, others fixed"
    else:
        col = next(k for k in CATEGORICAL if n.startswith("cat__" + k + "_"))
        meaning = f"{c:+.3f} min compared with the baseline category ({col} = {baseline[col]})"
    rows.append((n, round(float(c), 4), meaning))
coef_df = pd.DataFrame(rows, columns=["feature", "fitted_coefficient", "meaning"])
print(coef_df.to_string(index=False))
print("baseline categories:", baseline)

write_section("linear", "## Linear regression\n\n"
              f"5-fold CV RMSE = {cv_m:.4f} (std {cv_s:.4f}); validation RMSE = {v:.4f} minutes.\n\n"
              "Three largest coefficients by absolute value. Numeric features are standardised, so the "
              "meaning column converts them back to minutes per original unit. Dummy coefficients are "
              "differences from the dropped baseline category.\n\n" + md(coef_df) +
              "\n\nBaseline (dropped) categories: " + ", ".join(f"{k} = {x}" for k, x in baseline.items()) + "\n")

# ---- kNN: choose k by 5-fold CV ----
res = []
for k in range(3, 32, 2):
    cv_m, cv_s, v = evaluate(f"knn_k{k:02d}", "KNeighborsRegressor", KNeighborsRegressor(n_neighbors=k),
                             {"n_neighbors": k}, False, "scaled features, full one-hot")
    res.append((k, cv_m, cv_s, v))
knn_df = pd.DataFrame(res, columns=["k", "cv_rmse_mean", "cv_rmse_std", "val_rmse"])
best = knn_df.loc[knn_df["cv_rmse_mean"].idxmin()]
print(knn_df.to_string(index=False))
print("best k by CV:", int(best["k"]), "cv_rmse:", round(best["cv_rmse_mean"], 4))

write_section("knn", "## k-nearest neighbours: choosing k\n\n"
              "Odd k from 3 to 31, 5-fold cross-validation on the training set (shuffle, seed 42).\n\n"
              + md(knn_df) + f"\n\nBest k by mean CV RMSE: {int(best['k'])}.\n")
              \


