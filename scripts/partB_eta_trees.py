import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

from src.features import build_pipeline, eta_split, get_freq_counts
from src.eta_utils import cv_rmse, log_run, md, rmse, write_section

train = pd.read_csv("data/train.csv")
y = train["delivery_time_min"]
freq = get_freq_counts(train)
tr80, val20 = eta_split(train)
ytr, yval = tr80["delivery_time_min"], val20["delivery_time_min"]

# ---------------- random forest (OOB on the 80% part) ----------------
rf_params = dict(n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=-1)
cv_m, cv_s = cv_rmse(build_pipeline(RandomForestRegressor(**rf_params), freq, linear=False), train, y)
rf_pipe = build_pipeline(RandomForestRegressor(oob_score=True, **rf_params), freq, linear=False)
rf_pipe.fit(tr80, ytr)
rf = rf_pipe["model"]
pred = rf_pipe.predict(val20)
rf_val = rmse(yval, pred)
oob_r2, val_r2 = rf.oob_score_, r2_score(yval, pred)
log_run("rf_01", "RandomForestRegressor", rf_params, cv_m, cv_s, rf_val,
        f"oob_r2={oob_r2:.4f}; min_samples_leaf=10 keeps the saved file small")
print(f"RandomForest cv_rmse={cv_m:.4f} val_rmse={rf_val:.4f}  OOB R2={oob_r2:.4f}  val R2={val_r2:.4f}")

names = rf_pipe["prep"].get_feature_names_out()
Xval = rf_pipe[:-1].transform(val20)
imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf, Xval, yval, n_repeats=5, random_state=42,
                              scoring="neg_root_mean_squared_error", n_jobs=1)
perm_s = pd.Series(perm.importances_mean, index=names).sort_values(ascending=False).head(5)
imp_df = pd.DataFrame({"rank": range(1, 6),
                       "impurity_feature": imp.index, "impurity_importance": imp.values,
                       "permutation_feature": perm_s.index, "permutation_rmse_increase": perm_s.values})
print(imp_df.to_string(index=False))

# ---------------- XGBoost with early stopping on the SAME validation split ----------------
pre = build_pipeline("passthrough", freq, linear=False)[:-1]      # features + preprocessing only
Xtr = pre.fit_transform(tr80)
Xv = pre.transform(val20)
xgb_kw = dict(learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
              random_state=42, n_jobs=-1)
xgb = XGBRegressor(n_estimators=2000, early_stopping_rounds=50, eval_metric="rmse", **xgb_kw)
xgb.fit(Xtr, ytr, eval_set=[(Xv, yval)], verbose=False)
best_it = int(xgb.best_iteration)
xgb_val = rmse(yval, xgb.predict(Xv, iteration_range=(0, best_it + 1)))

# cross-validation WITHOUT early stopping (fixed number of trees = best iteration + 1)
cv_x, cv_xs = cv_rmse(build_pipeline(XGBRegressor(n_estimators=best_it + 1, **xgb_kw), freq, linear=False),
                      train, y)
log_run("xgb_01", "XGBRegressor", {**xgb_kw, "n_estimators": best_it + 1}, cv_x, cv_xs, xgb_val,
        f"early stopping on the ETA validation split, best_iteration={best_it}")
print(f"XGBoost best_iteration={best_it}  val_rmse={xgb_val:.4f}  cv_rmse={cv_x:.4f}")

write_section("trees", "## Tree ensembles\n\n"
              f"Random forest (200 trees, min_samples_leaf=10): out-of-bag R2 = {oob_r2:.4f} on the 80% part; "
              f"R2 on the 20% ETA validation split = {val_r2:.4f}; validation RMSE = {rf_val:.4f}; "
              f"5-fold CV RMSE = {cv_m:.4f}.\n\n"
              f"XGBoost with early stopping on the same validation split: best iteration = {best_it}; "
              f"validation RMSE = {xgb_val:.4f}; CV RMSE (fixed {best_it + 1} trees, no early stopping inside CV) = {cv_x:.4f}.\n\n"
              "Five most important features of the random forest by two methods:\n\n" + md(imp_df) + "\n")