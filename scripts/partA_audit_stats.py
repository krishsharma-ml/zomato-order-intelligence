import numpy as np
import pandas as pd
from scipy import stats
from src.cleaning import load_raw, clean_orders, MISS_COLS, CITIES


def md(df, nd=4):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(
            f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def decision(p, yes, no):
    return yes if p < 0.05 else no


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
tr = pd.read_csv("data/train_imputed.csv")
te = pd.read_csv("data/test_imputed.csv")   # used only for the row/missing log below

# ---- finish the cleaning-log table (outlier + imputation steps of task 4) ----
miss = lambda d: int(d[MISS_COLS].isna().sum().sum())
rep = open("reports/partA_data_audit.md").read().split("| 5 flag outliers")[0]
rep += (f"| 5 flag outliers (train {int(train.is_value_outlier.sum())} / "
        f"test {int(test.is_value_outlier.sum())} flagged, kept) | {len(train)+len(test)} | {miss(train)+miss(test)} |\n")
rep += f"| 6 impute with training medians/mode | {len(tr)+len(te)} | {miss(tr)+miss(te)} |\n"
rep += ("\nOutlier fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR) and all imputation values are computed on the "
        "training set only and applied to both sets. The test set is never used for any statistic below.\n")

# ---- task 5: merge + groupby tables ----
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns="city")
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert (m["_merge_restaurant"] != "left_only").all()
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_customer"] != "left_only").all()
print("merge ok, rows:", len(m))

t5a = (m.groupby(["city", "weather"])
        .agg(mean_delivery_min=("delivery_time_min", "mean"),
             orders=("delivery_time_min", "size"),
             cancel_rate=("cancelled", "mean")).reset_index())
t5b = (m.assign(over60=m["delivery_time_min"] > 60).groupby("city")["over60"]
        .mean().mul(100).rename("pct_over_60_min").reset_index())
rep += "\n## Task 5: merge and group tables (training set)\n\n"
rep += "Left joins with indicators `_merge_restaurant` and `_merge_customer`; no row was left_only.\n\n"
rep += md(t5a) + "\n\n" + md(t5b) + "\n"

# ---- task 6: NumPy recomputation ----
y = m["delivery_time_min"].to_numpy()
c = m["city"].to_numpy()
w = m["weather"].to_numpy()
cities, weathers = np.unique(c), np.unique(w)
pct_np = np.array([(y[c == ci] > 60).mean() * 100 for ci in cities])
mask = (c[:, None] == cities)[:, :, None] & (w[:, None] == weathers)[:, None, :]
mat_np = (y[:, None, None] * mask).sum(axis=0) / mask.sum(axis=0)

pct_pd = t5b.sort_values("city")["pct_over_60_min"].to_numpy()
mat_pd = m.pivot_table(index="city", columns="weather", values="delivery_time_min",
                       aggfunc="mean").sort_index().sort_index(axis=1).to_numpy()
d1, d2 = np.abs(pct_np - pct_pd).max(), np.abs(mat_np - mat_pd).max()
assert d1 < 1e-6 and d2 < 1e-6
print("max abs diff numpy vs pandas: pct", d1, "matrix", d2)
mat_df = pd.DataFrame(mat_np, columns=weathers); mat_df.insert(0, "city", cities)
rep += "\n## Task 6: NumPy check\n\n"
rep += f"Boolean masks and axis operations, no row loops. Maximum absolute difference to pandas: {d1:.2e} (percentages) and {d2:.2e} (5 by 3 matrix).\n\n"
rep += md(mat_df) + "\n"

# ---- task 7: EDA ----
sk = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_before_log": [stats.skew(tr.delivery_time_min), stats.skew(tr.order_value_inr)],
    "skew_after_log": [stats.skew(np.log(tr.delivery_time_min)), stats.skew(np.log(tr.order_value_inr))]})
num = (m.select_dtypes("number")
        .drop(columns=["order_id", "customer_id", "restaurant_id", "delivery_time_min", "cancelled", "refund_issued"]))
cor = num.corrwith(m["delivery_time_min"])
top3 = cor.reindex(cor.abs().sort_values(ascending=False).index).head(3)
top3 = pd.DataFrame({"feature": top3.index, "pearson_r": top3.values})

raw = load_raw()
dd = raw.drop_duplicates()
cleaned, _ = clean_orders(raw)
bad_date = ~dd["order_ts"].astype(str).str.match(r"^\d{4}-")
bad_city = ~dd["city"].isin(CITIES)
bad_val = dd["order_value_inr"].astype(str).str.startswith("INR")
ts = cleaned["order_ts"]
n_out = int(((ts < "2026-01-01 00:00") | (ts > "2026-04-30 23:59")).sum())
dq = pd.DataFrame([
    ["accuracy", "impossible values: items = 0 and distance_km < 0",
     int((dd["items"] == 0).sum() + (dd["distance_km"] < 0).sum()), "cleaning step 4"],
    ["completeness", "missing cells in distance_km, prep_time_min, rider_load, weather (incl. text NA)",
     int(dd[MISS_COLS].isna().sum().sum() + (dd["weather"] == "NA").sum()),
     "step 2 (NA to missing); training medians/mode later"],
    ["consistency", "dd/mm/YYYY dates, city case/space/Bangalore, order value stored as text (rows with at least one)",
     int((bad_date | bad_city | bad_val).sum()), "steps 2 and 3"],
    ["timeliness", "timestamps outside 2026-01-01 to 2026-04-30", n_out, "none needed"],
    ["uniqueness (extra)", "exact duplicate rows", int(raw.duplicated().sum()), "cleaning step 1"]],
    columns=["dimension", "defect found", "rows affected", "fixed by"])
rep += "\n## Task 7: exploratory analysis (training set)\n\n### Skewness\n\n" + md(sk)
rep += "\n\n### Three features most correlated with delivery_time_min\n\n" + md(top3)
rep += "\n\n(IDs, the target and the outcome columns cancelled and refund_issued are excluded from this ranking.)\n"
rep += "\n### Data-quality table\n\n" + md(dq) + "\n"

# ---- task 8: hypothesis tests ----
clr = tr.loc[tr.weather == "clear", "delivery_time_min"]
rn = tr.loc[tr.weather == "rain", "delivery_time_min"]
sh1 = stats.shapiro(clr.sample(500, random_state=42))
sh2 = stats.shapiro(rn.sample(500, random_state=42))
normal = sh1.pvalue > 0.05 and sh2.pvalue > 0.05
if normal:
    r1, name1 = stats.ttest_ind(clr, rn), "independent two-sample t-test"
    stat1 = r1.statistic
else:
    r1, name1 = stats.mannwhitneyu(clr, rn, alternative="two-sided"), "Mann-Whitney U test"
    stat1 = r1.statistic
groups = [g["delivery_time_min"].to_numpy() for _, g in tr.groupby("city")]
if normal:
    r2, name2 = stats.f_oneway(*groups), "one-way ANOVA"
else:
    r2, name2 = stats.kruskal(*groups), "Kruskal-Wallis test"
ct = pd.crosstab(tr["payment_mode"], tr["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(ct)
n, mean, s = len(tr), tr["delivery_time_min"].mean(), tr["delivery_time_min"].std(ddof=1)
half = 1.96 * s / np.sqrt(n)

rep += "\n## Task 8: hypothesis tests (training set, alpha = 0.05)\n\n"
rep += f"### Test 1: clear vs rain\n\nShapiro-Wilk on 500 sampled rows each: clear W = {sh1.statistic:.4f}, p = {sh1.pvalue:.3e}; rain W = {sh2.statistic:.4f}, p = {sh2.pvalue:.3e}. "
rep += ("Both samples look normal, so the t-test is used.\n\n" if normal else
        "At least one sample departs from normality, so the rank-based Mann-Whitney U test is used instead of the t-test.\n\n")
rep += (f"- H0: mean delivery time is the same in clear and rain weather\n- H1: the means differ\n"
        f"- Test: {name1} on all clear ({len(clr)}) and rain ({len(rn)}) orders; statistic = {stat1:.4f}; p = {r1.pvalue:.3e}\n"
        f"- Decision: {decision(r1.pvalue, 'reject H0 - rainy-weather orders really take a different time, so the ETA must account for weather.', 'fail to reject H0 - no evidence that weather changes delivery time.')}\n"
        f"- Type I error: concluding rain changes delivery time when it does not. Type II error: missing a real weather effect.\n\n")
rep += (f"### Test 2: five cities\n\n- H0: mean delivery time is equal in all five cities\n- H1: at least one city differs\n"
        f"- Test: {name2}; statistic = {r2.statistic:.4f}; p = {r2.pvalue:.3e}\n"
        f"- Decision: {decision(r2.pvalue, 'reject H0 - cities differ, so city-level ETA handling may be needed.', 'fail to reject H0 - the data show no city differences, so one ETA model for all cities is reasonable.')}\n\n")
rep += "### Test 3: payment_mode vs cancelled (chi-square)\n\nObserved:\n\n" + md(ct.reset_index())
rep += "\n\nExpected:\n\n" + md(pd.DataFrame(exp, columns=ct.columns, index=ct.index).reset_index(), 2)
rep += (f"\n\n- H0: payment mode and cancellation are independent\n- H1: they are associated\n"
        f"- chi-square = {chi2:.4f}, dof = {dof}, p = {p3:.3e}\n"
        f"- Decision: {decision(p3, 'reject H0 - cancellation rates differ by payment mode.', 'fail to reject H0 - no evidence that cancellation depends on payment mode.')}\n"
        "- Association is not causation: other factors (for example order value or distance) may differ across payment modes and drive cancellations.\n\n")
rep += (f"### Test 4: 95% confidence interval\n\nmean = {mean:.4f}, s = {s:.4f}, n = {n}; "
        f"CI = {mean:.4f} +/- 1.96 x s/sqrt(n) = [{mean-half:.4f}, {mean+half:.4f}] minutes.\n\n"
        "Interpretation: if we repeated the sampling many times, about 95% of such intervals would contain the true mean; "
        "it does not mean there is a 95% chance this one interval contains it.\n")

open("reports/partA_data_audit.md", "w").write(rep)
print("report written. Test 1:", name1, "p =", f"{r1.pvalue:.3e}", "| Test 2:", name2, "p =", f"{r2.pvalue:.3e}",
      "| chi2 p =", f"{p3:.3e}", "| CI:", round(mean - half, 3), round(mean + half, 3))