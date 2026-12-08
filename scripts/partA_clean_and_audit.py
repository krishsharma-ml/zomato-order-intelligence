import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import (load_raw, clean_orders, check_clean,
                          flag_outliers, impute_train_test)

raw = load_raw()
df, log = clean_orders(raw)
check_clean(df)
print("cleaned rows:", len(df))

train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["cancelled"])
train, test = flag_outliers(train.copy(), test.copy())
print("outliers flagged  train:", int(train["is_value_outlier"].sum()),
      " test:", int(test["is_value_outlier"].sum()))
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

tr_i, te_i = impute_train_test(train, test)
tr_i.to_csv("data/train_imputed.csv", index=False)
te_i.to_csv("data/test_imputed.csv", index=False)
print("train/test rows:", len(train), len(test))

lines = ["| step | rows | missing cells |", "|---|---|---|"]
lines += [f"| {a} | {b} | {c} |" for a, b, c in log]
open("reports/partA_data_audit.md", "w").write("# Part A: data audit\n\n## Cleaning log\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))