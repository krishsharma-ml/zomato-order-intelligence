from functools import partial

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text

from src.eta_utils import md, write_section
from src.features import build_features, get_freq_counts, make_preprocessor

write_section = partial(write_section, path="reports/partB_cancel_risk.md")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
ytr, yte = train["cancelled"], test["cancelled"]
freq = get_freq_counts(train)

pre = Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
                ("prep", make_preprocessor(linear=False))])
Xtr, Xte = pre.fit_transform(train), pre.transform(test)
names = list(pre["prep"].get_feature_names_out())

full = DecisionTreeClassifier(criterion="gini", random_state=42).fit(Xtr, ytr)
pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=40, random_state=42).fit(Xtr, ytr)

rows = []
for label, t in [("unpruned (no depth limit)", full), ("pruned (max_depth=4, min_samples_leaf=40)", pruned)]:
    tr_ap = average_precision_score(ytr, t.predict_proba(Xtr)[:, 1])
    te_ap = average_precision_score(yte, t.predict_proba(Xte)[:, 1])
    rows.append({"tree": label, "depth": t.get_depth(), "leaves": t.get_n_leaves(),
                 "train_pr_auc": tr_ap, "test_pr_auc": te_ap, "train_test_gap": tr_ap - te_ap})
res = pd.DataFrame(rows)
print(res.to_string(index=False))

# Gini of the root node by hand: 1 - sum of squared class proportions
p1 = float(ytr.mean())
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(full.tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"root Gini by hand = {gini_hand:.6f}, library = {gini_lib:.6f}  -> equal within 1e-9")

rules = export_text(pruned, feature_names=names, max_depth=4)
print(rules)

write_section("tree", "## Decision tree and pruning\n\n" + md(res) +
              f"\n\nRoot node Gini impurity by hand: 1 - (p0^2 + p1^2) with p1 = {p1:.4f} gives {gini_hand:.6f}; "
              f"the library reports {gini_lib:.6f}. They are equal within 1e-9 (asserted).\n\n"
              "Pruned tree rules (depth at most 4):\n\n```text\n" + rules + "```\n")