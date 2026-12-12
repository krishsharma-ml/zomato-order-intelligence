from functools import partial

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.eta_utils import md, write_section

write_section = partial(write_section, path="reports/partC_customer_intelligence.md")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
CHOSEN_K = 3          # confirm against the table below (elbow + Dunn index)

cust = pd.read_csv("data/customers.csv")
X = StandardScaler().fit_transform(cust[FEATS])

# ---- task 1: K-Means for K = 2..7, WSS and the Dunn index from its definition ----
D = squareform(pdist(X))                      # all pairwise distances between customers


def dunn(labels):
    same = labels[:, None] == labels[None, :]
    return float(D[~same].min() / D[same].max())     # min between-cluster / max within-cluster distance


rows, prev = [], None
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    wss = float(km.inertia_)
    rows.append({"K": k, "wss": wss, "wss_drop_from_previous_K": (prev - wss) if prev else None,
                 "dunn_index": dunn(km.labels_)})
    prev = wss
ktab = pd.DataFrame(rows).fillna("-")
print(ktab.to_string(index=False))
best_dunn_k = int(pd.DataFrame(rows).loc[pd.DataFrame(rows)["dunn_index"].idxmax(), "K"])
print("K with the highest Dunn index:", best_dunn_k, "| chosen K:", CHOSEN_K)

# ---- task 2: profiles for the chosen K ----
km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42).fit(X)
cust["cluster"] = km.labels_
means = cust.groupby("cluster")[FEATS].mean()
promo_c, night_c = means["promo_share"].idxmax(), means["late_night_share"].idxmax()
assert promo_c != night_c
other_c = [c for c in means.index if c not in (promo_c, night_c)][0]
names = {promo_c: "Frequent promo hunters", night_c: "Late-night big spenders", other_c: "Occasional budget buyers"}
actions = {
    "Frequent promo hunters": "Send targeted promo codes and loyalty offers; they order often and respond to discounts, so protect margin with minimum basket values.",
    "Late-night big spenders": "Promote premium late-night menus and make sure riders and kitchens are staffed after 10 pm.",
    "Occasional budget buyers": "Use a re-engagement push (small first-order-of-the-week discount) to raise their order frequency.",
}
prof = means.round(2).copy()
prof.insert(0, "size", cust["cluster"].value_counts().sort_index())
prof.insert(1, "share_pct", (100 * prof["size"] / len(cust)).round(1))
prof.insert(0, "segment", [names[c] for c in prof.index])
prof["action"] = [actions[names[c]] for c in prof.index]
prof = prof.reset_index().rename(columns={"cluster": "cluster_id"})
print(prof.drop(columns="action").to_string(index=False))

# ---- PCA on the four standardised features ----
pca = PCA(random_state=42).fit(X)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
cum = np.cumsum(evr)
n95 = int(np.argmax(cum >= 0.95)) + 1
pca_tab = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))],
                        "explained_variance_ratio": evr, "cumulative": cum})
cent = pca.transform(km.cluster_centers_)[:, :2]
cent_tab = pd.DataFrame({"segment": [names[c] for c in range(CHOSEN_K)], "PC1": cent[:, 0], "PC2": cent[:, 1]})
print(pca_tab.to_string(index=False))
print(f"components needed for 95% of the variance: {n95} | ratios sum to {evr.sum():.6f}")
print(cent_tab.to_string(index=False))

write_section("segmentation", "# Part C: customer segmentation, anomaly detection and recommendation\n\n"
              "## K-Means segmentation\n\nThe four behavioural columns of customers.csv were standardised. K-Means "
              "(n_init=10, seed 42) was run for K = 2 to 7. WSS is the within-cluster sum of squares. The Dunn index is "
              "computed from its definition: the minimum distance between points of different clusters divided by the "
              "maximum distance between two points of the same cluster.\n\n" + md(ktab) +
              f"\n\nHighest Dunn index at K = {best_dunn_k}. Chosen K = {CHOSEN_K}.\n")
write_section("profiles", "## Segment profiles (original, unscaled means)\n\n" + md(prof) + "\n")
write_section("pca", "## PCA on the four standardised features\n\n" + md(pca_tab) +
              f"\n\nThe explained-variance ratios sum to {evr.sum():.6f}. Components needed to keep 95% of the variance: {n95}.\n\n"
              "Centroids in the first two principal components:\n\n" + md(cent_tab) + "\n")