from functools import partial

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.eta_utils import md, write_section

write_section = partial(write_section, path="reports/partC_customer_intelligence.md")
U, I = 3000, 80
inter = pd.read_csv("data/interactions.csv")
sparsity = 1 - len(inter) / (U * I)
print(f"ratings: {len(inter)} | sparsity: {sparsity:.4f}")


def fit(df):
    """User means and item-item cosine similarity of mean-centred ratings (unrated = 0)."""
    R, M = np.zeros((U, I)), np.zeros((U, I), dtype=bool)
    R[df.user_id.to_numpy() - 1, df.restaurant_id.to_numpy() - 1] = df.rating.to_numpy()
    M[df.user_id.to_numpy() - 1, df.restaurant_id.to_numpy() - 1] = True
    cnt = M.sum(1)
    umean = np.where(cnt > 0, R.sum(1) / np.maximum(cnt, 1), np.nan)
    C = np.where(M, R - np.nan_to_num(umean)[:, None], 0.0)
    norm = np.sqrt((C ** 2).sum(0))
    den = np.outer(norm, norm)
    S = np.divide(C.T @ C, den, out=np.zeros((I, I)), where=den > 0)
    np.fill_diagonal(S, 0.0)
    return {"M": M, "C": C, "S": S, "umean": umean, "gmean": float(df.rating.mean())}


def predict(m, u, i):
    if np.isnan(m["umean"][u]):
        return m["gmean"]                                  # user without any training rating
    rated = np.where(m["M"][u])[0]
    sims = m["S"][i, rated]
    keep = sims > 0
    if not keep.any():
        return float(m["umean"][u])                        # no neighbour with positive similarity
    rated, sims = rated[keep], sims[keep]
    top = np.lexsort((rated, -sims))[:10]                  # highest similarity, ties -> smaller restaurant_id
    nb, s = rated[top], sims[top]
    return float(m["umean"][u] + (s * m["C"][u, nb]).sum() / np.abs(s).sum())


tr, te = train_test_split(inter, test_size=0.2, random_state=42)
model = fit(tr)
u0, i0, y = te.user_id.to_numpy() - 1, te.restaurant_id.to_numpy() - 1, te.rating.to_numpy()
rmse_global = float(np.sqrt(np.mean((y - model["gmean"]) ** 2)))
pred = np.array([predict(model, u, i) for u, i in zip(u0, i0)])
rmse_item = float(np.sqrt(np.mean((y - pred) ** 2)))
print(f"test RMSE: global mean {rmse_global:.4f} | item-based {rmse_item:.4f}")

# refit on ALL ratings for the final top-5 lists
full = fit(inter)
tops, lines = [], []
for user in (1, 2, 3):
    u = user - 1
    cand = [i for i in range(I) if not full["M"][u, i]]
    preds = sorted(((round(predict(full, u, i), 6), i + 1) for i in cand), key=lambda t: (-t[0], t[1]))[:5]
    print(f"user {user} ({int(full['M'][u].sum())} ratings): {[(r, p) for p, r in preds]}")
    for rank, (p, r) in enumerate(preds, 1):
        tops.append({"user_id": user, "rank": rank, "restaurant_id": r, "predicted_rating": p})
tops = pd.DataFrame(tops)

write_section("recommender", "## Item-based collaborative filtering\n\n"
              f"Matrix sparsity: {sparsity:.4f} ({len(inter)} ratings out of {U} x {I} possible).\n\n"
              "Method: 20% of the ratings were held out at random (seed 42). Each user's ratings were mean-centred with that "
              "user's training mean; item-item cosine similarity was computed between the centred restaurant columns "
              "(unrated = 0). A rating for user u and restaurant i = u's mean + sum(similarity x centred rating) / sum(|similarity|) "
              "over u's (at most) 10 most similar rated restaurants with positive similarity (ties: smaller restaurant_id). "
              "No positive-similarity neighbour: u's mean; a user with no training rating: the global training mean.\n\n"
              + md(pd.DataFrame([{"predictor": "global mean", "test_rmse": rmse_global},
                                 {"predictor": "item-based", "test_rmse": rmse_item}])) +
              "\n\nTop 5 restaurants per user (similarities and user means refitted on all ratings; restaurants the user already "
              "rated are excluded; ties broken by smaller restaurant_id):\n\n" + md(tops) + "\n")