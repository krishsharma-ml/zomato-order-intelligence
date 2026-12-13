from functools import partial

import pandas as pd

from src.eta_utils import md, write_section
from src.retrieval import CE_MODEL, load_golden, retrieve_all

write_section = partial(write_section, path="reports/partD_support_assistant.md")
names = ["dense", "bm25", "hybrid", "hybrid+cross-encoder"]
rows, ranks, tops = [], {n: [] for n in names}, []
for n_q, g in enumerate(load_golden(), start=1):
    q, exp = g["question"], g["expected_doc_id"]
    res = retrieve_all(q)
    row = {"#": n_q, "question": q, "expected": exp}
    for n in names:
        rank = res[n].index(exp) + 1 if exp in res[n] else None
        ranks[n].append(rank)
        row[n] = rank if rank else "miss"
        if rank is None or rank > 3:
            tops.append((n_q, q, exp, n, rank, res[n][:3]))
    rows.append(row)
table = pd.DataFrame(rows)

summary = pd.DataFrame([{"retriever": n,
                         "hit_rate_at_3": sum(r is not None and r <= 3 for r in ranks[n]) / len(ranks[n]),
                         "mrr": sum((1 / r) if r else 0 for r in ranks[n]) / len(ranks[n])} for n in names])
print(table.drop(columns="question").to_string(index=False))
print(summary.to_string(index=False))
print("\nquestions where a retriever places the expected document outside the top 3:")
for t in tops:
    print(f"  Q{t[0]} '{t[1]}' expected {t[2]} | {t[3]}: rank {t[4] or 'miss'} | its top 3: {t[5]}")

write_section("retrieval", "## Retrieval strategies\n\n"
              "(a) dense cosine retrieval; (b) BM25 over tokens from re.findall(r'[a-z0-9]+', text.lower()), only documents with a "
              "positive score; (c) hybrid: reciprocal rank fusion of the top 10 of each, score = 1/(60 + rank_dense) + 1/(60 + rank_bm25); "
              f"(d) the hybrid top 10 re-ordered by the cross-encoder {CE_MODEL}. Entries are the rank of the expected document "
              "within the top 10, or 'miss'.\n\n" + md(table) + "\n\nHit Rate at 3 and Mean Reciprocal Rank (1/rank, 0 for a miss), "
              "computed from the table above:\n\n" + md(summary) + "\n")