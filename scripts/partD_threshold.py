import json
from functools import partial

import pandas as pd

from src.eta_utils import md, write_section
from src.retrieval import dense, load_golden

write_section = partial(write_section, path="reports/partD_support_assistant.md")
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
types = [o["type"] for o in oos]
assert types.count("near-domain") >= 3 and types.count("far-domain") >= 3 and len(oos) == 8

gold = load_golden()
gold_sim = [dense(g["question"])[0][1] for g in gold]
oos_sim = [dense(o["question"])[0][1] for o in oos]

rows = []
for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    answered = sum(s >= t for s in gold_sim)
    refused = sum(s < t for s in oos_sim)
    rows.append({"threshold": t, "golden_answered": f"{answered}/16", "golden_answered_share": answered / 16,
                 "oos_refused": f"{refused}/8", "oos_refused_share": refused / 8,
                 "combined_rate": (answered + refused) / 24, "_n": answered + refused})
tab = pd.DataFrame(rows)
best = tab.loc[tab["_n"].idxmax()]            # idxmax returns the first (lowest) threshold on ties
tab = tab.drop(columns="_n")
print(tab.to_string(index=False))
print("chosen threshold:", best["threshold"], "| combined rate:", round(best["combined_rate"], 4))
json.dump({"threshold": float(best["threshold"])}, open("models/rag_threshold.json", "w"), indent=1)

sims = pd.DataFrame({"question": [o["question"] for o in oos], "type": types, "top_dense_similarity": oos_sim})
print(sims.to_string(index=False))
print("lowest top similarity among golden questions:", round(min(gold_sim), 4),
      "| highest among out-of-scope:", round(max(oos_sim), 4))

write_section("threshold", "## Grounded answers and the similarity-threshold guardrail\n\n"
              "answer(question) retrieves with the best retriever from the comparison (hybrid + cross-encoder), builds the augmented "
              "prompt in prompts/rag_answer.txt and generates with Qwen2.5-0.5B-Instruct (greedy decoding). Before generating, if the top dense "
              "cosine similarity (1 - distance) is below the threshold, it returns exactly: "
              "`I don't have information about that. Please contact support.`\n\n"
              "Sweep over the 16 golden questions and the 8 out-of-scope questions (data/oos_questions.json; 4 near-domain, 4 far-domain). "
              "Combined rate = (golden answered + out-of-scope refused) / 24.\n\n" + md(tab) +
              f"\n\nChosen threshold: **{best['threshold']}** (highest combined rate; the lowest threshold wins ties).\n\n"
              "Top dense similarity of each out-of-scope question:\n\n" + md(sims) + "\n")