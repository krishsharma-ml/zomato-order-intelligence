import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.assistant import answer
from src.eta_utils import md, write_section
from src.judge import DIMS, judge
from src.retrieval import indexed, load_docs, load_golden, retrieve_all

write_section = partial(write_section, path="reports/partD_support_assistant.md")
by_id = {d["doc_id"]: d for d in load_docs()}
gold = load_golden()

records = []
for n, g in enumerate(gold, start=1):
    q, exp = g["question"], g["expected_doc_id"]
    ids3 = retrieve_all(q)["hybrid+cross-encoder"][:3]
    res = answer(q)
    context = "\n".join(indexed(by_id[i]) for i in res["sources"])
    scores, src = judge(q, indexed(by_id[exp]), context, res["answer"])
    records.append({"n": n, "question": q, "expected": exp, "answer": res["answer"], "refused": res["refused"],
                    "retrieval_hit_at_3": exp in ids3, "judge_source": src,
                    "scores": {d: scores[d]["score"] for d in DIMS},
                    "reasons": {d: scores[d]["reason"] for d in DIMS}})
    print(f"Q{n}: hit@3={exp in ids3} refused={res['refused']} judge={src} accuracy={scores['accuracy']['score']}")
    print("   ", res["answer"][:140])

json.dump(records, open("experiments/golden_answers.json", "w", encoding="utf-8"), indent=1)

means = pd.DataFrame({"dimension": DIMS, "mean_score": [np.mean([r["scores"][d] for r in records]) for d in DIMS]})
n_fb = sum(r["judge_source"] == "stub-fallback" for r in records)
print(means.to_string(index=False))
print(f"judge outputs that could not be parsed (stub fallback used): {n_fb} of {len(records)}")

fail = pd.DataFrame([{"#": r["n"], "question": r["question"],
                      "retrieval_hit_at_3": "yes" if r["retrieval_hit_at_3"] else "no",
                      "guardrail": "refused" if r["refused"] else "answered",
                      "judge_accuracy": r["scores"]["accuracy"]} for r in records])
print(fail.drop(columns="question").to_string(index=False))

# 8 answers for you to grade by hand (written once; your grades are never overwritten)
hp = Path("data/human_grades.json")
if not hp.exists():
    idx = sorted(np.random.default_rng(42).choice(len(records), 8, replace=False).tolist())
    json.dump([{"n": records[i]["n"], "question": records[i]["question"],
                "reference_policy": indexed(by_id[records[i]["expected"]]),
                "assistant_answer": records[i]["answer"], "my_accuracy": None} for i in idx],
              open(hp, "w", encoding="utf-8"), indent=1)
    print("wrote data/human_grades.json: fill in my_accuracy (1 to 5) for the 8 answers")

write_section("judge", "## Evaluation of the assistant\n\n"
              "The assistant (hybrid + cross-encoder retrieval, threshold 0.25, Qwen2.5-0.5B-Instruct) answered the 16 golden questions. "
              "prompts/judge_rubric.txt defines five dimensions scored 1 to 5 with a short reason each; the judge is the same local model. "
              f"Judge outputs that could not be parsed and were scored by the overlap-based stub instead: {n_fb} of {len(records)}.\n\n"
              "Mean score per dimension:\n\n" + md(means) +
              "\n\n### Component-wise failure table\n\nRetrieval hit at 3 = the expected policy is in the top 3 of the hybrid + "
              "cross-encoder retriever; guardrail = whether the similarity threshold answered or refused; judge accuracy = the judge's "
              "accuracy score.\n\n" + md(fail) + "\n")