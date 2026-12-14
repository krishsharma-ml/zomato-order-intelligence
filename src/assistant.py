import json
import os
from pathlib import Path

from src.llm import chat
from src.retrieval import dense, indexed, load_docs, retrieve_all

REFUSAL = "I don't have information about that. Please contact support."
PROMPT = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")


def default_threshold():
    p = Path("models/rag_threshold.json")
    return json.load(open(p))["threshold"] if p.exists() else 0.35


def answer(question, threshold=None, top_k=3):
    thr = default_threshold() if threshold is None else threshold
    d = dense(question)
    top_sim = d[0][1] if d else 0.0
    if top_sim < thr:                                   # guardrail: refuse without generating
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim}
    ids = retrieve_all(question)["hybrid+cross-encoder"][:top_k]
    by_id = {x["doc_id"]: indexed(x) for x in load_docs()}
    context = "\n".join(by_id[i] for i in ids)
    if os.environ.get("ASSISTANT_STUB") == "1":         # deterministic fallback: top policy verbatim
        text = by_id[ids[0]]
    else:
        text = chat("You are a helpful policy assistant.", PROMPT.format(context=context, question=question))
    return {"answer": text, "refused": False, "sources": ids, "top_similarity": top_sim}