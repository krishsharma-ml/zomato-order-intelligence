import json
import re
from pathlib import Path

from src.llm import chat

DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUBRIC = Path("prompts/judge_rubric.txt").read_text(encoding="utf-8")


def _toks(t):
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def stub_judge(question, reference, context, answer):
    """Deterministic overlap-based scorer (used when the model output cannot be parsed)."""
    a, r, c, q = _toks(answer), _toks(reference), _toks(context), _toks(question)
    scale = lambda x: int(max(1, min(5, 1 + round(4 * x))))
    acc = scale(len(a & r) / max(len(r), 1) / 0.6)
    grd = scale(len(a & c) / max(len(a), 1)) if c else 3
    rel = scale(len(a & (q | r)) / max(len(a), 1) / 0.6)
    return {d: {"score": s, "reason": "overlap-based stub"} for d, s in
            zip(DIMS, [acc, grd, rel, 5, 5])}


def judge(question, reference, context, answer):
    prompt = (RUBRIC.replace("{question}", question).replace("{reference}", reference)
              .replace("{context}", context or "(none)").replace("{answer}", answer))
    raw = chat("You are a strict evaluator. Reply with JSON only.", prompt, max_new_tokens=260)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        data = json.loads(m.group(0))
        scores = {d: {"score": int(data[d]["score"]), "reason": str(data[d].get("reason", ""))[:80]} for d in DIMS}
        assert all(1 <= scores[d]["score"] <= 5 for d in DIMS)
        return scores, "model"
    except Exception:
        return stub_judge(question, reference, context, answer), "stub-fallback"