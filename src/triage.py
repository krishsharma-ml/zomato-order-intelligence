import json
import re
from pathlib import Path

from src.llm import chat

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
SYSTEM = "You are a support-ticket classifier. Reply with JSON only."


def classify_ticket(text, prompt):
    """Greedy decoding, parse the JSON, validate the label. Returns (label or None, raw_output)."""
    raw = chat(SYSTEM, prompt.replace("{ticket}", text), max_new_tokens=24)
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None, raw
    try:
        label = json.loads(m.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None, raw
    return (label if label in LABELS else None), raw