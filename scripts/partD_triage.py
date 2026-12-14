import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.eta_utils import md, write_section
from src.triage import LABELS, classify_ticket

write_section = partial(write_section, path="reports/partD_support_assistant.md")
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)             # the 100 evaluation tickets
sample_texts = set(sample["text"])

# ---- few-shot examples: one per category, texts that are NOT in the evaluation sample ----
rng = np.random.default_rng(42)
examples = []
for c in LABELS:
    unused = sorted(set(tickets.loc[tickets["category"] == c, "text"]) - sample_texts)
    assert len(unused) >= 11, f"{c}: only {len(unused)} unused texts"
    examples.append((rng.choice(unused), c))
assert all(t not in sample_texts for t, _ in examples)      # disjoint by text, not by ticket_id
print("few-shot examples (text-disjoint from the 100 evaluation tickets):")
for t, c in examples:
    print(f"  [{c}] {t}")

zero = Path("prompts/triage_zero_shot.txt").read_text(encoding="utf-8")
shots = "\n".join(f'Ticket: {t}\n{{"category": "{c}"}}\n' for t, c in examples)
few = zero.replace("Ticket: {ticket}", "Worked examples:\n\n" + shots + "\nNow classify this ticket.\n\nTicket: {ticket}")
Path("prompts/triage_few_shot.txt").write_text(few, encoding="utf-8")

# ---- evaluate both prompts on exactly the same 100 tickets ----
out, report = {}, "## Ticket triage (Qwen2.5-0.5B-Instruct, greedy decoding)\n\n" \
    "Both prompts were evaluated on exactly the same 100 tickets (`tickets.sample(100, random_state=42)`). " \
    "An unparsable output or a label outside the six counts as an error (invalid). " \
    "The six few-shot examples were checked by text (not by ticket_id) to be absent from the evaluation sample.\n\n"
rows = []
for name, prompt in [("zero-shot", zero), ("few-shot", few)]:
    preds = [classify_ticket(t, prompt)[0] for t in sample["text"]]
    y, p = sample["category"].tolist(), [x if x else "invalid" for x in preds]
    acc = accuracy_score(y, p)
    invalid = sum(x == "invalid" for x in p) / len(p)
    pr, rc, _, sup = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y, p, labels=LABELS)
    print(f"\n{name}: accuracy={acc:.3f} invalid rate={invalid:.3f}")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    rows.append({"prompt": name, "accuracy": acc, "invalid_rate": invalid})
    per = pd.DataFrame({"class": LABELS, "precision": pr, "recall": rc, "support": sup})
    cmt = pd.DataFrame(cm, columns=[f"pred {l}" for l in LABELS]); cmt.insert(0, "actual", LABELS)
    report += f"### {name}\n\nAccuracy {acc:.3f}; invalid-output rate {invalid:.3f}.\n\nPer-class precision and recall:\n\n" \
              + md(per) + "\n\nConfusion matrix (rows = actual, columns = predicted; invalid outputs are not in the 6 x 6 matrix):\n\n" \
              + md(cmt) + "\n\n"
print(pd.DataFrame(rows).to_string(index=False))
write_section("triage", report + "### Summary\n\n" + md(pd.DataFrame(rows)) + "\n")