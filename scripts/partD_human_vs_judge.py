import json
from functools import partial

import numpy as np
import pandas as pd

from src.eta_utils import md, write_section

write_section = partial(write_section, path="reports/partD_support_assistant.md")
human = json.load(open("data/human_grades.json", encoding="utf-8"))
assert len(human) == 8 and all(isinstance(h["my_accuracy"], int) and 1 <= h["my_accuracy"] <= 5 for h in human), \
    "fill in my_accuracy (an integer 1 to 5) for all 8 answers in data/human_grades.json"
recs = {r["n"]: r for r in json.load(open("experiments/golden_answers.json", encoding="utf-8"))}

rows = [{"#": h["n"], "my_accuracy": h["my_accuracy"], "judge_accuracy": recs[h["n"]]["scores"]["accuracy"],
         "abs_difference": abs(h["my_accuracy"] - recs[h["n"]]["scores"]["accuracy"])} for h in human]
tab = pd.DataFrame(rows)
mad = float(tab["abs_difference"].mean())
within = float((tab["abs_difference"] <= 1).mean())
print(tab.to_string(index=False))
print(f"mean absolute difference: {mad:.3f} | share within one point: {within:.3f}")
write_section("human", "### My grades against the judge (8 answers, accuracy)\n\n" + md(tab) +
              f"\n\nMean absolute difference: **{mad:.3f}**; share within one point: **{within:.3f}**.\n")