"""
logs/iteration_log.md: one entry per iteration, in the table format INSTRUCTIONS.md requires.

Each entry sits between `<!-- iteration:N -->` markers, so rerunning an iteration replaces
its entry instead of adding a second one.
"""

import re
from pathlib import Path

HEADER = """# Iteration Log

Every training configuration change, why it was made, and its effect on the eval metrics.
Iteration 1 is the pre-trained baseline that every later iteration is compared against.
"""

FIELDS = ("Change", "Reason", "Metric Before", "Metric After", "Delta", "Keep?")


def summarize(m: dict) -> str:
    """A one-line metric summary for the log table."""
    parts = [("Cohen's d", m.get("effect_size")), ("FPR", m.get("false_positive_rate")), ("margin", m.get("margin")),
             ("AUC", m.get("auc_roc")), ("purity", m.get("cluster_purity"))]
    return ", ".join(f"{name} = {v:.4f}" for name, v in parts if v is not None)


def write_entry(path: Path, iteration: int, title: str, values: dict[str, str]) -> None:
    lines = [f"<!-- iteration:{iteration} -->", f"## Iteration Log Entry — Iteration {iteration}: {title}", "",
             "| Field | Value |", "| --- | --- |"]
    lines += [f"| {f} | {values.get(f, '—')} |" for f in FIELDS]
    lines.append(f"<!-- /iteration:{iteration} -->")
    entry = "\n".join(lines)

    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else HEADER
    pattern = re.compile(rf"<!-- iteration:{iteration} -->.*?<!-- /iteration:{iteration} -->", re.S)
    if pattern.search(text):
        text = pattern.sub(lambda _: entry, text)
    else:
        text = text.rstrip() + "\n\n" + entry + "\n"
    path.write_text(text, encoding="utf-8")
