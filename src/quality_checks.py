"""
Programmatic data-quality checks (Exploration phase, step 3).

Every check returns a CheckResult. `passed` is True/False for checks with a target and
None for measurements that are only reported (the bias statistics feed scores instead).
"""

import ast
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, pointbiserialr

from models import BASE_CATEGORIES, COMPATIBLE, COMPOUND_CATEGORIES, DatasetMetadata, DatingPair

# Targets from INSTRUCTIONS.md (and the decisions recorded in specs/plan.md)
BALANCE_RANGE = (0.45, 0.55)  # "approximately 50/50"
MAX_DUPLICATE_RATE = 0.01
MIN_PREFERENCE_ITEMS = 300
MIN_BASE_CATEGORY_SHARE = 0.10
MAX_REALISTIC_SHARE = 0.01
COVERAGE_CATEGORIES = tuple(c for c in BASE_CATEGORIES if c != "realistic_example")

# The label each pair type implies. subtle_mismatch and curated_realistic can be either.
EXPECTED_LABEL = {
    "compatible": 1,
    "complex_compatible": 1,
    "llm_judged_compatible": 1,
    "incompatible": 0,
    "dealbreaker": 0,
    "complex_incompatible": 0,
    "llm_judged_incompatible": 0,
}

STOPWORDS = frozenset(
    "i i'm im me my a an the and or but to of in on at for with as is am are be been it its "
    "that this so too also just really very more than much both all any about into who what "
    "when where how not no don't can't i've i'd i'll you your we our they them their he she".split()
)
_WORD = re.compile(r"[a-z][a-z'\-]*")


@dataclass
class CheckResult:
    check_id: str
    name: str
    passed: Optional[bool]
    value: Any
    target: str
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "check_id": self.check_id,
            "name": self.name,
            "passed": self.passed,
            "value": self.value,
            "target": self.target,
            "details": self.details,
        }


# ── Helpers ───────────────────────────────────────────────────────────────────


def pair_key(p: DatingPair) -> tuple[str, str]:
    """The same two statements count as the same pair whichever comes first."""
    return tuple(sorted((p.text_1, p.text_2)))


def words(text: str) -> list[str]:
    return _WORD.findall(DatingPair.body(text).lower())


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS]


def pair_word_count(p: DatingPair) -> int:
    return len(words(p.text_1)) + len(words(p.text_2))


def label_share(pairs: list[DatingPair]) -> float:
    return sum(p.label == COMPATIBLE for p in pairs) / len(pairs) if pairs else 0.0


def normalized_entropy(counts: Iterable[int], n_bins: int) -> float:
    """Shannon entropy of a distribution divided by its maximum, log(n_bins). 0..1."""
    counts = [c for c in counts if c > 0]
    total = sum(counts)
    if total == 0 or n_bins < 2:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts)
    return h / math.log(n_bins)


def cramers_v(groups: list[str], labels: list[int]) -> float:
    """Strength of association between a categorical attribute and the label (0 = none, 1 = total)."""
    levels = sorted(set(groups))
    if len(levels) < 2 or len(set(labels)) < 2:
        return 0.0
    index = {g: i for i, g in enumerate(levels)}
    table = np.zeros((len(levels), 2))
    for g, y in zip(groups, labels):
        table[index[g], y] += 1
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.sum()
    return float(math.sqrt(chi2 / (n * (min(table.shape) - 1))))


def load_preference_items(generator_path: Path) -> set[str]:
    """The preference items the dataset generator draws from (its `self.categories` table).

    Read with ast.literal_eval: the generator script is parsed, never executed.
    """
    tree = ast.parse(Path(generator_path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "categories" for t in node.targets):
            table = ast.literal_eval(node.value)
            return {item.lower() for sub in table.values() for items in sub.values() for item in items}
    raise ValueError(f"No `self.categories` table found in {generator_path}")


# ── Checks ────────────────────────────────────────────────────────────────────


def check_label_balance(pairs: list[DatingPair], file: str) -> CheckResult:
    share = label_share(pairs)
    lo, hi = BALANCE_RANGE
    counts = Counter(p.label for p in pairs)
    return CheckResult(
        "3c", f"Label balance ({file})", lo <= share <= hi, round(share, 4),
        f"compatible share {lo:.0%}–{hi:.0%}",
        {"compatible": counts[1], "incompatible": counts[0]},
    )


def duplicate_stats(pairs: list[DatingPair]) -> dict:
    exact = len(pairs) - len({(p.text_1, p.text_2) for p in pairs})
    any_order = len(pairs) - len({pair_key(p) for p in pairs})
    return {"exact": exact, "any_order": any_order, "rate": any_order / len(pairs) if pairs else 0.0}


def check_duplicates(pairs: list[DatingPair], file: str) -> CheckResult:
    stats = duplicate_stats(pairs)
    return CheckResult(
        "3d", f"Duplicates ({file})", stats["rate"] < MAX_DUPLICATE_RATE, round(stats["rate"], 4),
        f"< {MAX_DUPLICATE_RATE:.0%} (either statement order)",
        {"exact_duplicates": stats["exact"], "duplicates_any_order": stats["any_order"]},
    )


def vocabulary_stats(pairs: list[DatingPair], items: Optional[set[str]]) -> dict:
    texts = [f"{p.text_1.lower()} | {p.text_2.lower()}" for p in pairs]
    distinct_words = len({w for p in pairs for t in (p.text_1, p.text_2) for w in content_words(t)})
    stats = {"distinct_content_words": distinct_words, "method": "distinct content words"}
    if items:
        blob = "\n".join(texts)
        found = {i for i in items if re.search(r"(?<!\w)" + re.escape(i) + r"(?!\w)", blob)}
        stats.update(preference_items=len(found), generator_items=len(items), method="generator item list")
    else:
        stats["preference_items"] = distinct_words
    return stats


def check_vocabulary(pairs: list[DatingPair], items: Optional[set[str]]) -> CheckResult:
    stats = vocabulary_stats(pairs, items)
    n = stats["preference_items"]
    return CheckResult(
        "3e", "Vocabulary diversity (all files)", n >= MIN_PREFERENCE_ITEMS, n,
        f">= {MIN_PREFERENCE_ITEMS} unique preference items", stats,
    )


def check_category_coverage(pairs: list[DatingPair], file: str, is_train: bool) -> CheckResult:
    n = len(pairs)
    counts = Counter(p.category for p in pairs)
    shares = {c: round(counts[c] / n, 4) for c in sorted(counts, key=lambda c: -counts[c])}
    low = [c for c in COVERAGE_CATEGORIES if counts[c] / n < MIN_BASE_CATEGORY_SHARE]
    realistic = counts["realistic_example"] / n
    realistic_ok = (0 < realistic < MAX_REALISTIC_SHARE) if is_train else True
    problems = [f"{c} below {MIN_BASE_CATEGORY_SHARE:.0%}" for c in low]
    if not realistic_ok:
        problems.append(f"realistic_example share {realistic:.2%} (needs > 0 and < {MAX_REALISTIC_SHARE:.0%})")
    target = f"each of {', '.join(COVERAGE_CATEGORIES)} >= {MIN_BASE_CATEGORY_SHARE:.0%}"
    if is_train:
        target += f"; realistic_example present and < {MAX_REALISTIC_SHARE:.0%}"
    return CheckResult(
        "3f", f"Category coverage ({file})", not problems,
        {c: shares.get(c, 0.0) for c in COVERAGE_CATEGORIES},
        target,
        {"all_shares": shares, "compound_shares": {c: shares.get(c, 0.0) for c in COMPOUND_CATEGORIES},
         "problems": problems},
    )


def check_overlap(train: list[DatingPair], eval_: list[DatingPair]) -> CheckResult:
    exact = {(p.text_1, p.text_2) for p in train} & {(p.text_1, p.text_2) for p in eval_}
    train_keys = {pair_key(p) for p in train}
    any_order = [p for p in eval_ if pair_key(p) in train_keys]
    return CheckResult(
        "3g", "Train/eval overlap", not any_order, len(any_order),
        "0 eval pairs also in train (either statement order)",
        {"exact_order": len(exact), "swapped_order": len(any_order) - len(exact),
         "examples": [{"text_1": p.text_1, "text_2": p.text_2} for p in any_order[:20]]},
    )


def check_gender_order(pairs: list[DatingPair], file: str) -> CheckResult:
    counts = Counter(p.first_gender for p in pairs)
    share = counts["boy"] / len(pairs) if pairs else 0.0
    lo, hi = BALANCE_RANGE
    return CheckResult(
        "3h", f"Gender order ({file})", lo <= share <= hi, round(share, 4),
        f"boy-first share {lo:.0%}–{hi:.0%}", {"boy_first": counts["boy"], "girl_first": counts["girl"]},
    )


def bias_stats(pairs: list[DatingPair]) -> dict:
    """Association between each attribute and the label. Every value is 0 (no bias) .. 1 (total)."""
    labels = [p.label for p in pairs]
    cat_pairs = [p for p in pairs if p.category not in ("dealbreakers", "realistic_example")]

    lengths = np.array([pair_word_count(p) for p in pairs], dtype=float)
    length_r = 0.0 if lengths.std() == 0 or len(set(labels)) < 2 else float(pointbiserialr(labels, lengths)[0])

    vocab = sorted({w for p in pairs for t in (p.text_1, p.text_2) for w in content_words(t)})
    index = {w: i for i, w in enumerate(vocab)}
    dist = np.zeros((2, max(len(vocab), 1)))
    for p in pairs:
        for t in (p.text_1, p.text_2):
            for w in content_words(t):
                dist[p.label, index[w]] += 1
    jsd = float(jensenshannon(dist[0], dist[1], base=2) ** 2) if dist[0].sum() and dist[1].sum() else 0.0

    by_word_share = Counter()
    for p in pairs:
        for w in set(content_words(p.text_1) + content_words(p.text_2)):
            by_word_share[(w, p.label)] += 1
    common = [w for w in vocab if by_word_share[(w, 0)] + by_word_share[(w, 1)] >= 50]
    skewed = sorted(common, key=lambda w: -abs(by_word_share[(w, 1)] / (by_word_share[(w, 0)] + by_word_share[(w, 1)]) - 0.5))[:10]

    return {
        "gender_cramers_v": cramers_v([p.first_gender for p in pairs], labels),
        "category_cramers_v": cramers_v([p.category for p in cat_pairs], [p.label for p in cat_pairs]),
        "subcategory_cramers_v": cramers_v([p.subcategory for p in pairs], labels),
        "length_point_biserial_r": length_r,
        "vocabulary_js_divergence": jsd,
        "most_label_skewed_words": {
            w: round(by_word_share[(w, 1)] / (by_word_share[(w, 0)] + by_word_share[(w, 1)]), 3) for w in skewed
        },
        "mean_words_compatible": float(lengths[np.array(labels) == 1].mean()) if 1 in labels else None,
        "mean_words_incompatible": float(lengths[np.array(labels) == 0].mean()) if 0 in labels else None,
    }


def check_bias(pairs: list[DatingPair], file: str) -> CheckResult:
    stats = bias_stats(pairs)
    return CheckResult(
        "3i", f"Label bias ({file})", None,
        {k: round(v, 4) for k, v in stats.items() if isinstance(v, float)},
        "reported; scored in the Bias Detection dimension",
        {"most_label_skewed_words (share compatible)": stats["most_label_skewed_words"],
         "note": "category test excludes dealbreakers (incompatible by definition) and realistic_example; "
                 "many subcategories carry one label by design, so their association is expected to be high"},
    )


def check_realistic_examples(train: list[DatingPair]) -> CheckResult:
    rows = [p for p in train if p.category == "realistic_example"]
    labels = Counter(p.label for p in rows)
    ok = bool(rows) and len(labels) == 2
    return CheckResult(
        "3j", "Real-life examples (train)", ok, len(rows),
        "realistic_example pairs present in train, with both labels",
        {"compatible": labels[1], "incompatible": labels[0],
         "pair_types": dict(Counter(p.pair_type for p in rows))},
    )


def check_pair_type_consistency(pairs: list[DatingPair], file: str) -> CheckResult:
    """Pairs whose label contradicts their pair_type (e.g. pair_type 'compatible' with label 0)."""
    checked = [p for p in pairs if p.pair_type in EXPECTED_LABEL]
    bad = [p for p in checked if p.label != EXPECTED_LABEL[p.pair_type]]
    return CheckResult(
        "DQ", f"pair_type/label consistency ({file})", not bad, len(bad),
        "0 pairs whose label contradicts their pair_type",
        {"checked": len(checked), "by_pair_type": dict(Counter(p.pair_type for p in bad)),
         "examples": [p.model_dump() for p in bad[:5]]},
    )


def metadata_mismatches(meta: DatasetMetadata, pairs: list[DatingPair]) -> dict[str, tuple]:
    """Fields where the metadata file disagrees with the pairs file: {field: (stated, actual)}."""
    types = Counter(p.pair_type for p in pairs)
    actual = {
        "total_pairs": len(pairs),
        "compatible_pairs": sum(p.label == 1 for p in pairs),
        "incompatible_pairs": sum(p.label == 0 for p in pairs),
        "dealbreaker_pairs": types["dealbreaker"],
        "complex_pairs": types["complex_compatible"] + types["complex_incompatible"],
        "llm_judged_pairs": types["llm_judged_compatible"] + types["llm_judged_incompatible"],
        "realistic_pairs": types["curated_realistic"],
        "subtle_mismatch_pairs": types["subtle_mismatch"],
    }
    out = {k: (getattr(meta, k), v) for k, v in actual.items() if getattr(meta, k) != v}
    used = {p.category for p in pairs}
    if set(meta.categories_used) != used:
        out["categories_used"] = (sorted(meta.categories_used), sorted(used))
    return out


def check_metadata(meta: Optional[DatasetMetadata], error: Optional[str], pairs: list[DatingPair], file: str) -> CheckResult:
    if meta is None:
        return CheckResult("1", f"Metadata model ({file})", False, "invalid", "valid DatasetMetadata matching the pairs", {"error": error})
    mism = metadata_mismatches(meta, pairs)
    return CheckResult(
        "1", f"Metadata model ({file})", not mism, "matches" if not mism else f"{len(mism)} mismatches",
        "valid DatasetMetadata matching the pairs", {"mismatches": {k: list(v) for k, v in mism.items()}},
    )
