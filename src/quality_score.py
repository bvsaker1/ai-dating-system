"""
Turn check results into the five 0–100 dimension scores and the Overall score (step 6).

Each dimension is the equal-weight mean of its components; Overall is the mean of the five
dimensions. Scores are computed over train and eval combined, except Real-life Matching,
which looks at train only (the realistic examples are only meant to be there).
"""

from collections import Counter
from typing import Optional

from loader import LoadResult
from models import CATEGORIES, DatingPair
from quality_checks import (
    MAX_REALISTIC_SHARE,
    MIN_PREFERENCE_ITEMS,
    bias_stats,
    check_pair_type_consistency,
    duplicate_stats,
    label_share,
    normalized_entropy,
    words,
)

TARGETS = {
    "Data Quality": 80,
    "Diversity": 60,
    "Bias Detection": 50,
    "Linguistic Quality": 50,
    "Real-life Matching": None,  # no target in INSTRUCTIONS.md; counts toward Overall
    "Overall": 60,
}
STATEMENT_LENGTH_BINS = 40  # statement word counts are scored for variety over 1..40 words


def _clip(x: float) -> float:
    return max(0.0, min(100.0, x))


def _dimension(name: str, components: dict[str, Optional[float]], notes: Optional[dict] = None) -> dict:
    values = [v for v in components.values() if v is not None]
    score = round(sum(values) / len(values), 2) if values and len(values) == len(components) else None
    target = TARGETS[name]
    return {
        "score": score,
        "target": target,
        "passed": None if score is None or target is None else score >= target,
        "components": {k: (None if v is None else round(v, 2)) for k, v in components.items()},
        **({"notes": notes} if notes else {}),
    }


def data_quality(loads: list[LoadResult], pairs: list[DatingPair], metadata_mismatch_count: int) -> dict:
    total = sum(r.total_rows for r in loads)
    valid = sum(len(r.pairs) for r in loads)
    complete = sum(r.complete_rows for r in loads)
    consistency = check_pair_type_consistency(pairs, "all")
    checked = consistency.details["checked"]
    consistent_share = 1 - consistency.value / checked if checked else 1.0
    dup_rate = duplicate_stats(pairs)["rate"]
    return _dimension(
        "Data Quality",
        {
            "completeness": 100 * complete / total if total else 0,
            # each metadata field that disagrees with its file costs 5 points
            "consistency": _clip(100 * consistent_share - 5 * metadata_mismatch_count),
            # share of rows that aren't duplicates (either statement order), like completeness
            "duplicates": 100 * (1 - dup_rate),
            "format_validation": 100 * valid / total if total else 0,
        },
        {"pair_type_label_contradictions": consistency.value, "metadata_mismatches": metadata_mismatch_count,
         "duplicate_rate": round(dup_rate, 4)},
    )


def diversity(pairs: list[DatingPair], preference_items: int) -> dict:
    cats = Counter(p.category for p in pairs)
    lengths = Counter(min(len(words(t)), STATEMENT_LENGTH_BINS) for p in pairs for t in (p.text_1, p.text_2))
    share = label_share(pairs)
    return _dimension(
        "Diversity",
        {
            "vocabulary_richness": min(100.0, 100 * preference_items / MIN_PREFERENCE_ITEMS),
            "category_distribution": 100 * normalized_entropy(cats.values(), len(CATEGORIES)),
            "label_balance": 100 * (1 - abs(share - 0.5) / 0.5),
            "text_complexity": 100 * normalized_entropy(lengths.values(), STATEMENT_LENGTH_BINS),
        },
        {"preference_items": preference_items, "compatible_share": round(share, 4)},
    )


def bias_detection(pairs: list[DatingPair]) -> dict:
    s = bias_stats(pairs)
    return _dimension(
        "Bias Detection",
        {
            "gender": 100 * (1 - s["gender_cramers_v"]),
            "category": 100 * (1 - s["category_cramers_v"]),
            "subcategory": 100 * (1 - s["subcategory_cramers_v"]),
            "length": 100 * (1 - abs(s["length_point_biserial_r"])),
            "vocabulary": 100 * (1 - s["vocabulary_js_divergence"]),
        },
        {
            "statistics": {k: round(v, 4) for k, v in s.items() if isinstance(v, float)},
            "category_test_excludes": ["dealbreakers (incompatible by definition)", "realistic_example"],
            "subcategory_note": "many subcategories carry one label by construction, so a high association is expected",
        },
    )


def linguistic_quality(summary: dict, sampled: bool) -> dict:
    if summary.get("score") is None:
        return _dimension("Linguistic Quality", {"readability": None, "coherence": None, "naturalness": None, "repetition": None},
                          {"status": "not judged"})
    return _dimension(
        "Linguistic Quality",
        {c: v * 10 for c, v in summary["means"].items()},
        {"pairs_judged": summary["judged"], "sample_only": sampled},
    )


def real_life_matching(train: list[DatingPair]) -> dict:
    rows = [p for p in train if p.category == "realistic_example"]
    share = len(rows) / len(train) if train else 0.0
    return _dimension(
        "Real-life Matching",
        {
            "present": 100.0 if rows else 0.0,
            "share_below_1pct": 100.0 if 0 < share < MAX_REALISTIC_SHARE else 0.0,
            "both_labels": 100.0 if len({p.label for p in rows}) == 2 else 0.0,
        },
        {"realistic_pairs": len(rows), "share": round(share, 4)},
    )


def overall(dimensions: dict[str, dict]) -> dict:
    scores = [d["score"] for d in dimensions.values()]
    score = round(sum(scores) / len(scores), 2) if all(s is not None for s in scores) else None
    return {"score": score, "target": TARGETS["Overall"], "passed": None if score is None else score >= TARGETS["Overall"]}


def targets_met(dimensions: dict[str, dict], overall_result: dict) -> tuple[int, int]:
    """How many targeted scores (the four targeted dimensions plus Overall) meet their target."""
    targeted = [d for d in dimensions.values() if d["target"] is not None] + [overall_result]
    return sum(d["passed"] is True for d in targeted), len(targeted)
