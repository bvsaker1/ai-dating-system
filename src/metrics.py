"""
Compatibility metrics on pair similarities. Pure functions on arrays, shared unchanged by the
baseline (iteration 1) and every fine-tuned evaluation, so the numbers are always comparable.

`sims` are cosine similarities, `labels` are 1 = compatible, 0 = incompatible. A pair counts
as predicted compatible when its similarity is at or above the threshold.
"""

import math
from collections import Counter, defaultdict
from typing import Optional, Sequence

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

SMALL_GROUP = 30  # groups smaller than this are flagged; their metrics are noisy
BOOTSTRAP_SAMPLES = 1000


def _r(x: Optional[float], digits: int = 4) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), digits)


def cohens_d(compatible: np.ndarray, incompatible: np.ndarray) -> Optional[float]:
    """(mean compatible − mean incompatible) / pooled standard deviation. None if undefined."""
    n1, n0 = len(compatible), len(incompatible)
    if n1 < 2 or n0 < 2:
        return None
    pooled = math.sqrt(((n1 - 1) * compatible.var(ddof=1) + (n0 - 1) * incompatible.var(ddof=1)) / (n1 + n0 - 2))
    if pooled == 0:
        return None
    return float((compatible.mean() - incompatible.mean()) / pooled)


def false_positive_rate(sims: np.ndarray, labels: np.ndarray, threshold: float) -> Optional[float]:
    """Share of incompatible pairs predicted compatible."""
    neg = sims[labels == 0]
    return float((neg >= threshold).mean()) if len(neg) else None


def auc_roc(sims: np.ndarray, labels: np.ndarray) -> Optional[float]:
    return float(roc_auc_score(labels, sims)) if len(set(labels.tolist())) == 2 else None


def cluster_purity(sims: np.ndarray, labels: np.ndarray, seed: int = 42) -> Optional[float]:
    """k-means (k=2) on the similarity scores; share of pairs matching their cluster's majority label (0.5–1)."""
    if len(sims) == 0:
        return None
    if len(np.unique(sims)) < 2:
        clusters = np.zeros(len(sims), dtype=int)
    else:
        clusters = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(sims.reshape(-1, 1))
    majority = sum(Counter(labels[clusters == c].tolist()).most_common(1)[0][1] for c in np.unique(clusters))
    return float(majority / len(sims))


def core_metrics(sims: np.ndarray, labels: np.ndarray, threshold: float, seed: int = 42) -> dict:
    """The headline metrics, in the format INSTRUCTIONS.md shows, plus group sizes and spreads."""
    sims, labels = np.asarray(sims, dtype=float), np.asarray(labels, dtype=int)
    comp, inc = sims[labels == 1], sims[labels == 0]
    comp_mean = float(comp.mean()) if len(comp) else None
    inc_mean = float(inc.mean()) if len(inc) else None
    return {
        "margin": _r(comp_mean - inc_mean) if comp_mean is not None and inc_mean is not None else None,
        "effect_size": _r(cohens_d(comp, inc)),
        "false_positive_rate": _r(false_positive_rate(sims, labels, threshold)),
        "cluster_purity": _r(cluster_purity(sims, labels, seed)),
        "compatible_mean_similarity": _r(comp_mean),
        "incompatible_mean_similarity": _r(inc_mean),
        "auc_roc": _r(auc_roc(sims, labels)),
        "compatible_std": _r(comp.std(ddof=1)) if len(comp) > 1 else None,
        "incompatible_std": _r(inc.std(ddof=1)) if len(inc) > 1 else None,
        "n": int(len(sims)),
        "n_compatible": int(len(comp)),
        "n_incompatible": int(len(inc)),
    }


def classification_metrics(sims: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Treat similarity >= threshold as a 'compatible' prediction and score it."""
    pred = (np.asarray(sims) >= threshold).astype(int)
    labels = np.asarray(labels, dtype=int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())

    def div(a, b):
        return a / b if b else None

    precision, recall, specificity = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    f1 = div(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return {
        "threshold": threshold,
        "accuracy": _r(div(tp + tn, len(labels))),
        "balanced_accuracy": _r(balanced),
        "precision": _r(precision),
        "recall": _r(recall),
        "specificity": _r(specificity),
        "f1": _r(f1),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn},
        "predicted_compatible_share": _r(pred.mean()) if len(pred) else None,
    }


def bootstrap_ci(sims: np.ndarray, labels: np.ndarray, threshold: float, n: int = BOOTSTRAP_SAMPLES,
                 seed: int = 42, level: float = 0.95) -> dict:
    """Percentile bootstrap confidence intervals for margin, effect size, FPR and AUC.

    Resamples within each label group, so every resample keeps the original label mix.
    """
    sims, labels = np.asarray(sims, dtype=float), np.asarray(labels, dtype=int)
    comp, inc = sims[labels == 1], sims[labels == 0]
    if len(comp) < 2 or len(inc) < 2:
        return {}
    rng = np.random.default_rng(seed)
    out = defaultdict(list)
    y = np.r_[np.ones(len(comp), dtype=int), np.zeros(len(inc), dtype=int)]
    for _ in range(n):
        c = rng.choice(comp, len(comp), replace=True)
        i = rng.choice(inc, len(inc), replace=True)
        out["margin"].append(c.mean() - i.mean())
        d = cohens_d(c, i)
        if d is not None:
            out["effect_size"].append(d)
        out["false_positive_rate"].append((i >= threshold).mean())
        out["auc_roc"].append(roc_auc_score(y, np.r_[c, i]))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: [_r(np.percentile(v, lo)), _r(np.percentile(v, hi))] for k, v in out.items()} | {
        "level": level, "resamples": n}


def separation_test(sims: np.ndarray, labels: np.ndarray) -> dict:
    """One-sided Mann–Whitney U: do compatible pairs score higher than incompatible ones?"""
    sims, labels = np.asarray(sims, dtype=float), np.asarray(labels, dtype=int)
    comp, inc = sims[labels == 1], sims[labels == 0]
    if not len(comp) or not len(inc):
        return {}
    res = mannwhitneyu(comp, inc, alternative="greater")
    return {"test": "Mann-Whitney U (compatible > incompatible)", "u_statistic": float(res.statistic),
            "p_value": float(res.pvalue)}


def group_breakdown(sims: np.ndarray, labels: np.ndarray, groups: Sequence[str], threshold: float, seed: int = 42) -> dict:
    """Core metrics per group (e.g. category).

    A group with only one label has no within-group effect size, so it is compared against the
    other label across ALL pairs (e.g. dealbreakers, which are all incompatible, against every
    compatible pair). Such entries carry `compared_against` so they aren't mistaken for the usual metric.
    """
    sims, labels, groups = np.asarray(sims, dtype=float), np.asarray(labels, dtype=int), np.asarray(groups)
    out = {}
    for g in sorted(set(groups.tolist()), key=lambda g: -(groups == g).sum()):
        mask = groups == g
        entry = core_metrics(sims[mask], labels[mask], threshold, seed)
        present = set(labels[mask].tolist())
        if len(present) == 1:
            missing = 1 - present.pop()
            other = (labels == missing) & ~mask
            entry_sims = np.r_[sims[mask], sims[other]]
            entry_labels = np.r_[labels[mask], labels[other]]
            vs = core_metrics(entry_sims, entry_labels, threshold, seed)
            entry.update({k: vs[k] for k in ("margin", "effect_size", "auc_roc")})
            entry["cluster_purity"] = None  # trivially 1.0 with one label, so not meaningful
            entry["compared_against"] = f"all {'compatible' if missing == 1 else 'incompatible'} pairs"
        entry["small_group"] = bool(mask.sum() < SMALL_GROUP)
        out[g] = entry
    return out


def pair_type_breakdown(sims: np.ndarray, labels: np.ndarray, pair_types: Sequence[str], threshold: float) -> dict:
    """Per pair type: label mix, similarity, and how often the threshold gets each label wrong."""
    sims, labels, types = np.asarray(sims, dtype=float), np.asarray(labels, dtype=int), np.asarray(pair_types)
    out = {}
    for t in sorted(set(types.tolist()), key=lambda t: -(types == t).sum()):
        mask = types == t
        s, y = sims[mask], labels[mask]
        comp, inc = s[y == 1], s[y == 0]
        out[t] = {
            "n": int(mask.sum()),
            "n_compatible": int(len(comp)),
            "n_incompatible": int(len(inc)),
            "mean_similarity": _r(s.mean()),
            "compatible_mean_similarity": _r(comp.mean()) if len(comp) else None,
            "incompatible_mean_similarity": _r(inc.mean()) if len(inc) else None,
            # incompatible pairs called compatible / compatible pairs called incompatible
            "false_positive_rate": _r((inc >= threshold).mean()) if len(inc) else None,
            "missed_match_rate": _r((comp < threshold).mean()) if len(comp) else None,
            "small_group": bool(mask.sum() < SMALL_GROUP),
        }
    return out


def hardest_examples(sims: np.ndarray, labels: np.ndarray, rows: Sequence[dict], k: int = 10) -> dict:
    """The incompatible pairs scored most similar and the compatible pairs scored least similar."""
    sims, labels = np.asarray(sims, dtype=float), np.asarray(labels, dtype=int)

    def pick(idx):
        return [{**rows[i], "similarity": _r(sims[i])} for i in idx]

    inc = np.where(labels == 0)[0]
    comp = np.where(labels == 1)[0]
    return {
        "false_positives": pick(inc[np.argsort(-sims[inc])][:k]),
        "missed_matches": pick(comp[np.argsort(sims[comp])][:k]),
    }
