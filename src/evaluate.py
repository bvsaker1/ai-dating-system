"""
The shared evaluation step: score a model on the eval set (and train, for reference) with
exactly the same metrics for the baseline and every fine-tuned iteration.

    python src/evaluate.py --model models/finetuned_2            # log a summary
    python src/evaluate.py --model models/finetuned_2 --out x.json

Used by baseline.py (iteration 1) and train.py (iteration 2+).
"""

import argparse
import csv
import json
import platform
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Optional

import numpy as np

import config
import embedding as emb
import metrics as M
from loader import load_pairs
from logging_setup import get_logger
from models import DatingPair
from quality_checks import pair_key

BASE_CATEGORIES_FOR_CHART = ("dealbreakers", "values", "lifestyle", "interests")
HEADLINE = ("margin", "effect_size", "false_positive_rate", "cluster_purity",
            "compatible_mean_similarity", "incompatible_mean_similarity", "auc_roc")


class PhaseError(RuntimeError):
    """A precondition failed; the message says what to fix."""


@dataclass
class Scored:
    """A model's results on both splits."""

    ev: dict
    tr: dict
    enc_eval: emb.EncodedPairs
    enc_train: emb.EncodedPairs


def load_splits() -> tuple[list[DatingPair], list[DatingPair]]:
    """Train and eval pairs, validated without moving anything."""
    train = load_pairs(config.TRAIN_FILE, quarantine=False)
    eval_ = load_pairs(config.EVAL_FILE, quarantine=False)
    for res in (train, eval_):
        if res.errors:
            raise PhaseError(f"{res.path.name} has {len(res.errors)} invalid rows; run `python src/explore.py` to quarantine them.")
    return train.pairs, eval_.pairs


def check_quality_gate() -> Path:
    """The newest data-quality report must exist and have passed."""
    reports = sorted(config.REPORTS_DIR.glob("data_quality_*.json"), key=lambda p: p.stat().st_mtime)
    if not reports:
        raise PhaseError("No data-quality report found. Run `python src/explore.py` first.")
    latest = reports[-1]
    overall = json.loads(latest.read_text(encoding="utf-8")).get("overall", {})
    if overall.get("passed") is not True:
        raise PhaseError(f"Data-quality gate has not passed ({latest.name}: overall {overall.get('score')}).")
    return latest


def evaluate_split(enc: emb.EncodedPairs, pairs: list[DatingPair], threshold: float, seed: int, full: bool) -> dict:
    sims = enc.similarities
    labels = np.array([p.label for p in pairs])
    out = {**M.core_metrics(sims, labels, threshold, seed),
           "classification": M.classification_metrics(sims, labels, threshold)}
    if full:
        rows = [p.model_dump() for p in pairs]
        out["confidence_intervals_95"] = M.bootstrap_ci(sims, labels, threshold, seed=seed)
        out["separation_test"] = M.separation_test(sims, labels)
        out["by_category"] = M.group_breakdown(sims, labels, [p.category for p in pairs], threshold, seed)
        out["by_pair_type"] = M.pair_type_breakdown(sims, labels, [p.pair_type for p in pairs], threshold)
        out["hardest_examples"] = M.hardest_examples(sims, labels, rows)
    return out


def score(model, train: list[DatingPair], eval_: list[DatingPair]) -> Scored:
    threshold, seed = config.SIMILARITY_THRESHOLD, config.SEED
    enc_eval = emb.encode_pairs(model, eval_)
    enc_train = emb.encode_pairs(model, train)
    return Scored(ev=evaluate_split(enc_eval, eval_, threshold, seed, full=True),
                  tr=evaluate_split(enc_train, train, threshold, seed, full=False),
                  enc_eval=enc_eval, enc_train=enc_train)


def train_overlap(train: list[DatingPair], eval_: list[DatingPair], sims: np.ndarray) -> dict:
    """Eval pairs that also appear in train (either statement order), with their similarities."""
    train_keys = {pair_key(p) for p in train}
    rows = [{"text_1": p.text_1, "text_2": p.text_2, "label": p.label, "pair_type": p.pair_type,
             "similarity": M._r(s)} for p, s in zip(eval_, sims) if pair_key(p) in train_keys]
    return {"n": len(rows), "pairs": rows}


def report_body(scored: Scored, model_info: dict, train: list[DatingPair], eval_: list[DatingPair]) -> dict:
    """Everything a metrics file holds apart from phase-specific sections."""
    ev = scored.ev
    return {
        **{k: ev[k] for k in HEADLINE},  # the flat format from INSTRUCTIONS.md (eval set)
        "model": model_info,
        "settings": {"threshold": config.SIMILARITY_THRESHOLD, "seed": config.SEED,
                     "cluster_purity": "k-means k=2 on cosine similarities",
                     "bootstrap_resamples": M.BOOTSTRAP_SAMPLES, "embeddings": "normalised, full text incl. gender prefix"},
        "environment": environment(),
        "eval": ev,
        "train": scored.tr,
        "chart_categories": {c: ev["by_category"][c]["effect_size"] for c in BASE_CATEGORIES_FOR_CHART
                             if c in ev["by_category"]},
        "train_eval_overlap": train_overlap(train, eval_, scored.enc_eval.similarities),
    }


def environment() -> dict:
    return {"python": platform.python_version(), "sentence_transformers": version("sentence-transformers"),
            "torch": version("torch"), "scikit-learn": version("scikit-learn")}


def write_similarities(path: Path, pairs: list[DatingPair], sims: np.ndarray, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text_1", "text_2", "label", "category", "subcategory", "pair_type", "similarity", "predicted"])
        for p, s in zip(pairs, sims):
            w.writerow([p.text_1, p.text_2, p.label, p.category, p.subcategory, p.pair_type, f"{s:.6f}", int(s >= threshold)])


def save_outputs(iteration: int, eval_: list[DatingPair], scored: Scored, include_train: bool) -> list[Path]:
    """reports/similarities_<n>.csv and data/embeddings/embeddings_<n>.npz."""
    sims_path = config.REPORTS_DIR / f"similarities_{iteration}.csv"
    write_similarities(sims_path, eval_, scored.enc_eval.similarities, config.SIMILARITY_THRESHOLD)
    emb_path = config.EMBEDDINGS_DIR / f"embeddings_{iteration}.npz"
    splits = {"eval": scored.enc_eval} | ({"train": scored.enc_train} if include_train else {})
    emb.save_embeddings(emb_path, splits)
    return [sims_path, emb_path]


def fmt(v, digits: int = 4) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def log_summary(logger, title: str, ev: dict, tr: dict) -> None:
    ci = ev.get("confidence_intervals_95", {})
    logger.info("-" * 70)
    logger.info("%s (eval n=%d; train n=%d for reference)", title, ev["n"], tr["n"])
    logger.info("  %-30s %9s  %-20s %9s", "metric", "eval", "eval 95% CI", "train")
    for k in HEADLINE:
        interval = f"[{ci[k][0]:.4f}, {ci[k][1]:.4f}]" if k in ci else ""
        logger.info("  %-30s %9s  %-20s %9s", k, fmt(ev.get(k)), interval, fmt(tr.get(k)))
    c = ev["classification"]
    logger.info("  at threshold %.2f: accuracy %.4f, balanced accuracy %.4f, precision %s, recall %s, F1 %s",
                c["threshold"], c["accuracy"], c["balanced_accuracy"], c["precision"], c["recall"], c["f1"])
    logger.info("  confusion matrix: %s; predicted compatible share %.4f", c["confusion_matrix"], c["predicted_compatible_share"])
    if ev.get("separation_test"):
        logger.info("  %s: p = %.3g", ev["separation_test"]["test"], ev["separation_test"]["p_value"])

    logger.info("By category (eval):")
    for cat, m in ev["by_category"].items():
        note = f" vs {m['compared_against']}" if "compared_against" in m else ""
        note += " [small]" if m["small_group"] else ""
        logger.info("  %-28s n=%4d  d=%7s  FPR=%6s%s", cat, m["n"], fmt(m["effect_size"], 3), fmt(m["false_positive_rate"], 3), note)
    logger.info("By pair type (eval):")
    for t, m in ev["by_pair_type"].items():
        fpr = "" if m["false_positive_rate"] is None else f" FPR={m['false_positive_rate']:.3f}"
        miss = "" if m["missed_match_rate"] is None else f" missed={m['missed_match_rate']:.3f}"
        logger.info("  %-26s n=%4d  mean sim=%.3f%s%s", t, m["n"], m["mean_similarity"], fpr, miss)
    hard = ev["hardest_examples"]
    for heading, key in (("Worst false positives (incompatible, high similarity)", "false_positives"),
                         ("Worst missed matches (compatible, low similarity)", "missed_matches")):
        logger.info("%s:", heading)
        for r in hard[key][:5]:
            logger.info("  %.3f  %s | %s  [%s]", r["similarity"], r["text_1"], r["text_2"], r["pair_type"])


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score a saved model with the shared metrics")
    parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="Hugging Face id or local folder")
    parser.add_argument("--out", type=Path, help="also write the metrics to this JSON file")
    args = parser.parse_args(argv)
    logger = get_logger()
    try:
        train, eval_ = load_splits()
    except PhaseError as e:
        print(f"Not run: {e}", file=sys.stderr)
        return 2
    model = emb.load_model(args.model)
    scored = score(model, train, eval_)
    log_summary(logger, f"METRICS for {args.model}", scored.ev, scored.tr)
    if args.out:
        body = report_body(scored, emb.describe_model(model, args.model), train, eval_)
        args.out.write_text(json.dumps(body, indent=2), encoding="utf-8")
        logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
