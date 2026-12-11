"""
Baseline phase (iteration 1): how well does the pre-trained model separate compatible from
incompatible pairs, before any fine-tuning?

    python src/baseline.py            # needs ITERATION=1 and EMBEDDING_MODEL == BASE_MODEL in .env
    python src/baseline.py --force    # overwrite an existing reports/base_metrics.json

Writes:
    reports/base_metrics.json          headline eval metrics + train metrics, breakdowns, intervals
    reports/similarities_1.csv         one row per eval pair with its similarity and prediction
    data/embeddings/embeddings_1.npz   eval and train embeddings (for UMAP later)
    logs/iteration_log.md              the baseline reference entry
    logs/main_1.log                    the run log
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

import config
import embedding as emb
import evaluate as E
import iteration_log
from evaluate import HEADLINE, PhaseError, check_quality_gate  # noqa: F401  (re-exported for callers and tests)
from logging_setup import get_logger, log_path


def base_metrics_path() -> Path:
    return config.REPORTS_DIR / "base_metrics.json"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def run(force: bool = False, model=None) -> dict:
    """The baseline. `model` lets tests pass a fake encoder instead of downloading a real one."""
    logger = get_logger()
    started = time.monotonic()
    logger.info("=" * 70)
    logger.info("BASELINE PHASE START %s (iteration %d)", datetime.now().isoformat(timespec="seconds"), config.ITERATION)
    try:
        return _run(logger, force, model)
    except PhaseError as e:
        logger.error("BASELINE NOT RUN: %s", e)
        raise
    finally:
        logger.info("BASELINE PHASE END %s (%.1fs)", datetime.now().isoformat(timespec="seconds"), time.monotonic() - started)


def _run(logger, force: bool, model) -> dict:
    if config.ITERATION != config.BASELINE_ITERATION:
        raise PhaseError(f"The baseline is iteration {config.BASELINE_ITERATION}; set ITERATION={config.BASELINE_ITERATION} in .env "
                         f"(currently {config.ITERATION}).")
    if config.EMBEDDING_MODEL != config.BASE_MODEL:
        raise PhaseError(f"The baseline evaluates the pre-trained model, but EMBEDDING_MODEL ({config.EMBEDDING_MODEL}) "
                         f"differs from BASE_MODEL ({config.BASE_MODEL}).")
    out_path = base_metrics_path()
    if out_path.exists() and not force:
        raise PhaseError(f"{out_path.relative_to(config.PROJECT_ROOT)} already exists; rerun with --force to replace it.")
    gate = check_quality_gate()
    logger.info("Data-quality gate passed (%s)", gate.name)

    seed_everything(config.SEED)
    train, eval_ = E.load_splits()
    logger.info("Loaded %d train + %d eval pairs", len(train), len(eval_))

    t0 = time.monotonic()
    model = model if model is not None else emb.load_model(config.EMBEDDING_MODEL)
    model_info = emb.describe_model(model, config.EMBEDDING_MODEL)
    logger.info("Model %s (revision %s) on %s, %s dimensions, loaded in %.1fs", model_info["name"],
                model_info["revision"], model_info["device"], model_info["dimension"], time.monotonic() - t0)

    t0 = time.monotonic()
    scored = E.score(model, train, eval_)
    ev, tr = scored.ev, scored.tr
    logger.info("Encoded %d eval + %d train distinct statements in %.1fs", len(scored.enc_eval.texts),
                len(scored.enc_train.texts), time.monotonic() - t0)

    body = E.report_body(scored, model_info, train, eval_)
    report = {**{k: body[k] for k in HEADLINE}, "iteration": config.ITERATION, "phase": "baseline",
              "generated_at": datetime.now().isoformat(timespec="seconds"), **body}

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sims_path, emb_path = E.save_outputs(config.ITERATION, eval_, scored, include_train=True)

    iteration_log.write_entry(config.ITERATION_LOG, config.ITERATION, "Baseline", {
        "Change": f"None: pre-trained `{config.BASE_MODEL}`, no fine-tuning",
        "Reason": "Reference point that every fine-tuned iteration is compared against",
        "Metric Before": "—",
        "Metric After": iteration_log.summarize(ev),
        "Delta": "—",
        "Keep?": "Yes: reference baseline",
    })

    E.log_summary(logger, "BASELINE METRICS", ev, tr)
    for p in (out_path, sims_path, emb_path, config.ITERATION_LOG):
        logger.info("Wrote %s", p.relative_to(config.PROJECT_ROOT))
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline phase (iteration 1)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing reports/base_metrics.json")
    args = parser.parse_args(argv)
    try:
        run(force=args.force)
    except PhaseError as e:
        print(f"Baseline not run: {e}", file=sys.stderr)
        return 2
    print(f"Log: {log_path().relative_to(config.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
