"""
Exploration / Data Quality phase.

    python src/explore.py                 # full run (judges every pair not already cached)
    python src/explore.py --sample 100    # trial: judge a reproducible sample of 100 pairs
    python src/explore.py --skip-judge    # programmatic checks only, no LLM calls

Writes:
    logs/main_<ITERATION>.log                   phase start/end, every check, every score
    reports/data_quality_<ITERATION>.json  all results, machine-readable
    README.md                                   score table between the DQ_TABLE markers

Exit code 1 when the quality gate fails (Overall < 60), so later phases don't run on bad data.
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import config
import linguistic_judge as judge
import quality_checks as qc
import quality_score as qs
from loader import load_metadata, load_pairs
from logging_setup import get_logger, log_path

README_START = "<!-- DQ_TABLE_START -->"
README_END = "<!-- DQ_TABLE_END -->"


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_fmt(v)}" for k, v in value.items())
    return str(value)


def log_check(logger, c: qc.CheckResult) -> None:
    status = {True: "PASS", False: "FAIL", None: "INFO"}[c.passed]
    logger.info("[%s] %-4s %s: %s (target: %s)", c.check_id, status, c.name, _fmt(c.value), c.target)
    for key in ("problems", "mismatches"):
        if c.details.get(key):
            logger.warning("       %s: %s", key, c.details[key])
    if c.check_id == "3g" and c.value:
        logger.warning("       %d exact-order, %d swapped-order; first: %s",
                       c.details["exact_order"], c.details["swapped_order"], c.details["examples"][:3])
    if c.check_id == "DQ" and c.value:
        logger.warning("       by pair_type: %s", c.details["by_pair_type"])


def readme_table(dimensions: dict, overall: dict, sampled: bool, iteration: int) -> str:
    rows = ["| Dimension | Score | Target | Result |", "| --- | ---: | ---: | --- |"]
    for name, d in list(dimensions.items()) + [("**Overall**", overall)]:
        score = "—" if d["score"] is None else f"{d['score']:.1f}"
        target = "—" if d["target"] is None else f"≥ {d['target']}"
        result = {True: "✅ Pass", False: "❌ Fail", None: "—" if d["score"] is not None else "Not run"}[d["passed"]]
        rows.append(f"| {name} | {score} | {target} | {result} |")
    note = f"Iteration {iteration}, {datetime.now():%Y-%m-%d}. Scores out of 100; run `python src/explore.py` to regenerate."
    if sampled:
        note += " Linguistic Quality is from a sample of pairs, not the full dataset."
    return "\n".join([README_START, note, "", *rows, README_END])


def update_readme(table: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if README_START in text and README_END in text:
        before, rest = text.split(README_START, 1)
        after = rest.split(README_END, 1)[1]
        text = before + table + after
    else:
        text = text.rstrip() + "\n\n## Data Quality\n\n" + table + "\n"
    path.write_text(text, encoding="utf-8")


def run(sample: Optional[int] = None, skip_judge: bool = False, quarantine: bool = True,
        judge_client=None, readme_path: Optional[Path] = None) -> dict:
    logger = get_logger()
    started = time.monotonic()
    logger.info("=" * 70)
    logger.info("DATA QUALITY PHASE START %s (iteration %d)", datetime.now().isoformat(timespec="seconds"), config.ITERATION)
    try:
        return _run(logger, sample, skip_judge, quarantine, judge_client, readme_path or config.README_PATH)
    finally:
        logger.info("DATA QUALITY PHASE END %s (%.1fs)", datetime.now().isoformat(timespec="seconds"), time.monotonic() - started)


def _run(logger, sample, skip_judge, quarantine, judge_client, readme_path) -> dict:
    checks: list[qc.CheckResult] = []

    # Steps 1, 3a, 3b, 5: format and data-model validation
    files = {"train": (config.TRAIN_FILE, config.TRAIN_METADATA_FILE), "eval": (config.EVAL_FILE, config.EVAL_METADATA_FILE)}
    loads, metas = {}, {}
    for name, (pairs_file, meta_file) in files.items():
        res = load_pairs(pairs_file, quarantine=quarantine)
        loads[name] = res
        if res.errors:
            logger.error("[3a] FAIL JSON/model validation (%s): %d of %d rows invalid", pairs_file.name, len(res.errors), res.total_rows)
            for err in res.errors:
                logger.error("       line %d: %s", err.line_no, err.message)
            if res.quarantine_path:
                logger.warning("[3b] moved %d rows to %s", len(res.errors), res.quarantine_path.name)
        else:
            logger.info("[3a] PASS JSON/model validation (%s): all %d rows valid DatingPair", pairs_file.name, res.total_rows)
        metas[name] = load_metadata(meta_file)

    train, eval_ = loads["train"].pairs, loads["eval"].pairs
    both = train + eval_
    logger.info("Loaded %d train + %d eval pairs", len(train), len(eval_))
    for name, pairs in (("train", train), ("eval", eval_)):
        logger.info("  %s pair types: %s", name, dict(Counter(p.pair_type for p in pairs).most_common()))

    # Metadata model + consistency
    mismatch_count = 0
    for name in files:
        meta, err = metas[name]
        c = qc.check_metadata(meta, err, loads[name].pairs, files[name][1].name)
        checks.append(c)
        mismatch_count += len(c.details.get("mismatches", {})) if meta else 1

    # Step 3: programmatic checks
    try:
        items = qc.load_preference_items(config.DATA_DIR / "generate_dating_pairs.py")
    except (OSError, ValueError, SyntaxError) as e:
        logger.warning("Generator item list unavailable (%s); counting distinct content words instead", e)
        items = None

    for name, pairs in (("train", train), ("eval", eval_)):
        checks += [qc.check_label_balance(pairs, name), qc.check_duplicates(pairs, name)]
    checks.append(qc.check_vocabulary(both, items))
    checks += [qc.check_category_coverage(train, "train", True), qc.check_category_coverage(eval_, "eval", False)]
    checks.append(qc.check_overlap(train, eval_))
    checks += [qc.check_gender_order(train, "train"), qc.check_gender_order(eval_, "eval")]
    checks += [qc.check_bias(train, "train"), qc.check_bias(eval_, "eval")]
    checks.append(qc.check_realistic_examples(train))
    checks += [qc.check_pair_type_consistency(train, "train"), qc.check_pair_type_consistency(eval_, "eval")]

    for c in checks:
        log_check(logger, c)
    hard = [c for c in checks if c.passed is not None]
    logger.info("Programmatic checks: %d/%d passed", sum(c.passed for c in hard), len(hard))

    # Step 4: LLM judge
    judge_info: dict = {"status": "skipped"}
    summary: dict = {"score": None}
    sampled = False
    if skip_judge:
        logger.warning("[4] Linguistic Quality judge skipped (--skip-judge)")
    else:
        to_judge = both
        if sample:
            to_judge = judge.sample_pairs(both, sample)
            sampled = len(to_judge) < len(both)
        result = judge.judge_pairs(to_judge, client=judge_client, log=logger.info)
        records = [result.scores[judge.pair_hash(p)] for p in to_judge if judge.pair_hash(p) in result.scores]
        summary = judge.summarize(records)
        judge_info = {
            "status": "complete" if not result.missing else "partial",
            "model": config.JUDGE_MODEL, "pairs_requested": len(to_judge), "sampled": sampled,
            "judged_now": result.judged_now, "from_cache": result.from_cache, "missing": len(result.missing),
            "requests": result.requests, "failed_batches": result.failed_batches,
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "cost_usd": round(result.cost_usd, 4), "cache_file": str(judge.cache_path().relative_to(config.PROJECT_ROOT)),
        }
        logger.info("[4] Judge %s: %d judged now, %d from cache, %d missing; %d requests (%d failed); "
                    "%d prompt + %d completion tokens; cost $%.4f",
                    judge_info["status"], result.judged_now, result.from_cache, len(result.missing), result.requests,
                    result.failed_batches, result.prompt_tokens, result.completion_tokens, result.cost_usd)
        if summary["score"] is not None:
            logger.info("[4] Linguistic means (1–10): %s", _fmt(summary["means"]))
            for r in summary["lowest"][:3]:
                logger.info("       low: %s | %s -> %s", r["text_1"], r["text_2"], r.get("issue") or "")

    # Step 6: dimension scores
    dimensions = {
        "Data Quality": qs.data_quality(list(loads.values()), both, mismatch_count),
        "Diversity": qs.diversity(both, qc.vocabulary_stats(both, items)["preference_items"]),
        "Bias Detection": qs.bias_detection(both),
        "Linguistic Quality": qs.linguistic_quality(summary, sampled),
        "Real-life Matching": qs.real_life_matching(train),
    }
    overall = qs.overall(dimensions)

    logger.info("-" * 70)
    logger.info("DATA QUALITY SCORES (0–100)")
    for name, d in list(dimensions.items()) + [("Overall", overall)]:
        status = {True: "PASS", False: "FAIL", None: "n/a" if d["score"] is not None else "NOT RUN"}[d["passed"]]
        target = "no target" if d["target"] is None else f"target >= {d['target']}"
        score = "—" if d["score"] is None else f"{d['score']:.1f}%"
        logger.info("  %-20s %7s  %-14s %s", name, score, target, status)
        if "components" in d:
            logger.info("      %s", ", ".join(f"{k}={'—' if v is None else f'{v:.1f}'}" for k, v in d["components"].items()))
    met, total = qs.targets_met(dimensions, overall)
    logger.info("Targets met: %d of %d (%.0f%%)", met, total, 100 * met / total)
    if sampled:
        logger.warning("Linguistic Quality is from a %d-pair sample; run without --sample for the full score", summary["judged"])

    # Report + README (step 7)
    report = {
        "iteration": config.ITERATION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "files": {n: {"path": str(r.path.relative_to(config.PROJECT_ROOT)), "rows": r.total_rows, "valid": len(r.pairs),
                      "invalid": len(r.errors)} for n, r in loads.items()},
        "checks": [c.as_dict() for c in checks],
        "linguistic_judge": {**judge_info, **{k: v for k, v in summary.items() if k != "lowest"}},
        "dimensions": dimensions,
        "overall": overall,
        "targets_met": {"met": met, "total": total},
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.REPORTS_DIR / f"data_quality_{config.ITERATION}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Report: %s", report_path.relative_to(config.PROJECT_ROOT))

    update_readme(readme_table(dimensions, overall, sampled, config.ITERATION), readme_path)
    logger.info("README table updated: %s", readme_path.name)

    if overall["passed"] is False:
        logger.error("QUALITY GATE FAILED: Overall %.1f < %d", overall["score"], qs.TARGETS["Overall"])
    elif overall["passed"]:
        logger.info("QUALITY GATE PASSED: Overall %.1f >= %d", overall["score"], qs.TARGETS["Overall"])
    else:
        logger.warning("QUALITY GATE NOT EVALUATED: Linguistic Quality was not judged")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Exploration / Data Quality phase")
    parser.add_argument("--sample", type=int, help="judge only a reproducible sample of N pairs (trial run)")
    parser.add_argument("--skip-judge", action="store_true", help="run programmatic checks only; no LLM calls")
    parser.add_argument("--no-quarantine", action="store_true", help="report invalid rows but leave the files untouched")
    args = parser.parse_args(argv)
    report = run(sample=args.sample, skip_judge=args.skip_judge, quarantine=not args.no_quarantine)
    print(f"Log: {log_path().relative_to(config.PROJECT_ROOT)}")
    return 1 if report["overall"]["passed"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
