"""
Training phase (iteration 2+): fine-tune BASE_MODEL with CosineSimilarityLoss on
dating_pairs.jsonl only, then evaluate it exactly like the baseline.

    python src/train.py                          # settings from .env (EPOCHS, BATCH_SIZE, ...)
    python src/train.py --reason "d below 0.5"   # the Reason for the iteration log entry
    python src/train.py --force                  # overwrite an existing reports/metrics_<n>.json

Each run is one iteration. It writes:
    models/finetuned_<n>/               the fine-tuned model
    reports/metrics_<n>.json            eval + train metrics, training losses, comparison, advice
    reports/similarities_<n>.csv        one row per eval pair
    data/embeddings/embeddings_<n>.npz  eval embeddings (for UMAP)
    logs/iteration_log.md               this iteration's entry
    logs/main_<n>.log                   the run log, including the loss per epoch
"""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import advisor
import config
import embedding as emb
import evaluate as E
import iteration_log
from baseline import base_metrics_path, seed_everything
from evaluate import PhaseError
from logging_setup import get_logger, log_path
from models import DatingPair

LOG_EVERY_STEPS = 25


@dataclass
class TrainingResult:
    model: object
    epoch_losses: list[float]
    step_losses: list[float]
    steps_per_epoch: int
    epochs_completed: int
    stopped_early: bool
    stop_reason: Optional[str]
    seconds: float
    warmup_steps: int
    device: Optional[str] = None
    extra: dict = field(default_factory=dict)


def current_settings() -> dict:
    return {"epochs": config.EPOCHS, "batch_size": config.BATCH_SIZE, "learning_rate": config.LEARNING_RATE,
            "warmup_ratio": config.WARMUP_RATIO}


def metrics_path(iteration: int) -> Path:
    return config.REPORTS_DIR / f"metrics_{iteration}.json"


def model_dir(iteration: int) -> Path:
    return config.MODELS_DIR / f"finetuned_{iteration}"


def previous_reports(iteration: int) -> list[dict]:
    """Fine-tuned metrics files of earlier iterations, oldest first."""
    out = []
    for p in config.REPORTS_DIR.glob("metrics_*.json"):
        try:
            n = int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if config.BASELINE_ITERATION < n < iteration:
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return sorted(out, key=lambda r: r["iteration"])


# ── Training ──────────────────────────────────────────────────────────────────


def make_loss_callback(logger, steps_per_epoch: int, tolerance: float = config.LOSS_FLAT_TOLERANCE):
    """A transformers callback that records each step's loss, logs each epoch's mean loss and stops
    training when an epoch's mean loss is not at least `tolerance` below the previous epoch's."""
    from transformers import TrainerCallback

    class LossCallback(TrainerCallback):
        def __init__(self):
            self.step_losses: list[float] = []
            self.epoch_losses: list[float] = []
            self._epoch_start = 0
            self.stopped_early = False
            self.stop_reason: Optional[str] = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self.step_losses.append(float(logs["loss"]))
                if state.global_step % LOG_EVERY_STEPS == 0:
                    logger.info("  step %5d  epoch %.2f  loss %.5f", state.global_step, logs.get("epoch", 0), logs["loss"])

        def on_epoch_end(self, args, state, control, **kwargs):
            chunk = self.step_losses[self._epoch_start:]
            self._epoch_start = len(self.step_losses)
            if not chunk:
                return
            mean = sum(chunk) / len(chunk)
            self.epoch_losses.append(mean)
            n = len(self.epoch_losses)
            change = "" if n == 1 else f" ({(mean / self.epoch_losses[-2] - 1) * 100:+.1f}% vs epoch {n - 1})"
            logger.info("Epoch %d mean training loss %.5f%s", n, mean, change)
            if n >= 2 and advisor.loss_is_flat(self.epoch_losses[-2], mean, tolerance):
                self.stopped_early = True
                self.stop_reason = (f"epoch {n} mean loss {mean:.5f} not at least {tolerance:.0%} below "
                                    f"epoch {n - 1} ({self.epoch_losses[-2]:.5f})")
                logger.warning("Stopping early: %s", self.stop_reason)
                control.should_training_stop = True

    return LossCallback()


def fine_tune(pairs: list[DatingPair], settings: dict, out_dir: Path, logger) -> TrainingResult:
    """Fine-tune BASE_MODEL on `pairs` with CosineSimilarityLoss and save it to `out_dir`."""
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CosineSimilarityLoss
    from transformers import PrinterCallback, ProgressCallback

    model = emb.load_model(config.BASE_MODEL)
    data = Dataset.from_dict({"sentence1": [p.text_1 for p in pairs], "sentence2": [p.text_2 for p in pairs],
                              "score": [float(p.label) for p in pairs]})
    steps_per_epoch = math.ceil(len(pairs) / settings["batch_size"])
    warmup_steps = int(round(settings["warmup_ratio"] * steps_per_epoch * settings["epochs"]))
    args = SentenceTransformerTrainingArguments(
        output_dir=str(config.MODELS_DIR / "_checkpoints"),
        num_train_epochs=settings["epochs"],
        per_device_train_batch_size=settings["batch_size"],
        learning_rate=settings["learning_rate"],
        warmup_steps=warmup_steps,
        seed=config.SEED,
        data_seed=config.SEED,
        optim="adamw_torch",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=False,
    )
    callback = make_loss_callback(logger, steps_per_epoch)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=data,
                                         loss=CosineSimilarityLoss(model), callbacks=[callback])
    for cb in (PrinterCallback, ProgressCallback):  # keep the console to our own log lines
        trainer.remove_callback(cb)
    t0 = time.monotonic()
    trainer.train()
    seconds = time.monotonic() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    return TrainingResult(model=model, epoch_losses=callback.epoch_losses, step_losses=callback.step_losses,
                          steps_per_epoch=steps_per_epoch, epochs_completed=len(callback.epoch_losses),
                          stopped_early=callback.stopped_early, stop_reason=callback.stop_reason,
                          seconds=seconds, warmup_steps=warmup_steps, device=str(model.device))


# ── The phase ─────────────────────────────────────────────────────────────────


def run(force: bool = False, reason: Optional[str] = None, trainer: Optional[Callable] = None) -> dict:
    """One fine-tuning iteration. `trainer` lets tests replace `fine_tune`."""
    logger = get_logger()
    started = time.monotonic()
    logger.info("=" * 70)
    logger.info("TRAINING PHASE START %s (iteration %d)", datetime.now().isoformat(timespec="seconds"), config.ITERATION)
    try:
        return _run(logger, force, reason, trainer or fine_tune)
    except PhaseError as e:
        logger.error("TRAINING NOT RUN: %s", e)
        raise
    finally:
        logger.info("TRAINING PHASE END %s (%.1fs)", datetime.now().isoformat(timespec="seconds"), time.monotonic() - started)


def _run(logger, force: bool, reason: Optional[str], trainer: Callable) -> dict:
    n = config.ITERATION
    if n <= config.BASELINE_ITERATION:
        raise PhaseError(f"Fine-tuning iterations start at {config.BASELINE_ITERATION + 1}; set ITERATION in .env (currently {n}).")
    if not base_metrics_path().exists():
        raise PhaseError("reports/base_metrics.json is missing; run the baseline first (ITERATION=1, `python src/baseline.py`).")
    out_path = metrics_path(n)
    if out_path.exists() and not force:
        raise PhaseError(f"{out_path.relative_to(config.PROJECT_ROOT)} already exists; increase ITERATION for a new "
                         "configuration, or rerun with --force to replace it.")
    gate = E.check_quality_gate()
    logger.info("Data-quality gate passed (%s)", gate.name)

    baseline = json.loads(base_metrics_path().read_text(encoding="utf-8"))
    history = previous_reports(n)
    kept = [r for r in history if r.get("keep")]
    before_report = kept[-1] if kept else baseline
    before_label = (f"baseline (iteration {baseline['iteration']})" if before_report is baseline
                    else f"iteration {before_report['iteration']}")
    prev_report = history[-1] if history else None

    settings = current_settings()
    logger.info("Settings: EPOCHS=%d BATCH_SIZE=%d LEARNING_RATE=%g WARMUP_RATIO=%g (loss: CosineSimilarityLoss; base %s)",
                settings["epochs"], settings["batch_size"], settings["learning_rate"], settings["warmup_ratio"], config.BASE_MODEL)
    # Changes are described against the iteration the metrics are compared with (the previous kept
    # iteration), so Change, Metric Before and Delta in the log all refer to the same run.
    ref_report = before_report if before_report is not baseline else prev_report
    changes = advisor.settings_diff(settings, ref_report["training"]["settings"] if ref_report else None)
    if ref_report:
        if changes:
            for c in changes:
                logger.info("Adjustment from iteration %d: %s", ref_report["iteration"], c)
        else:
            logger.info("No setting changes from iteration %d", ref_report["iteration"])

    seed_everything(config.SEED)
    train, eval_ = E.load_splits()
    logger.info("Training on %d pairs from %s (eval_pairs.jsonl is never used for training)", len(train), config.TRAIN_FILE.name)

    result: TrainingResult = trainer(train, settings, model_dir(n), logger)
    logger.info("Training finished in %.1fs: %d of %d epochs, %d steps%s", result.seconds, result.epochs_completed,
                settings["epochs"], len(result.step_losses), " (stopped early)" if result.stopped_early else "")
    logger.info("Saved model to %s", model_dir(n).relative_to(config.PROJECT_ROOT))

    t0 = time.monotonic()
    scored = E.score(result.model, train, eval_)
    ev, tr = scored.ev, scored.tr
    logger.info("Evaluated in %.1fs", time.monotonic() - t0)

    advice = advisor.advise(settings, {"epoch_losses": result.epoch_losses, "stopped_early": result.stopped_early},
                            ev, tr, before_report["eval"], before_is_baseline=before_report is baseline,
                            before_train=before_report.get("train"))
    keep, keep_text = advisor.keep_decision(ev, before_report["eval"], before_label, advice["rule"] == "loss_flat")
    vs_baseline = advisor.deltas(ev, baseline["eval"])
    vs_before = advisor.deltas(ev, before_report["eval"])

    model_info = emb.describe_model(result.model, str(model_dir(n).relative_to(config.PROJECT_ROOT)))
    model_info.update({"base_model": config.BASE_MODEL, "base_revision": baseline.get("model", {}).get("revision")})
    body = E.report_body(scored, model_info, train, eval_)
    report = {
        **{k: body[k] for k in E.HEADLINE},
        "iteration": n,
        "phase": "fine-tuning",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        **body,
        "training": {
            "settings": settings, "loss": "CosineSimilarityLoss (targets: compatible 1.0, incompatible 0.0)",
            "train_pairs": len(train), "steps_per_epoch": result.steps_per_epoch, "warmup_steps": result.warmup_steps,
            "epochs_completed": result.epochs_completed, "epoch_losses": [round(x, 6) for x in result.epoch_losses],
            "step_losses": [round(x, 6) for x in result.step_losses], "stopped_early": result.stopped_early,
            "stop_reason": result.stop_reason, "seconds": round(result.seconds, 1), "device": result.device,
            "changes_from_previous": changes, "changes_relative_to": ref_report["iteration"] if ref_report else None, **result.extra,
        },
        "comparison": {"before": before_label, "before_iteration": before_report["iteration"],
                       "delta_vs_before": vs_before, "delta_vs_baseline": vs_baseline},
        "targets": advice["targets"],
        "all_targets_met": advice["all_targets_met"],
        "advice": {k: advice[k] for k in ("rule", "message", "suggestion", "overfitting_signals")},
        "keep": keep,
        "keep_reason": keep_text,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    written = [out_path, *E.save_outputs(n, eval_, scored, include_train=False)]

    if reason:
        why = reason
    elif prev_report and prev_report.get("advice", {}).get("message"):
        why = f"Suggested by iteration {prev_report['iteration']}: {prev_report['advice']['message']}"
    else:
        why = (f"Starting configuration from INSTRUCTIONS.md; baseline Cohen's d = {baseline['effect_size']:.4f} "
               f"and FPR = {baseline['false_positive_rate']:.4f} miss their targets (≥ 0.50, ≤ 0.35)")
    if ref_report:
        change = (f"{'; '.join(changes)} (vs iteration {ref_report['iteration']})" if changes
                  else f"No setting changes from iteration {ref_report['iteration']} (rerun)")
    else:
        change = (f"Fine-tuned `{config.BASE_MODEL}` with CosineSimilarityLoss: EPOCHS={settings['epochs']}, "
                  f"BATCH_SIZE={settings['batch_size']}, LEARNING_RATE={settings['learning_rate']:g}, "
                  f"WARMUP_RATIO={settings['warmup_ratio']:g}")
    if result.stopped_early:
        change += f" (stopped early after epoch {result.epochs_completed}: loss stopped falling)"
    iteration_log.write_entry(config.ITERATION_LOG, n, "Fine-tuning", {
        "Change": change,
        "Reason": why,
        "Metric Before": f"{iteration_log.summarize(before_report['eval'])} ({before_label})",
        "Metric After": iteration_log.summarize(ev),
        "Delta": advisor.describe_deltas(vs_before),
        "Keep?": keep_text,
    })
    written.append(config.ITERATION_LOG)

    E.log_summary(logger, f"FINE-TUNED METRICS (iteration {n})", ev, tr)
    log_comparison(logger, baseline, before_report, before_label, report)
    logger.info("Next iteration: [%s] %s", advice["rule"], advice["message"])
    for p in written:
        logger.info("Wrote %s", p.relative_to(config.PROJECT_ROOT))
    return report


def log_comparison(logger, baseline: dict, before: dict, before_label: str, report: dict) -> None:
    logger.info("-" * 70)
    logger.info("SIDE BY SIDE (eval)")
    show_before = before is not baseline
    head = ("metric", "baseline") + ((before_label,) if show_before else ()) + (f"iteration {report['iteration']}", "Δ baseline", "target")
    logger.info("  " + "%-28s " + " ".join(["%13s"] * (len(head) - 1)), *head)
    for k in E.HEADLINE:
        t = report["targets"].get(k)
        target = "" if t is None else f"{t['target']} {'✓' if t['met'] else '✗'}"
        delta = report["comparison"]["delta_vs_baseline"].get(k)
        if delta is None and report.get(k) is not None and baseline.get(k) is not None:
            delta = report[k] - baseline[k]
        row = (k, E.fmt(baseline.get(k))) + ((E.fmt(before.get(k)),) if show_before else ()) + (
            E.fmt(report.get(k)), "—" if delta is None else f"{delta:+.4f}", target)
        logger.info("  " + "%-28s " + " ".join(["%13s"] * (len(row) - 1)), *row)
    logger.info("Keep? %s", report["keep_reason"])


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Training phase: one fine-tuning iteration")
    parser.add_argument("--reason", help="why this configuration is being tried (for the iteration log)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing reports/metrics_<n>.json")
    args = parser.parse_args(argv)
    try:
        run(force=args.force, reason=args.reason)
    except PhaseError as e:
        print(f"Training not run: {e}", file=sys.stderr)
        return 2
    print(f"Log: {log_path().relative_to(config.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
