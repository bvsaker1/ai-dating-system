"""
The iteration rules from INSTRUCTIONS.md, as pure functions.

- Training loss doesn't decrease after epoch 1 → reduce the learning rate to 1e-5, or increase
  the batch size to 32.
- Training loss decreases but eval metrics worsen (overfitting) → reduce epochs to 2–3, or add warmup.

The advice is a suggestion for the *next* iteration; you make the change in .env yourself.
"""

from typing import Optional

import config

SETTING_KEYS = {"epochs": "EPOCHS", "batch_size": "BATCH_SIZE", "learning_rate": "LEARNING_RATE",
                "warmup_ratio": "WARMUP_RATIO"}


def loss_is_flat(prev: float, cur: float, tolerance: float = config.LOSS_FLAT_TOLERANCE) -> bool:
    """True when `cur` is not at least `tolerance` (relative) below `prev`."""
    return cur > prev * (1 - tolerance)


def targets(m: dict) -> dict:
    """Each target metric's value and whether it meets the INSTRUCTIONS target."""
    out = {}
    for k, (direction, goal) in config.TARGETS.items():
        v = m.get(k)
        met = v is not None and (v >= goal if direction == "min" else v <= goal)
        out[k] = {"value": v, "target": f"{'≥' if direction == 'min' else '≤'} {goal}", "met": met}
    return out


def worse_than(cur: dict, before: dict) -> list[str]:
    """Metrics where `cur` is worse than `before` beyond `before`'s 95% bootstrap interval."""
    ci = before.get("confidence_intervals_95", {})
    out = []
    if "effect_size" in ci and cur.get("effect_size") is not None and cur["effect_size"] < ci["effect_size"][0]:
        out.append("effect_size")
    if ("false_positive_rate" in ci and cur.get("false_positive_rate") is not None
            and cur["false_positive_rate"] > ci["false_positive_rate"][1]):
        out.append("false_positive_rate")
    return out


def _fmt_setting(key: str, value) -> str:
    return f"{SETTING_KEYS[key]}={value:g}" if isinstance(value, float) else f"{SETTING_KEYS[key]}={value}"


def advise(settings: dict, training: dict, ev: dict, tr: dict, before: dict, before_is_baseline: bool,
           before_train: Optional[dict] = None) -> dict:
    """Decide what the next iteration should change, if anything.

    settings: epochs, batch_size, learning_rate, warmup_ratio of this iteration.
    training: epoch_losses (mean per epoch) and stopped_early.
    ev / tr:  this iteration's eval and train metrics.
    before:   the eval metrics this iteration is compared against (previous kept iteration or baseline).
    before_train: that iteration's train metrics. Worse eval only counts as overfitting when train
              metrics did not also get worse; if both got worse, the model learned less (undertraining).
    """
    losses = training.get("epoch_losses", [])
    # The instruction's rule is about epoch 1 → 2. A stop at a later epoch means the loss levelled off.
    flat = len(losses) >= 2 and loss_is_flat(losses[0], losses[1])
    plateau_epoch = len(losses) if training.get("stopped_early") and not flat else None
    loss_fell = len(losses) >= 2 and losses[-1] < losses[0]
    tgt = targets(ev)
    all_met = all(t["met"] for t in tgt.values())
    out = {"rule": None, "message": "", "suggestion": {}, "targets": tgt, "all_targets_met": all_met,
           "overfitting_signals": []}

    if flat:
        out["rule"] = "loss_flat"
        if settings["learning_rate"] > 1e-5:
            out["suggestion"] = {"learning_rate": 1e-5}
        elif settings["batch_size"] < 32:
            out["suggestion"] = {"batch_size": 32}
        reason = "Training loss did not decrease after epoch 1"
        out["message"] = reason + (f"; next try {_describe(out['suggestion'])}." if out["suggestion"]
                                   else "; learning rate and batch size are already at the instructions' fallback values.")
        return out

    signals, undertrained = [], []
    if not before_is_baseline:
        worse = worse_than(ev, before)
        train_d, before_train_d = tr.get("effect_size"), (before_train or {}).get("effect_size")
        train_worse = train_d is not None and before_train_d is not None and train_d < before_train_d
        if worse and train_worse:
            undertrained = worse
        elif worse:
            signals.append(f"eval {' and '.join(worse)} worse than the previous kept iteration while train metrics held up")
    gap = None if ev.get("auc_roc") is None or tr.get("auc_roc") is None else tr["auc_roc"] - ev["auc_roc"]
    if gap is not None and gap > config.OVERFIT_AUC_GAP:
        signals.append(f"train AUC {tr['auc_roc']:.4f} is {gap:.4f} above eval AUC {ev['auc_roc']:.4f}")
    out["overfitting_signals"] = signals

    if loss_fell and signals:
        out["rule"] = "overfitting"
        if settings["epochs"] > 2:
            out["suggestion"] = {"epochs": max(2, settings["epochs"] - 1)}
        elif settings["warmup_ratio"] == 0:
            out["suggestion"] = {"warmup_ratio": 0.1}
        out["message"] = ("Training loss decreased but " + "; ".join(signals) + " (overfitting)"
                          + (f"; next try {_describe(out['suggestion'])}." if out["suggestion"]
                             else "; epochs and warmup are already at the instructions' fallback values."))
    elif undertrained:
        out["rule"] = "undertrained"
        out["message"] = (f"Eval {' and '.join(undertrained)} worse than the previous kept iteration, and train metrics "
                          "got worse too: this configuration learns less (undertraining, not overfitting). "
                          "Keep the previous kept iteration's settings.")
    elif plateau_epoch:
        out["rule"] = "loss_plateau"
        out["suggestion"] = {"epochs": plateau_epoch - 1}
        out["message"] = (f"Training loss stopped falling at epoch {plateau_epoch}, so the extra epochs add nothing; "
                          f"next try {_describe(out['suggestion'])}.")
    elif all_met:
        out["rule"] = "targets_met"
        out["message"] = ("All targets met and no rule fired. Optionally run a comparison iteration "
                          f"(e.g. {_describe({'epochs': max(2, settings['epochs'] - 2)})} or "
                          f"{_describe({'warmup_ratio': 0.1})}) so the final settings are backed by a logged comparison.")
    else:
        out["rule"] = "targets_not_met"
        missing = [k for k, t in tgt.items() if not t["met"]]
        out["message"] = (f"Targets not met ({', '.join(missing)}) and neither instruction rule applies; "
                          f"consider {_describe({'epochs': settings['epochs'] + 2})}.")
    return out


def _describe(suggestion: dict) -> str:
    return ", ".join(_fmt_setting(k, v) for k, v in suggestion.items())


def keep_decision(ev: dict, before: dict, before_label: str, loss_flat: bool) -> tuple[bool, str]:
    """Keep an iteration when it beats the iteration it is compared against on eval Cohen's d.
    `loss_flat`: the loss did not decrease after epoch 1 (the instructions' first rule)."""
    if loss_flat:
        return False, "No: training loss did not decrease after epoch 1"
    d, d0 = ev.get("effect_size"), before.get("effect_size")
    if d is None:
        return False, "No: effect size undefined"
    if d0 is None or d > d0:
        return True, f"Yes: best so far (Cohen's d higher than {before_label})"
    return False, f"No: Cohen's d not higher than {before_label}"


def deltas(cur: dict, before: dict, keys=("effect_size", "false_positive_rate", "margin", "auc_roc", "cluster_purity")) -> dict:
    return {k: round(cur[k] - before[k], 4) for k in keys if cur.get(k) is not None and before.get(k) is not None}


def describe_deltas(d: dict) -> str:
    names = {"effect_size": "d", "false_positive_rate": "FPR", "margin": "margin", "auc_roc": "AUC", "cluster_purity": "purity"}
    return ", ".join(f"{names.get(k, k)}: {v:+.4f}" for k, v in d.items())


def settings_diff(cur: dict, prev: Optional[dict]) -> list[str]:
    """Human-readable changes from the previous iteration's settings."""
    if not prev:
        return []
    return [f"{SETTING_KEYS[k]} {prev.get(k):g} → {cur[k]:g}" for k in SETTING_KEYS if prev.get(k) != cur[k]]
