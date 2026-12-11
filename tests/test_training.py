import json
from types import SimpleNamespace

import numpy as np
import pytest

import advisor
import baseline
import config
import train
import visualize
from conftest import FakeEncoder, make_pair, write_jsonl

SETTINGS = {"epochs": 4, "batch_size": 16, "learning_rate": 2e-5, "warmup_ratio": 0.0}


def _ev(d=1.0, fpr=0.2, auc=0.9, margin=0.3, purity=0.8, ci=True):
    m = {"effect_size": d, "false_positive_rate": fpr, "auc_roc": auc, "margin": margin, "cluster_purity": purity}
    if ci:
        m["confidence_intervals_95"] = {"effect_size": [d - 0.1, d + 0.1], "false_positive_rate": [fpr - 0.03, fpr + 0.03]}
    return m


# ── Advisor rules ─────────────────────────────────────────────────────────────


def test_loss_is_flat():
    assert advisor.loss_is_flat(0.20, 0.199)       # only 0.5% lower
    assert not advisor.loss_is_flat(0.20, 0.19)    # 5% lower
    assert advisor.loss_is_flat(0.20, 0.21)        # went up


def test_loss_flat_suggests_learning_rate_then_batch_size():
    flat = {"epoch_losses": [0.2, 0.2], "stopped_early": True}
    a = advisor.advise(SETTINGS, flat, _ev(), _ev(), _ev(), True)
    assert a["rule"] == "loss_flat" and a["suggestion"] == {"learning_rate": 1e-5}
    a = advisor.advise({**SETTINGS, "learning_rate": 1e-5}, flat, _ev(), _ev(), _ev(), True)
    assert a["suggestion"] == {"batch_size": 32}
    a = advisor.advise({**SETTINGS, "learning_rate": 1e-5, "batch_size": 32}, flat, _ev(), _ev(), _ev(), True)
    assert a["suggestion"] == {} and "fallback" in a["message"]


def test_later_plateau_suggests_fewer_epochs_not_loss_flat():
    t = {"epoch_losses": [0.2, 0.1, 0.0995], "stopped_early": True}
    a = advisor.advise(SETTINGS, t, _ev(), _ev(), _ev(), True)
    assert a["rule"] == "loss_plateau" and a["suggestion"] == {"epochs": 2}


def test_overfitting_from_worse_eval_and_from_train_eval_gap():
    falling = {"epoch_losses": [0.2, 0.1, 0.05, 0.02], "stopped_early": False}
    before = _ev(d=2.0, fpr=0.1)
    a = advisor.advise(SETTINGS, falling, _ev(d=1.5, fpr=0.1), _ev(d=2.5), before, before_is_baseline=False,
                       before_train=_ev(d=2.2))
    assert a["rule"] == "overfitting" and a["suggestion"] == {"epochs": 3}
    # eval AND train both worse: undertraining, not overfitting
    a = advisor.advise(SETTINGS, falling, _ev(d=1.5, fpr=0.1), _ev(d=1.8), before, before_is_baseline=False,
                       before_train=_ev(d=2.2))
    assert a["rule"] == "undertrained" and a["suggestion"] == {}
    # iteration 2: compared with the baseline, so only the train/eval AUC gap counts
    a = advisor.advise(SETTINGS, falling, _ev(auc=0.85), _ev(auc=0.99), _ev(d=-0.3), before_is_baseline=True)
    assert a["rule"] == "overfitting" and "train AUC" in a["overfitting_signals"][0]
    a = advisor.advise({**SETTINGS, "epochs": 2}, falling, _ev(auc=0.85), _ev(auc=0.99), _ev(), True)
    assert a["suggestion"] == {"warmup_ratio": 0.1}


def test_targets_met_and_not_met():
    falling = {"epoch_losses": [0.2, 0.1], "stopped_early": False}
    a = advisor.advise(SETTINGS, falling, _ev(), _ev(auc=0.92), _ev(d=-0.3), True)
    assert a["rule"] == "targets_met" and a["all_targets_met"] and a["suggestion"] == {}
    a = advisor.advise(SETTINGS, falling, _ev(d=0.3, fpr=0.5), _ev(d=0.3, auc=0.9), _ev(d=-0.3), True)
    assert a["rule"] == "targets_not_met" and not a["targets"]["effect_size"]["met"]
    assert not a["targets"]["false_positive_rate"]["met"] and a["targets"]["margin"]["met"]


def test_keep_decision_and_deltas():
    assert advisor.keep_decision(_ev(d=1.0), _ev(d=0.5), "iteration 2", False)[0]
    assert not advisor.keep_decision(_ev(d=0.4), _ev(d=0.5), "iteration 2", False)[0]
    assert not advisor.keep_decision(_ev(d=9.0), _ev(d=0.5), "iteration 2", True)[0]
    d = advisor.deltas(_ev(d=1.0, fpr=0.2), _ev(d=0.5, fpr=0.3))
    assert d["effect_size"] == 0.5 and d["false_positive_rate"] == -0.1
    assert advisor.describe_deltas({"effect_size": 0.5}) == "d: +0.5000"
    assert advisor.settings_diff({**SETTINGS, "epochs": 3}, SETTINGS) == ["EPOCHS 4 → 3"]


# ── Loss callback ─────────────────────────────────────────────────────────────


def _drive(callback, epoch_step_losses):
    state, control = SimpleNamespace(global_step=0), SimpleNamespace(should_training_stop=False)
    for losses in epoch_step_losses:
        for loss in losses:
            state.global_step += 1
            callback.on_log(None, state, control, logs={"loss": loss, "epoch": 0})
        callback.on_epoch_end(None, state, control)
        if control.should_training_stop:
            break
    return control


def test_loss_callback_stops_when_epoch_loss_flat(caplog):
    import logging

    cb = train.make_loss_callback(logging.getLogger("t"), steps_per_epoch=2)
    control = _drive(cb, [[0.3, 0.1], [0.2, 0.2], [0.1, 0.1]])
    assert control.should_training_stop and cb.stopped_early
    assert cb.epoch_losses == [pytest.approx(0.2), pytest.approx(0.2)] and len(cb.step_losses) == 4

    cb = train.make_loss_callback(logging.getLogger("t"), steps_per_epoch=2)
    control = _drive(cb, [[0.3, 0.2], [0.2, 0.1], [0.1, 0.05]])
    assert not control.should_training_stop and len(cb.epoch_losses) == 3


# ── Training phase end to end (fake trainer) ──────────────────────────────────


def _dataset():
    rows = []
    for i in range(60):
        rows.append(make_pair(f"boy: I love hobby {i}", f"girl: I enjoy hobby {i}", label=1,
                              category=("values", "lifestyle", "interests")[i % 3]).model_dump())
        rows.append(make_pair(f"girl: I smoke {i}", f"boy: I never date smokers {i}", label=0,
                              category="dealbreakers", pair_type="dealbreaker").model_dump())
    return rows


def fake_trainer(losses=(0.3, 0.2, 0.15, 0.12), stopped=False, salt="tuned"):
    def _train(pairs, settings, out_dir, logger):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.txt").write_text("fake")
        steps = [l for l in losses for _ in range(3)]
        return train.TrainingResult(model=FakeEncoder(salt=salt), epoch_losses=list(losses), step_losses=steps,
                                    steps_per_epoch=3, epochs_completed=len(losses), stopped_early=stopped,
                                    stop_reason="flat" if stopped else None, seconds=1.0, warmup_steps=0, device="cpu")
    return _train


@pytest.fixture
def train_project(project_tmp, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDINGS_DIR", project_tmp / "embeddings")
    monkeypatch.setattr(config, "MODELS_DIR", project_tmp / "models")
    monkeypatch.setattr(config, "CHARTS_DIR", project_tmp / "reports" / "charts")
    monkeypatch.setattr(config, "ITERATION_LOG", project_tmp / "logs" / "iteration_log.md")
    monkeypatch.setattr(config, "BASE_MODEL", "fake/model")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "fake/model")
    for k, v in (("EPOCHS", 4), ("BATCH_SIZE", 16), ("LEARNING_RATE", 2e-5), ("WARMUP_RATIO", 0.0)):
        monkeypatch.setattr(config, k, v)
    write_jsonl(config.TRAIN_FILE, _dataset())
    write_jsonl(config.EVAL_FILE, _dataset()[:60])
    config.REPORTS_DIR.mkdir(parents=True)
    (config.REPORTS_DIR / "data_quality_0.json").write_text(json.dumps({"overall": {"score": 90, "passed": True}}))
    monkeypatch.setattr(config, "ITERATION", 1)
    baseline.run(model=FakeEncoder())
    monkeypatch.setattr(config, "ITERATION", 2)
    return project_tmp


def test_training_end_to_end(train_project):
    report = train.run(trainer=fake_trainer())
    saved = json.loads((config.REPORTS_DIR / "metrics_2.json").read_text())
    for k in train.E.HEADLINE:
        assert k in saved
    assert saved["phase"] == "fine-tuning" and saved["comparison"]["before"] == "baseline (iteration 1)"
    assert saved["training"]["epoch_losses"] == [0.3, 0.2, 0.15, 0.12]
    assert saved["training"]["settings"] == SETTINGS and saved["advice"]["rule"]
    assert set(saved["targets"]) == set(config.TARGETS)
    assert (config.REPORTS_DIR / "similarities_2.csv").exists()
    assert (config.EMBEDDINGS_DIR / "embeddings_2.npz").exists()
    log = config.ITERATION_LOG.read_text()
    assert "Iteration 2: Fine-tuning" in log and "Starting configuration" in log and "EPOCHS=4" in log
    run_log = (train_project / "logs" / "main_2.log").read_text()
    assert "TRAINING PHASE START" in run_log and "SIDE BY SIDE" in run_log and "TRAINING PHASE END" in run_log
    assert report["iteration"] == 2


def test_second_iteration_logs_changes_and_compares_with_kept(train_project, monkeypatch):
    train.run(trainer=fake_trainer())
    first = json.loads((config.REPORTS_DIR / "metrics_2.json").read_text())
    monkeypatch.setattr(config, "ITERATION", 3)
    monkeypatch.setattr(config, "EPOCHS", 3)
    train.run(trainer=fake_trainer(losses=(0.3, 0.2, 0.15), salt="other"))
    third = json.loads((config.REPORTS_DIR / "metrics_3.json").read_text())
    assert third["training"]["changes_from_previous"] == ["EPOCHS 4 → 3"]
    expected_before = "iteration 2" if first["keep"] else "baseline (iteration 1)"
    assert third["comparison"]["before"] == expected_before
    log = config.ITERATION_LOG.read_text()
    assert "EPOCHS 4 → 3 (vs iteration 2)" in log and "Suggested by iteration 2" in log
    assert "Adjustment from iteration 2: EPOCHS 4 → 3" in (train_project / "logs" / "main_3.log").read_text()


def test_loss_flat_iteration_is_not_kept(train_project):
    report = train.run(trainer=fake_trainer(losses=(0.3, 0.3), stopped=True))
    assert report["advice"]["rule"] == "loss_flat" and report["keep"] is False
    assert "stopped early" in config.ITERATION_LOG.read_text()


def test_training_preconditions(train_project, monkeypatch):
    train.run(trainer=fake_trainer())
    with pytest.raises(train.PhaseError, match="--force"):
        train.run(trainer=fake_trainer())
    train.run(force=True, reason="rerun", trainer=fake_trainer())
    assert "| Reason | rerun |" in config.ITERATION_LOG.read_text()
    monkeypatch.setattr(config, "ITERATION", 1)
    with pytest.raises(train.PhaseError, match="start at 2"):
        train.run(trainer=fake_trainer())
    monkeypatch.setattr(config, "ITERATION", 5)
    (config.REPORTS_DIR / "base_metrics.json").unlink()
    with pytest.raises(train.PhaseError, match="baseline first"):
        train.run(trainer=fake_trainer())


# ── Charts ────────────────────────────────────────────────────────────────────


def test_all_six_charts_are_written(train_project):
    train.run(trainer=fake_trainer())
    paths = visualize.run()
    assert len(paths) == 6
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000
    assert visualize.pick_iteration({2: {"keep": True, "effect_size": 1.0}, 3: {"keep": True, "effect_size": 2.0},
                                     4: {"keep": False, "effect_size": 9.0}}, None) == 3


# ── Real model ────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_real_fine_tune_tiny(tmp_path, monkeypatch):
    import logging

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    pairs = [make_pair(f"boy: I love hobby {i}", f"girl: I enjoy hobby {i}") for i in range(16)] + [
        make_pair(f"girl: I smoke {i}", f"boy: I never date smokers {i}", label=0, category="dealbreakers",
                  pair_type="dealbreaker") for i in range(16)]
    r = train.fine_tune(pairs, {**SETTINGS, "epochs": 1}, tmp_path / "m", logging.getLogger("t"))
    assert r.epochs_completed == 1 and len(r.step_losses) == 2 and (tmp_path / "m" / "model.safetensors").exists()
    assert np.isfinite(r.epoch_losses[0])
