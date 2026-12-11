import json

import numpy as np
import pytest

import baseline
import config
import embedding as emb
import iteration_log
import metrics as M
from conftest import FakeEncoder, make_pair, write_jsonl

# ── Metrics ───────────────────────────────────────────────────────────────────


def test_core_metrics_by_hand():
    sims = np.array([0.9, 0.7, 0.6, 0.4, 0.2, 0.1])
    labels = np.array([1, 1, 0, 1, 0, 0])
    m = M.core_metrics(sims, labels, threshold=0.5)
    assert m["compatible_mean_similarity"] == pytest.approx(2.0 / 3, abs=1e-4)
    assert m["incompatible_mean_similarity"] == pytest.approx(0.3, abs=1e-4)
    assert m["margin"] == pytest.approx(2.0 / 3 - 0.3, abs=1e-4)
    # sample variances: compatible 0.06333, incompatible 0.07000 -> pooled 0.06667 (equal group sizes)
    assert m["effect_size"] == pytest.approx((2.0 / 3 - 0.3) / np.sqrt(0.066667), abs=1e-3)
    assert m["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-4)  # 0.6 >= 0.5
    assert m["auc_roc"] == pytest.approx(8 / 9, abs=1e-4)
    assert (m["n"], m["n_compatible"], m["n_incompatible"]) == (6, 3, 3)


def test_cohens_d_edge_cases():
    assert M.cohens_d(np.array([0.5]), np.array([0.1, 0.2])) is None       # too few
    assert M.cohens_d(np.array([0.5, 0.5]), np.array([0.5, 0.5])) is None  # zero spread
    assert M.cohens_d(np.array([0.9, 0.8]), np.array([0.2, 0.1])) > 0


def test_cluster_purity():
    sims = np.array([0.9, 0.85, 0.8, 0.2, 0.15, 0.1])
    assert M.cluster_purity(sims, np.array([1, 1, 1, 0, 0, 0])) == 1.0
    assert M.cluster_purity(sims, np.array([1, 0, 1, 0, 1, 0])) == pytest.approx(4 / 6)
    assert M.cluster_purity(np.full(4, 0.5), np.array([1, 1, 1, 0])) == 0.75  # one cluster only


def test_single_label_and_empty_inputs():
    m = M.core_metrics(np.array([0.2, 0.3]), np.array([0, 0]), 0.5)
    assert m["margin"] is None and m["effect_size"] is None and m["auc_roc"] is None
    assert m["false_positive_rate"] == 0.0


def test_classification_metrics():
    c = M.classification_metrics(np.array([0.9, 0.6, 0.4, 0.1]), np.array([1, 0, 1, 0]), 0.5)
    assert c["confusion_matrix"] == {"true_positive": 1, "false_positive": 1, "true_negative": 1, "false_negative": 1}
    assert c["accuracy"] == 0.5 and c["precision"] == 0.5 and c["recall"] == 0.5 and c["f1"] == 0.5
    none_pred = M.classification_metrics(np.array([0.1, 0.2]), np.array([1, 0]), 0.5)
    assert none_pred["precision"] is None and none_pred["f1"] is None


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    sims = np.r_[rng.normal(0.7, 0.1, 200), rng.normal(0.4, 0.1, 200)]
    labels = np.r_[np.ones(200, int), np.zeros(200, int)]
    ci = M.bootstrap_ci(sims, labels, 0.5, n=200, seed=1)
    m = M.core_metrics(sims, labels, 0.5)
    for k in ("margin", "effect_size", "false_positive_rate", "auc_roc"):
        assert ci[k][0] <= m[k] <= ci[k][1]
    assert ci == M.bootstrap_ci(sims, labels, 0.5, n=200, seed=1)
    assert M.bootstrap_ci(sims[:1], labels[:1], 0.5) == {}


def test_separation_test():
    t = M.separation_test(np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]), np.array([1, 1, 1, 0, 0, 0]))
    assert t["p_value"] < 0.1


def test_group_breakdown_single_label_group_compares_against_all_other_label():
    sims = np.array([0.8, 0.7, 0.3, 0.2, 0.9, 0.95])
    labels = np.array([1, 1, 0, 0, 0, 0])
    groups = ["values", "values", "values", "values", "dealbreakers", "dealbreakers"]
    out = M.group_breakdown(sims, labels, groups, 0.5)
    assert "compared_against" not in out["values"]
    deal = out["dealbreakers"]
    assert deal["compared_against"] == "all compatible pairs"
    assert deal["margin"] == pytest.approx(0.75 - 0.925, abs=1e-4)  # compatible mean − dealbreaker mean
    assert deal["false_positive_rate"] == 1.0 and deal["cluster_purity"] is None
    assert deal["small_group"]


def test_pair_type_breakdown_and_hardest():
    sims = np.array([0.9, 0.2, 0.8, 0.1])
    labels = np.array([1, 1, 0, 0])
    types = ["compatible", "compatible", "dealbreaker", "dealbreaker"]
    pt = M.pair_type_breakdown(sims, labels, types, 0.5)
    assert pt["compatible"]["missed_match_rate"] == 0.5 and pt["compatible"]["false_positive_rate"] is None
    assert pt["dealbreaker"]["false_positive_rate"] == 0.5
    rows = [{"i": i} for i in range(4)]
    hard = M.hardest_examples(sims, labels, rows, k=1)
    assert hard["false_positives"][0]["i"] == 2 and hard["missed_matches"][0]["i"] == 1


# ── Embedding helpers ─────────────────────────────────────────────────────────


def test_encode_pairs_encodes_each_statement_once_and_round_trips(tmp_path):
    a, b, c = "boy: I love jazz", "girl: I love rock", "girl: I hate jazz"
    pairs = [make_pair(a, b), make_pair(a, c, label=0, pair_type="incompatible"), make_pair(b, a)]
    fake = FakeEncoder()
    enc = emb.encode_pairs(fake, pairs)
    assert fake.encoded == 3 and len(enc.texts) == 3
    sims = enc.similarities
    assert sims[0] == pytest.approx(sims[2])  # cosine ignores order
    assert np.all(np.abs(sims) <= 1 + 1e-6)

    path = tmp_path / "e.npz"
    emb.save_embeddings(path, {"eval": enc})
    back = emb.load_embeddings(path)["eval"]
    assert back.texts == enc.texts and np.allclose(back.similarities, sims)


def test_iteration_log_entry_is_replaced_not_duplicated(tmp_path):
    path = tmp_path / "iteration_log.md"
    iteration_log.write_entry(path, 1, "Baseline", {"Change": "first"})
    iteration_log.write_entry(path, 2, "Fine-tune", {"Change": "epochs 4"})
    iteration_log.write_entry(path, 1, "Baseline", {"Change": "second"})
    text = path.read_text()
    assert text.count("<!-- iteration:1 -->") == 1 and "second" in text and "first" not in text
    assert text.index("iteration:1") < text.index("iteration:2")
    assert "| Keep? | — |" in text
    assert iteration_log.summarize({"effect_size": 0.5, "false_positive_rate": 0.2}) == "Cohen's d = 0.5000, FPR = 0.2000"


# ── Baseline end to end ───────────────────────────────────────────────────────


def _dataset():
    rows = []
    for i in range(60):
        rows.append(make_pair(f"boy: I love hobby {i}", f"girl: I enjoy hobby {i}", label=1,
                              category=("values", "lifestyle", "interests")[i % 3]).model_dump())
        rows.append(make_pair(f"girl: I smoke {i}", f"boy: I never date smokers {i}", label=0,
                              category="dealbreakers", pair_type="dealbreaker").model_dump())
    return rows


@pytest.fixture
def baseline_project(project_tmp, monkeypatch):
    monkeypatch.setattr(config, "ITERATION", 1)
    monkeypatch.setattr(config, "EMBEDDINGS_DIR", project_tmp / "embeddings")
    monkeypatch.setattr(config, "ITERATION_LOG", project_tmp / "logs" / "iteration_log.md")
    monkeypatch.setattr(config, "BASE_MODEL", "fake/model")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "fake/model")
    write_jsonl(config.TRAIN_FILE, _dataset())
    write_jsonl(config.EVAL_FILE, _dataset()[:60])
    config.REPORTS_DIR.mkdir(parents=True)
    (config.REPORTS_DIR / "data_quality_0.json").write_text(json.dumps({"overall": {"score": 90, "passed": True}}))
    return project_tmp


def test_baseline_end_to_end(baseline_project):
    report = baseline.run(model=FakeEncoder())
    saved = json.loads((config.REPORTS_DIR / "base_metrics.json").read_text())
    for k in baseline.HEADLINE:
        assert k in saved
    assert saved["eval"]["by_category"]["dealbreakers"]["compared_against"] == "all compatible pairs"
    assert set(saved["chart_categories"]) == {"dealbreakers", "values", "lifestyle", "interests"}
    assert saved["train"]["n"] == 120 and "by_category" not in saved["train"]
    assert (config.REPORTS_DIR / "similarities_1.csv").read_text().count("\n") == 61
    assert (config.EMBEDDINGS_DIR / "embeddings_1.npz").exists()
    assert "Iteration 1: Baseline" in config.ITERATION_LOG.read_text()
    log = (baseline_project / "logs" / "main_1.log").read_text()
    assert "BASELINE PHASE START" in log and "BASELINE PHASE END" in log
    assert report["iteration"] == 1


def test_baseline_refuses_to_overwrite_without_force(baseline_project):
    baseline.run(model=FakeEncoder())
    with pytest.raises(baseline.PhaseError, match="--force"):
        baseline.run(model=FakeEncoder())
    baseline.run(force=True, model=FakeEncoder())


@pytest.mark.parametrize("setting, value, message", [
    ("ITERATION", 2, "ITERATION=1"),
    ("EMBEDDING_MODEL", "some/finetuned", "differs from BASE_MODEL"),
])
def test_baseline_preconditions(baseline_project, monkeypatch, setting, value, message):
    monkeypatch.setattr(config, setting, value)
    with pytest.raises(baseline.PhaseError, match=message):
        baseline.run(model=FakeEncoder())


def test_baseline_requires_passed_quality_gate(baseline_project):
    (config.REPORTS_DIR / "data_quality_0.json").write_text(json.dumps({"overall": {"score": 40, "passed": False}}))
    with pytest.raises(baseline.PhaseError, match="gate"):
        baseline.run(model=FakeEncoder())
    assert baseline.main([]) == 2


@pytest.mark.slow
def test_real_model_self_similarity():
    model = emb.load_model(config.BASE_MODEL)
    pairs = [make_pair("boy: I love hiking", "girl: I love hiking")]
    v = emb.encode_texts(model, ["boy: I love hiking"])
    assert v.shape == (1, 384) and np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)
    assert emb.encode_pairs(model, pairs).similarities[0] > 0.8
