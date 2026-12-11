import json

import pytest

import config
import explore
import linguistic_judge as judge
import quality_checks as qc
import quality_score as qs
from conftest import make_pair, write_jsonl
from loader import LoadResult


def distinct_pairs(n):
    return [make_pair(f"boy: I love item {i}", f"girl: I enjoy thing {i}", label=i % 2,
                      pair_type="compatible" if i % 2 else "incompatible") for i in range(n)]


# ── Scoring ───────────────────────────────────────────────────────────────────

def test_normalized_entropy():
    assert qc.normalized_entropy([5, 5], 2) == pytest.approx(1.0)
    assert qc.normalized_entropy([10], 4) == 0.0
    assert qc.normalized_entropy([], 4) == 0.0


def test_data_quality_score():
    pairs = distinct_pairs(100)
    load = LoadResult(path=None, pairs=pairs, complete_rows=100)
    d = qs.data_quality([load], pairs, metadata_mismatch_count=0)
    assert d["score"] == 100 and d["passed"]
    d2 = qs.data_quality([load], pairs, metadata_mismatch_count=2)
    assert d2["components"]["consistency"] == 90


def test_diversity_label_balance_component():
    d = qs.diversity(distinct_pairs(10), preference_items=150)
    assert d["components"]["label_balance"] == 100
    assert d["components"]["vocabulary_richness"] == 50


def test_linguistic_and_overall():
    ling = qs.linguistic_quality({"score": 70, "judged": 3, "means": dict.fromkeys(judge.CRITERIA, 7.0)}, sampled=False)
    assert ling["score"] == 70 and ling["passed"]
    assert qs.linguistic_quality({"score": None}, sampled=False)["score"] is None

    dims = {name: {"score": 70.0, "target": t, "passed": True if t else None} for name, t in qs.TARGETS.items() if name != "Overall"}
    o = qs.overall(dims)
    assert o == {"score": 70.0, "target": 60, "passed": True}
    assert qs.targets_met(dims, o) == (5, 5)

    dims["Linguistic Quality"] = {"score": None, "target": 50, "passed": None}
    assert qs.overall(dims)["score"] is None


def test_real_life_matching():
    rows = [make_pair(text_1=f"boy: r{i}", label=i % 2, category="realistic_example", pair_type="curated_realistic")
            for i in range(2)]
    assert qs.real_life_matching(rows + distinct_pairs(300))["score"] == 100
    assert qs.real_life_matching(rows)["components"]["share_below_1pct"] == 0


# ── Judge ─────────────────────────────────────────────────────────────────────

def test_judge_scores_and_caches(tmp_path, fake_judge):
    pairs = distinct_pairs(45)
    cache = tmp_path / "cache.jsonl"
    client = fake_judge()
    run = judge.judge_pairs(pairs, client=client, batch_size=20, concurrency=2, max_attempts=1, cache_file=cache, log=lambda m: None)
    assert run.judged_now == 45 and not run.missing and client.calls == 3
    assert run.prompt_tokens == 300 and run.cost_usd == pytest.approx(0.003)
    assert len(cache.read_text().splitlines()) == 45

    again = fake_judge()
    run2 = judge.judge_pairs(pairs, client=again, cache_file=cache, log=lambda m: None)
    assert run2.from_cache == 45 and again.calls == 0


def test_judge_retries_missing_items_and_failures(tmp_path, fake_judge):
    pairs = distinct_pairs(10)
    client = fake_judge(drop_ids={2, 5})
    run = judge.judge_pairs(pairs, client=client, batch_size=10, max_attempts=2, cache_file=tmp_path / "c.jsonl", log=lambda m: None)
    assert not run.missing and client.calls == 2

    flaky = fake_judge(fail_first=1)
    run = judge.judge_pairs(pairs, client=flaky, batch_size=10, max_attempts=2, cache_file=tmp_path / "d.jsonl", log=lambda m: None)
    assert run.failed_batches == 1 and not run.missing

    dead = fake_judge(fail_first=99)
    run = judge.judge_pairs(pairs, client=dead, batch_size=10, max_attempts=2, cache_file=tmp_path / "e.jsonl", log=lambda m: None)
    assert len(run.missing) == 10


def test_summarize():
    recs = [{"readability": 8, "coherence": 6, "naturalness": 4, "repetition": 10, "issue": ""},
            {"readability": 8, "coherence": 6, "naturalness": 4, "repetition": 10, "issue": "stiff"}]
    s = judge.summarize(recs)
    assert s["score"] == 70 and s["pairs_with_issues"] == 1
    assert judge.summarize([]) == {"judged": 0, "score": None}


def test_sample_is_reproducible():
    pairs = distinct_pairs(50)
    assert judge.sample_pairs(pairs, 10) == judge.sample_pairs(pairs, 10)
    assert len(judge.sample_pairs(pairs, 100)) == 50


# ── End to end ────────────────────────────────────────────────────────────────

def _write_dataset(root):
    train = [p.model_dump() for p in distinct_pairs(200)]
    train += [make_pair(f"boy: real {i}", f"girl: real {i}", label=i % 2, category="realistic_example",
                        pair_type="curated_realistic").model_dump() for i in range(1)]
    for i, row in enumerate(train[:200]):
        row["category"] = ("lifestyle", "interests", "values", "lifestyle")[i % 4]
    eval_ = [make_pair(f"girl: eval {i}", f"boy: other {i}", label=i % 2,
                       pair_type="compatible" if i % 2 else "incompatible").model_dump() for i in range(40)]
    write_jsonl(config.TRAIN_FILE, train + ["{broken"])
    write_jsonl(config.EVAL_FILE, eval_)
    for path, rows in ((config.TRAIN_METADATA_FILE, train), (config.EVAL_METADATA_FILE, eval_)):
        path.write_text(json.dumps({
            "total_pairs": len(rows), "compatible_pairs": sum(r["label"] for r in rows),
            "incompatible_pairs": sum(1 - r["label"] for r in rows), "dealbreaker_pairs": 0, "complex_pairs": 0,
            "llm_judged_pairs": 0, "realistic_pairs": sum(r["pair_type"] == "curated_realistic" for r in rows),
            "subtle_mismatch_pairs": 0, "categories_used": sorted({r["category"] for r in rows}),
        }))


def test_explore_end_to_end(project_tmp, fake_judge):
    _write_dataset(project_tmp)
    config.README_PATH.write_text("# Project\n\nIntro.\n")

    report = explore.run(judge_client=fake_judge(score=8))

    assert report["files"]["train"]["invalid"] == 1
    assert (config.DATA_DIR / "invalid_dating_pairs.jsonl").read_text().strip() == "{broken"
    assert report["linguistic_judge"]["status"] == "complete"
    assert report["dimensions"]["Linguistic Quality"]["score"] == 80
    assert report["overall"]["score"] is not None
    assert (project_tmp / "reports" / "data_quality_9.json").exists()

    log = (project_tmp / "logs" / "main_9.log").read_text()
    assert "DATA QUALITY PHASE START" in log and "DATA QUALITY PHASE END" in log
    assert "line 202: invalid JSON" in log and "Targets met:" in log

    readme = config.README_PATH.read_text()
    assert readme.startswith("# Project") and readme.count(explore.README_START) == 1
    explore.run(judge_client=fake_judge(score=8))  # rerun replaces the table rather than adding another
    assert config.README_PATH.read_text().count(explore.README_START) == 1


def test_explore_gate_exit_code(project_tmp, fake_judge, monkeypatch):
    _write_dataset(project_tmp)
    monkeypatch.setattr(config, "make_client", lambda: fake_judge(score=1))
    monkeypatch.setitem(qs.TARGETS, "Overall", 99)  # make the gate fail
    assert explore.main([]) == 1
    report = json.loads((project_tmp / "reports" / "data_quality_9.json").read_text())
    assert report["dimensions"]["Linguistic Quality"]["score"] == 10
    assert report["overall"]["passed"] is False

    monkeypatch.setitem(qs.TARGETS, "Overall", 0)
    assert explore.main([]) == 0


def test_explore_skip_judge(project_tmp):
    _write_dataset(project_tmp)
    report = explore.run(skip_judge=True)
    assert report["overall"]["score"] is None and report["linguistic_judge"]["status"] == "skipped"
