"""Shared pytest fixtures. pytest.ini puts src/ on the import path."""

import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

import config
from linguistic_judge import BatchScores, PairScore
from models import DatingPair


def make_pair(text_1="boy: I love hiking", text_2="girl: I love running", label=1,
              category="lifestyle", subcategory="active", pair_type="compatible") -> DatingPair:
    return DatingPair(text_1=text_1, text_2=text_2, label=label, category=category,
                      subcategory=subcategory, pair_type=pair_type)


@pytest.fixture
def pair_factory():
    return make_pair


def write_jsonl(path, rows):
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")


class FakeJudgeClient:
    """Stands in for the instructor client: scores every item 8 and records each request."""

    def __init__(self, score=8, drop_ids=(), fail_first=0):
        self.score, self.drop_ids, self.fail_first = score, set(drop_ids), fail_first
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create_with_completion=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError("simulated outage")
        n = int(re.search(r"Rate these (\d+) items", kwargs["messages"][1]["content"]).group(1))
        scores = [PairScore(id=i, readability=self.score, coherence=self.score, naturalness=self.score,
                            repetition=self.score) for i in range(n) if i not in self.drop_ids]
        self.drop_ids = set()  # only drop on the first request, so a retry can fill the gap
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50, cost=0.001)
        return BatchScores(scores=scores), SimpleNamespace(usage=usage)


@pytest.fixture
def fake_judge():
    return FakeJudgeClient


@pytest.fixture
def project_tmp(tmp_path, monkeypatch):
    """Point every config path at a temporary project with a small, valid dataset."""
    data = tmp_path / "data"
    data.mkdir()
    for name, value in {
        "DATA_DIR": data,
        "TRAIN_FILE": data / "dating_pairs.jsonl",
        "TRAIN_METADATA_FILE": data / "dating_pairs_metadata.json",
        "EVAL_FILE": data / "eval_pairs.jsonl",
        "EVAL_METADATA_FILE": data / "eval_pairs_metadata.json",
        "LOG_DIR": tmp_path / "logs",
        "REPORTS_DIR": tmp_path / "reports",
        "JUDGMENTS_DIR": tmp_path / "judgments",
        "README_PATH": tmp_path / "README.md",
        "PROJECT_ROOT": tmp_path,
        "ITERATION": 9,
    }.items():
        monkeypatch.setattr(config, name, value)
    return tmp_path


class FakeEncoder:
    """Deterministic unit vectors from a hash of each text (plus `salt`, to fake a different model);
    counts how many texts it encoded."""

    def __init__(self, dim=8, salt=""):
        self.dim, self.salt, self.encoded = dim, salt, 0

    def encode(self, texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        self.encoded += len(texts)
        out = []
        for t in texts:
            seed = int(hashlib.md5((self.salt + t).encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=self.dim)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)
