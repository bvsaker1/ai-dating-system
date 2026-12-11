"""
LLM judge for Linguistic Quality (Exploration phase, step 4).

Pairs are sent in batches to JUDGE_MODEL through OpenRouter. The judge scores each pair's
readability, coherence, naturalness and repetition from 1 to 10; it never sees the label.

Scores are cached in data/judgments/linguistic_<model>.jsonl, keyed by a hash of the two
statements, so a rerun only judges pairs it hasn't seen. The cache is per model rather than
per iteration: the data doesn't change between training iterations, so neither do its scores.
"""

import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

import config
from models import DatingPair

BATCH_SIZE = 20
CRITERIA = ("readability", "coherence", "naturalness", "repetition")


class PairScore(BaseModel):
    id: int = Field(description="The item's id, exactly as given")
    readability: int = Field(ge=1, le=10)
    coherence: int = Field(ge=1, le=10)
    naturalness: int = Field(ge=1, le=10)
    repetition: int = Field(ge=1, le=10, description="10 = no awkward repetition")
    issue: str = Field(default="", description="What lowered a score, at most 15 words; empty if nothing")


class BatchScores(BaseModel):
    scores: list[PairScore]


@dataclass
class JudgeRun:
    scores: dict[str, dict] = field(default_factory=dict)  # pair hash -> score record
    judged_now: int = 0
    from_cache: int = 0
    missing: list[str] = field(default_factory=list)  # pair hashes the judge never scored
    requests: int = 0
    failed_batches: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def pair_hash(p: DatingPair) -> str:
    return hashlib.sha1(f"{p.text_1}\n{p.text_2}".encode()).hexdigest()[:16]


def cache_path(model: Optional[str] = None) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model or config.JUDGE_MODEL)
    return config.JUDGMENTS_DIR / f"linguistic_{slug}.jsonl"


def load_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["hash"]] = rec
    return cache


def _render(batch: list[DatingPair]) -> tuple[str, str]:
    system = (config.TEMPLATES_DIR / "linguistic_judge_system.txt").read_text(encoding="utf-8")
    user_tpl = (config.TEMPLATES_DIR / "linguistic_judge_user.txt").read_text(encoding="utf-8")
    items = "\n\n".join(f"id {i}\nA: {p.text_1}\nB: {p.text_2}" for i, p in enumerate(batch))
    return system, user_tpl.format(count=len(batch), items=items)


def _judge_batch(client, batch: list[DatingPair], model: str) -> tuple[dict[int, PairScore], object]:
    """One request. Returns {item id: score} and the raw completion (for usage)."""
    system, user = _render(batch)
    result, completion = client.chat.completions.create_with_completion(
        model=model,
        response_model=BatchScores,
        temperature=config.JUDGE_TEMPERATURE,
        max_retries=1,  # instructor re-asks once on a schema error; outer loop handles the rest
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        extra_body={"usage": {"include": True}},  # OpenRouter adds the request's cost to usage
    )
    return {s.id: s for s in result.scores if 0 <= s.id < len(batch)}, completion


def judge_pairs(
    pairs: list[DatingPair],
    client=None,
    model: Optional[str] = None,
    batch_size: int = BATCH_SIZE,
    concurrency: Optional[int] = None,
    max_attempts: Optional[int] = None,
    cache_file: Optional[Path] = None,
    log: Callable[[str], None] = print,
) -> JudgeRun:
    """Score every pair, reusing cached scores. Missing items are retried in later attempts."""
    model = model or config.JUDGE_MODEL
    concurrency = concurrency or config.LLM_CONCURRENCY
    max_attempts = max_attempts or config.LLM_MAX_ATTEMPTS
    cache_file = cache_file or cache_path(model)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    run = JudgeRun()
    cache = load_cache(cache_file)
    todo: dict[str, DatingPair] = {}
    for p in pairs:
        h = pair_hash(p)
        if h in cache:
            run.scores[h] = cache[h]
        else:
            todo.setdefault(h, p)
    run.from_cache = len(run.scores)
    if not todo:
        return run

    client = client or config.make_client()
    lock = threading.Lock()
    log(f"Judging {len(todo)} pairs with {model} ({run.from_cache} cached), batches of {batch_size}, {concurrency} at a time")

    def work(batch_items: list[tuple[str, DatingPair]]) -> None:
        batch = [p for _, p in batch_items]
        try:
            scored, completion = _judge_batch(client, batch, model)
        except Exception as e:  # network, rate limit, schema failure after re-ask
            with lock:
                run.requests += 1
                run.failed_batches += 1
            log(f"Judge batch failed ({type(e).__name__}: {str(e)[:200]})")
            return
        usage = getattr(completion, "usage", None)
        records = []
        for i, (h, p) in enumerate(batch_items):
            s = scored.get(i)
            if s is None:
                continue
            records.append({"hash": h, "model": model, "text_1": p.text_1, "text_2": p.text_2,
                            **s.model_dump(exclude={"id"})})
        with lock:
            run.requests += 1
            if usage is not None:
                run.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                run.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                run.cost_usd += float(getattr(usage, "cost", 0) or 0)
            with open(cache_file, "a", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
                    run.scores[rec["hash"]] = rec
                    run.judged_now += 1
                    todo.pop(rec["hash"], None)

    for attempt in range(1, max_attempts + 1):
        items = list(todo.items())
        if not items:
            break
        if attempt > 1:
            log(f"Retry attempt {attempt}: {len(items)} pairs still unscored")
            time.sleep(2 ** (attempt - 1))
        batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
        done = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for _ in as_completed([pool.submit(work, b) for b in batches]):
                done += 1
                if done % 25 == 0 or done == len(batches):
                    log(f"  judge progress: {done}/{len(batches)} batches")

    run.missing = list(todo)
    return run


def sample_pairs(pairs: list[DatingPair], n: int, seed: int = 0) -> list[DatingPair]:
    """A reproducible random sample, for a cheap trial run."""
    if n >= len(pairs):
        return list(pairs)
    return random.Random(seed).sample(pairs, n)


def summarize(records: list[dict]) -> dict:
    """Mean of each criterion (1–10) and the overall 0–100 Linguistic Quality score."""
    if not records:
        return {"judged": 0, "score": None}
    means = {c: sum(r[c] for r in records) / len(records) for c in CRITERIA}
    issues = [r["issue"] for r in records if r.get("issue")]
    return {
        "judged": len(records),
        "means": {c: round(v, 3) for c, v in means.items()},
        "score": round(sum(means.values()) / len(CRITERIA) * 10, 2),
        "pairs_with_issues": len(issues),
        "lowest": sorted(records, key=lambda r: sum(r[c] for c in CRITERIA))[:5],
    }
