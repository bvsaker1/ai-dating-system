"""
Shared configuration for the dating-compatibility pipeline.

Every module imports its settings from here, so .env is read in exactly one place.
Relative paths in .env are resolved against the project root, so scripts behave the
same whichever directory they are run from.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def _path(value: str) -> Path:
    """An absolute path; relative values are taken from the project root."""
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ── Run ───────────────────────────────────────────────────────────────────────

ITERATION: int = int(os.getenv("ITERATION", "0"))

# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_DIR: Path = _path(os.getenv("DATA_DIR", "data/dating-compatibility-pairs"))
LOG_DIR: Path = _path(os.getenv("LOG_DIR", "logs"))
REPORTS_DIR: Path = PROJECT_ROOT / "reports"  # committed: metrics and quality reports are deliverables
JUDGMENTS_DIR: Path = PROJECT_ROOT / "data" / "judgments"
EMBEDDINGS_DIR: Path = PROJECT_ROOT / "data" / "embeddings"
MODELS_DIR: Path = _path(os.getenv("MODELS_DIR", "models"))  # fine-tuned models (gitignored)
CHARTS_DIR: Path = REPORTS_DIR / "charts"
ITERATION_LOG: Path = LOG_DIR / "iteration_log.md"
TEMPLATES_DIR: Path = PROJECT_ROOT / "templates"
README_PATH: Path = PROJECT_ROOT / "README.md"

TRAIN_FILE: Path = DATA_DIR / "dating_pairs.jsonl"
TRAIN_METADATA_FILE: Path = DATA_DIR / "dating_pairs_metadata.json"
EVAL_FILE: Path = DATA_DIR / "eval_pairs.jsonl"
EVAL_METADATA_FILE: Path = DATA_DIR / "eval_pairs_metadata.json"

# ── Models ────────────────────────────────────────────────────────────────────

# BASE_MODEL is the pre-trained starting point that every fine-tuning iteration starts from.
# EMBEDDING_MODEL is what baseline.py scores (it must equal BASE_MODEL) and evaluate.py's default.
BASE_MODEL: str = os.getenv("BASE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", BASE_MODEL)
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))
SEED: int = int(os.getenv("SEED", "42"))
BASELINE_ITERATION = 1

# ── Fine-tuning (iteration 2+) ────────────────────────────────────────────────

EPOCHS: int = int(os.getenv("EPOCHS", "4"))
BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "16"))
LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "2e-5"))
WARMUP_RATIO: float = float(os.getenv("WARMUP_RATIO", "0"))

# Targets from INSTRUCTIONS.md: (direction, value); "min" = at least, "max" = at most
TARGETS: dict[str, tuple[str, float]] = {
    "margin": ("min", 0.05),
    "effect_size": ("min", 0.50),
    "false_positive_rate": ("max", 0.35),
    "cluster_purity": ("min", 0.65),
}
LOSS_FLAT_TOLERANCE = 0.01  # an epoch's mean loss must fall at least 1% below the previous epoch's
OVERFIT_AUC_GAP = 0.05      # train AUC this far above eval AUC is flagged as possible overfitting

# ── LLM judge (OpenRouter) ────────────────────────────────────────────────────

OPENROUTER_API_KEY: Optional[str] = os.getenv("OPENROUTER_API_KEY") or None
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "deepseek/deepseek-v4-flash")
JUDGE_TEMPERATURE: float = float(os.getenv("JUDGE_TEMPERATURE", "0"))
LLM_CONCURRENCY: int = int(os.getenv("LLM_CONCURRENCY", "8"))
LLM_MAX_ATTEMPTS: int = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
LLM_REQUEST_TIMEOUT_SECONDS: float = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "120"))


def make_openai_client():
    """A plain OpenAI SDK client pointed at OpenRouter."""
    from openai import OpenAI

    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your environment or .env file.")
    return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL, timeout=LLM_REQUEST_TIMEOUT_SECONDS)


def make_client():
    """An instructor client over OpenRouter that returns validated Pydantic objects.
    Tools mode: the provider's function calling builds the JSON (the same setup that
    worked for mini-project4's judge)."""
    import instructor

    return instructor.from_openai(make_openai_client(), mode=instructor.Mode.TOOLS)
