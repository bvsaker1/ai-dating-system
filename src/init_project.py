"""
Project initialization: create logs/main_<ITERATION>.log and record the run settings.

    python src/init_project.py
"""

import config
from logging_setup import get_logger, log_path


def main() -> None:
    logger = get_logger()
    logger.info("PROJECT INITIALIZATION iteration=%d", config.ITERATION)
    logger.info("EMBEDDING_MODEL=%s", config.EMBEDDING_MODEL)
    logger.info("JUDGE_MODEL=%s", config.JUDGE_MODEL)
    logger.info("DATA_DIR=%s", config.DATA_DIR.relative_to(config.PROJECT_ROOT))
    logger.info("OPENROUTER_API_KEY %s", "set" if config.OPENROUTER_API_KEY else "MISSING")
    missing = [p.name for p in (config.TRAIN_FILE, config.EVAL_FILE, config.TRAIN_METADATA_FILE, config.EVAL_METADATA_FILE) if not p.exists()]
    if missing:
        logger.error("Missing data files in DATA_DIR: %s", ", ".join(missing))
    else:
        logger.info("Data files found: train, eval and both metadata files")
    print(f"Log: {log_path().relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
