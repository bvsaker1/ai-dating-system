"""
The run log: logs/main_<ITERATION>.log.

Every phase writes timestamped lines to the same file (and echoes them to the console),
so one iteration's whole story is in one place. Call get_logger() from any module.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import config

LOGGER_NAME = "main"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def log_path(iteration: Optional[int] = None, log_dir: Optional[Path] = None) -> Path:
    """Where the run log for an iteration lives."""
    iteration = config.ITERATION if iteration is None else iteration
    log_dir = config.LOG_DIR if log_dir is None else Path(log_dir)
    return log_dir / f"main_{iteration}.log"


def get_logger(iteration: Optional[int] = None, log_dir: Optional[Path] = None, console: bool = True) -> logging.Logger:
    """The shared run logger, appending to logs/main_<iteration>.log.

    Calling it again with the same arguments returns the same logger without adding
    duplicate handlers; calling it with a different iteration or folder switches the file.
    """
    path = log_path(iteration, log_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    current = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    if current and Path(current[0].baseFilename) == path.resolve():
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, _DATE_FORMAT)
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger
