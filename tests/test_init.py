import importlib
import logging

import config
import logging_setup


def test_config_reads_env(monkeypatch):
    monkeypatch.setenv("ITERATION", "7")
    monkeypatch.setenv("JUDGE_MODEL", "some/model")
    monkeypatch.setenv("DATA_DIR", "elsewhere/data")
    cfg = importlib.reload(config)
    try:
        assert cfg.ITERATION == 7
        assert cfg.JUDGE_MODEL == "some/model"
        assert cfg.DATA_DIR == cfg.PROJECT_ROOT / "elsewhere" / "data"
        assert cfg.TRAIN_FILE.name == "dating_pairs.jsonl"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_log_file_named_by_iteration(tmp_path):
    logger = logging_setup.get_logger(iteration=3, log_dir=tmp_path, console=False)
    logger.info("hello")
    for h in logger.handlers:
        h.flush()
    path = tmp_path / "main_3.log"
    assert path.exists()
    assert "hello" in path.read_text()


def test_get_logger_does_not_duplicate_handlers(tmp_path):
    a = logging_setup.get_logger(iteration=1, log_dir=tmp_path, console=False)
    b = logging_setup.get_logger(iteration=1, log_dir=tmp_path, console=False)
    assert a is b
    assert len([h for h in b.handlers if isinstance(h, logging.FileHandler)]) == 1


def test_switching_iteration_switches_file(tmp_path):
    logging_setup.get_logger(iteration=1, log_dir=tmp_path, console=False)
    logger = logging_setup.get_logger(iteration=2, log_dir=tmp_path, console=False)
    files = [h.baseFilename for h in logger.handlers if isinstance(h, logging.FileHandler)]
    assert files == [str((tmp_path / "main_2.log").resolve())]
