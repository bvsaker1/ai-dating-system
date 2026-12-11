"""
Load and validate the dataset files (checks 3a and 3b).

Each JSONL line is parsed and validated against DatingPair. Lines that fail are moved to
invalid_<file>.jsonl in the same folder (appended, so earlier quarantined lines are kept)
and the original file is rewritten without them, keeping the valid lines byte-for-byte.
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from models import DatasetMetadata, DatingPair

REQUIRED_FIELDS = tuple(DatingPair.model_fields)


@dataclass
class RowError:
    line_no: int
    raw: str
    message: str


@dataclass
class LoadResult:
    path: Path
    pairs: list[DatingPair] = field(default_factory=list)
    errors: list[RowError] = field(default_factory=list)
    complete_rows: int = 0  # rows (valid or not) that parse as JSON and have every field non-empty
    quarantine_path: Optional[Path] = None

    @property
    def total_rows(self) -> int:
        return len(self.pairs) + len(self.errors)


def _describe(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "<row>"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


def _is_complete(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    for name in REQUIRED_FIELDS:
        value = obj.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            return False
    return True


def quarantine_path_for(path: Path) -> Path:
    return path.with_name(f"invalid_{path.name}")


def _atomic_write(path: Path, lines: list[str]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_pairs(path: Path, quarantine: bool = True) -> LoadResult:
    """Validate every line of a pairs file. Blank lines are ignored."""
    path = Path(path)
    result = LoadResult(path=path)
    valid_lines: list[str] = []

    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.rstrip("\n").rstrip("\r")
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as e:
                result.errors.append(RowError(line_no, raw, f"invalid JSON: {e.msg} (col {e.colno})"))
                continue
            if _is_complete(obj):
                result.complete_rows += 1
            try:
                result.pairs.append(DatingPair.model_validate(obj))
                valid_lines.append(raw)
            except ValidationError as e:
                result.errors.append(RowError(line_no, raw, _describe(e)))

    if quarantine and result.errors:
        qpath = quarantine_path_for(path)
        with open(qpath, "a", encoding="utf-8") as q:
            q.writelines(err.raw + "\n" for err in result.errors)
        _atomic_write(path, valid_lines)
        result.quarantine_path = qpath

    return result


def load_metadata(path: Path) -> tuple[Optional[DatasetMetadata], Optional[str]]:
    """The parsed metadata file, or None and an error message."""
    try:
        with open(path, encoding="utf-8") as f:
            return DatasetMetadata.model_validate(json.load(f)), None
    except FileNotFoundError:
        return None, "file not found"
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e.msg} (line {e.lineno})"
    except ValidationError as e:
        return None, _describe(e)
