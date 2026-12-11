import json

import pytest
from pydantic import ValidationError

from conftest import write_jsonl
from loader import load_metadata, load_pairs, quarantine_path_for
from models import DatasetMetadata, DatingPair

GOOD = {"text_1": "boy: I love hiking", "text_2": "girl: I hate hiking", "label": 0,
        "category": "lifestyle", "subcategory": "active", "pair_type": "incompatible"}


def test_valid_pair():
    p = DatingPair.model_validate(GOOD)
    assert p.first_gender == "boy"
    assert DatingPair.body(p.text_2) == "I hate hiking"


@pytest.mark.parametrize("change", [
    {"text_1": "man: I love hiking"},          # bad gender prefix
    {"text_2": "girl:"},                        # empty statement
    {"label": 2},                               # out of range
    {"label": "1"},                             # strict: no string-to-int coercion
    {"category": "hobbies"},                    # unknown category
    {"pair_type": "maybe"},                     # unknown pair type
    {"subcategory": "  "},                      # blank
    {"extra": "field"},                         # extra fields forbidden
])
def test_invalid_pairs(change):
    with pytest.raises(ValidationError):
        DatingPair.model_validate({**GOOD, **change})


def test_missing_field():
    row = dict(GOOD)
    del row["subcategory"]
    with pytest.raises(ValidationError):
        DatingPair.model_validate(row)


def test_metadata_model():
    meta = {"total_pairs": 1, "compatible_pairs": 0, "incompatible_pairs": 1, "dealbreaker_pairs": 0,
            "complex_pairs": 0, "llm_judged_pairs": 0, "realistic_pairs": 0, "subtle_mismatch_pairs": 0,
            "categories_used": ["lifestyle"]}
    assert DatasetMetadata.model_validate(meta).total_pairs == 1
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate({**meta, "categories_used": ["nope"]})
    with pytest.raises(ValidationError):
        DatasetMetadata.model_validate({**meta, "total_pairs": -1})


def test_loader_quarantines_bad_lines(tmp_path):
    path = tmp_path / "pairs.jsonl"
    bad_json = '{"text_1": "boy: oops"'
    bad_model = json.dumps({**GOOD, "label": 5})
    write_jsonl(path, [GOOD, bad_json, "", bad_model, {**GOOD, "label": 1, "pair_type": "compatible"}])

    res = load_pairs(path)

    assert len(res.pairs) == 2
    assert [e.line_no for e in res.errors] == [2, 4]
    assert "invalid JSON" in res.errors[0].message
    assert "label" in res.errors[1].message
    assert res.complete_rows == 3  # the bad-label row still has every field
    # the bad lines moved out; the good lines stay, unchanged
    assert quarantine_path_for(path).read_text().splitlines() == [bad_json, bad_model]
    remaining = path.read_text().splitlines()
    assert len(remaining) == 2 and all(json.loads(line)["label"] in (0, 1) for line in remaining)


def test_loader_appends_to_existing_quarantine(tmp_path):
    path = tmp_path / "pairs.jsonl"
    quarantine_path_for(path).write_text("earlier bad line\n")
    write_jsonl(path, [GOOD, "not json"])
    load_pairs(path)
    assert quarantine_path_for(path).read_text().splitlines() == ["earlier bad line", "not json"]


def test_loader_leaves_clean_file_alone(tmp_path):
    path = tmp_path / "pairs.jsonl"
    write_jsonl(path, [GOOD])
    before = path.read_bytes()
    res = load_pairs(path)
    assert not res.errors and res.quarantine_path is None
    assert path.read_bytes() == before
    assert not quarantine_path_for(path).exists()


def test_no_quarantine_mode(tmp_path):
    path = tmp_path / "pairs.jsonl"
    write_jsonl(path, [GOOD, "not json"])
    res = load_pairs(path, quarantine=False)
    assert len(res.errors) == 1
    assert len(path.read_text().splitlines()) == 2
    assert not quarantine_path_for(path).exists()


def test_load_metadata_errors(tmp_path):
    assert load_metadata(tmp_path / "missing.json") == (None, "file not found")
    (tmp_path / "bad.json").write_text("{")
    meta, err = load_metadata(tmp_path / "bad.json")
    assert meta is None and "invalid JSON" in err
