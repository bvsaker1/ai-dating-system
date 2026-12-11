import pytest

import quality_checks as qc
from conftest import make_pair
from models import DatasetMetadata


def balanced(n=20, **kw):
    """n pairs, alternating label and first speaker, all distinct."""
    out = []
    for i in range(n):
        first, second = ("boy", "girl") if i % 2 else ("girl", "boy")
        out.append(make_pair(f"{first}: I love item {i}", f"{second}: I enjoy thing {i}", label=i % 2,
                             pair_type="compatible" if i % 2 else "incompatible", **kw))
    return out


def test_label_balance():
    assert qc.check_label_balance(balanced(), "t").passed
    skewed = [make_pair(text_1=f"boy: I love {i}") for i in range(10)]
    c = qc.check_label_balance(skewed, "t")
    assert not c.passed and c.value == 1.0


def test_duplicates_count_either_order():
    pairs = balanced(200)
    pairs.append(make_pair(pairs[0].text_2, pairs[0].text_1))  # same couple, swapped
    stats = qc.duplicate_stats(pairs)
    assert stats["exact"] == 0 and stats["any_order"] == 1
    assert qc.check_duplicates(pairs, "t").passed  # 1/201 < 1%
    many = balanced(10) + balanced(10)
    assert not qc.check_duplicates(many, "t").passed


def test_vocabulary_with_item_list():
    pairs = [make_pair("boy: I love rock climbing", "girl: I hate jazz")]
    stats = qc.vocabulary_stats(pairs, {"rock climbing", "jazz", "pottery", "rock"})
    assert stats["preference_items"] == 3  # 'rock' matches inside 'rock climbing' as a whole word
    c = qc.check_vocabulary(pairs, {"jazz"})
    assert c.value == 1 and not c.passed


def test_vocabulary_fallback_counts_content_words():
    pairs = [make_pair("boy: I love the jazz", "girl: I love pottery")]
    assert qc.vocabulary_stats(pairs, None)["preference_items"] == 3  # love, jazz, pottery


def test_load_preference_items_parses_without_executing(tmp_path):
    gen = tmp_path / "gen.py"
    gen.write_text(
        "raise SystemExit('must not run')\n"
        "class G:\n    def __init__(self):\n"
        "        self.categories = {'lifestyle': {'active': ['Hiking', 'yoga']}, 'values': {'v': ['honesty']}}\n"
    )
    assert qc.load_preference_items(gen) == {"hiking", "yoga", "honesty"}


def test_category_coverage():
    pairs = []
    for cat in ("lifestyle", "interests", "values", "dealbreakers"):
        pairs += [make_pair(text_1=f"boy: {cat} {i}", category=cat) for i in range(30)]
    eval_check = qc.check_category_coverage(pairs, "eval", is_train=False)
    assert eval_check.passed
    train_check = qc.check_category_coverage(pairs, "train", is_train=True)
    assert not train_check.passed  # no realistic_example in train
    assert any("realistic_example" in p for p in train_check.details["problems"])

    pairs.append(make_pair(text_1="boy: real", category="realistic_example"))
    assert qc.check_category_coverage(pairs, "train", is_train=True).passed

    thin = pairs + [make_pair(text_1=f"boy: extra {i}", category="lifestyle") for i in range(400)]
    c = qc.check_category_coverage(thin, "eval", is_train=False)
    assert not c.passed and "interests below 10%" in c.details["problems"]


def test_overlap_detects_swapped_pairs():
    train = balanced(10)
    eval_ = [make_pair("girl: new", "boy: pair"), make_pair(train[3].text_2, train[3].text_1)]
    c = qc.check_overlap(train, eval_)
    assert not c.passed
    assert c.details == {**c.details, "exact_order": 0, "swapped_order": 1}
    assert qc.check_overlap(train, eval_[:1]).passed


def test_gender_order():
    assert qc.check_gender_order(balanced(), "t").passed
    boys = [make_pair(text_1=f"boy: {i}") for i in range(10)]
    assert not qc.check_gender_order(boys, "t").passed


def test_cramers_v_bounds():
    assert qc.cramers_v(["a", "b"] * 50, [0, 1] * 50) == pytest.approx(1.0)
    assert qc.cramers_v(["a", "a", "b", "b"] * 25, [0, 1, 0, 1] * 25) == pytest.approx(0.0)
    assert qc.cramers_v(["a"] * 10, [0, 1] * 5) == 0.0


def test_bias_stats_unbiased_data():
    s = qc.bias_stats(balanced(40))
    assert s["gender_cramers_v"] == pytest.approx(1.0)  # in this fixture gender order IS the label
    assert abs(s["length_point_biserial_r"]) < 0.5


def test_bias_category_test_ignores_dealbreakers():
    pairs = [make_pair(text_1=f"boy: a {i}", label=i % 2) for i in range(20)]
    pairs += [make_pair(text_1=f"boy: d {i}", label=0, category="dealbreakers", pair_type="dealbreaker") for i in range(20)]
    assert qc.bias_stats(pairs)["category_cramers_v"] == 0.0


def test_realistic_examples():
    rows = [make_pair(text_1=f"boy: r{i}", label=i % 2, category="realistic_example", pair_type="curated_realistic")
            for i in range(2)]
    assert qc.check_realistic_examples(rows + balanced()).passed
    assert not qc.check_realistic_examples(rows[:1]).passed  # only one label
    assert not qc.check_realistic_examples(balanced()).passed


def test_pair_type_consistency():
    pairs = [make_pair(label=0, pair_type="compatible"), make_pair(text_1="boy: x", label=0, pair_type="subtle_mismatch")]
    c = qc.check_pair_type_consistency(pairs, "t")
    assert c.value == 1 and c.details["checked"] == 1 and not c.passed


def test_metadata_mismatches():
    pairs = balanced(4)
    meta = DatasetMetadata(total_pairs=4, compatible_pairs=2, incompatible_pairs=2, dealbreaker_pairs=0,
                           complex_pairs=0, llm_judged_pairs=0, realistic_pairs=0, subtle_mismatch_pairs=0,
                           categories_used=["lifestyle"])
    assert qc.metadata_mismatches(meta, pairs) == {}
    wrong = meta.model_copy(update={"total_pairs": 5, "categories_used": ["values"]})
    assert set(qc.metadata_mismatches(wrong, pairs)) == {"total_pairs", "categories_used"}
    assert not qc.check_metadata(None, "boom", pairs, "m").passed
