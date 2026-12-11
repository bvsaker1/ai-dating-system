"""
Pydantic models for the dataset files (Exploration phase, step 1).

    DatingPair       one line of dating_pairs.jsonl / eval_pairs.jsonl
    DatasetMetadata  dating_pairs_metadata.json / eval_pairs_metadata.json

Train and eval share both formats. Label meaning follows the dataset itself:
1 = compatible, 0 = incompatible.
"""

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, NonNegativeInt, StringConstraints

Category = Literal[
    "lifestyle",
    "interests",
    "values",
    "dealbreakers",
    "realistic_example",
    "interests_and_values",
    "interests_and_lifestyle",
    "lifestyle_and_values",
    "lifestyle_and_interests",
    "values_and_interests",
    "values_and_lifestyle",
    "dealbreakers_and_interests",
]

PairType = Literal[
    "compatible",
    "incompatible",
    "dealbreaker",
    "complex_compatible",
    "complex_incompatible",
    "llm_judged_compatible",
    "llm_judged_incompatible",
    "curated_realistic",
    "subtle_mismatch",
]

CATEGORIES: tuple[str, ...] = get_args(Category)
PAIR_TYPES: tuple[str, ...] = get_args(PairType)
BASE_CATEGORIES: tuple[str, ...] = ("lifestyle", "interests", "values", "dealbreakers", "realistic_example")
COMPOUND_CATEGORIES: tuple[str, ...] = tuple(c for c in CATEGORIES if c not in BASE_CATEGORIES)

COMPATIBLE = 1
INCOMPATIBLE = 0

# A statement: gender prefix, then at least one non-space character.
Statement = Annotated[str, StringConstraints(pattern=r"^(boy|girl): \S")]
NonEmpty = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class DatingPair(BaseModel):
    """One dating pair. Strict: no type coercion ("1" is not a label) and no extra fields."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text_1: Statement
    text_2: Statement
    label: Literal[0, 1]
    category: Category
    subcategory: NonEmpty
    pair_type: PairType

    @property
    def first_gender(self) -> str:
        return self.text_1.split(":", 1)[0]

    @staticmethod
    def body(text: str) -> str:
        """A statement without its 'boy: ' / 'girl: ' prefix."""
        return text.split(":", 1)[1].strip()


class DatasetMetadata(BaseModel):
    """Summary counts shipped alongside each pairs file."""

    model_config = ConfigDict(extra="forbid", strict=True)

    total_pairs: NonNegativeInt
    compatible_pairs: NonNegativeInt
    incompatible_pairs: NonNegativeInt
    dealbreaker_pairs: NonNegativeInt
    complex_pairs: NonNegativeInt
    llm_judged_pairs: NonNegativeInt
    realistic_pairs: NonNegativeInt
    subtle_mismatch_pairs: NonNegativeInt
    categories_used: list[Category]
