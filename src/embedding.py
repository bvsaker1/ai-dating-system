"""
Sentence-transformer loading, encoding and pair similarities.

Every distinct statement is encoded once (many pairs share statements), with normalised
embeddings, so a pair's cosine similarity is simply the dot product of its two vectors.
The same functions serve the baseline (pre-trained model) and later the fine-tuned model.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from models import DatingPair

ENCODE_BATCH_SIZE = 64


@dataclass
class EncodedPairs:
    """Embeddings for a set of pairs: one row per distinct statement, plus each pair's two row numbers."""

    texts: list[str]
    embeddings: np.ndarray  # (n_texts, dim), unit length
    idx_1: np.ndarray       # row of each pair's text_1
    idx_2: np.ndarray       # row of each pair's text_2

    @property
    def similarities(self) -> np.ndarray:
        """Cosine similarity of every pair."""
        return np.einsum("ij,ij->i", self.embeddings[self.idx_1], self.embeddings[self.idx_2]).astype(np.float64)


def load_model(name: str, device: Optional[str] = None):
    """A SentenceTransformer, by Hugging Face id or local folder. Uses the Mac GPU (MPS) when available."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


def describe_model(model, name: str) -> dict:
    """Name, exact revision (when known), device and embedding size, for reproducibility."""
    info = {"name": name, "revision": None, "device": None, "dimension": None}
    try:
        info["device"] = str(model.device)
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        info["dimension"] = int(get_dim())
        info["revision"] = getattr(model[0].auto_model.config, "_commit_hash", None)
    except Exception:  # fakes in tests, or a model without these attributes
        pass
    return info


def encode_texts(model, texts: Sequence[str], batch_size: int = ENCODE_BATCH_SIZE, show_progress: bool = False) -> np.ndarray:
    emb = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=show_progress)
    return np.asarray(emb, dtype=np.float32)


def encode_pairs(model, pairs: Sequence[DatingPair], **kwargs) -> EncodedPairs:
    """Encode the distinct statements of `pairs` once and index each pair into them."""
    index: dict[str, int] = {}
    for p in pairs:
        for t in (p.text_1, p.text_2):
            index.setdefault(t, len(index))
    texts = list(index)
    return EncodedPairs(
        texts=texts,
        embeddings=encode_texts(model, texts, **kwargs),
        idx_1=np.array([index[p.text_1] for p in pairs], dtype=np.int64),
        idx_2=np.array([index[p.text_2] for p in pairs], dtype=np.int64),
    )


def save_embeddings(path: Path, splits: dict[str, EncodedPairs]) -> None:
    """One .npz holding each split's texts, embeddings and pair indices (for UMAP later)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, enc in splits.items():
        arrays[f"{name}_texts"] = np.array(enc.texts, dtype=object)
        arrays[f"{name}_embeddings"] = enc.embeddings
        arrays[f"{name}_idx_1"] = enc.idx_1
        arrays[f"{name}_idx_2"] = enc.idx_2
    np.savez_compressed(path, **arrays)


def load_embeddings(path: Path) -> dict[str, EncodedPairs]:
    data = np.load(path, allow_pickle=True)
    names = sorted(k.removesuffix("_embeddings") for k in data.files if k.endswith("_embeddings"))
    return {
        n: EncodedPairs(
            texts=list(data[f"{n}_texts"]), embeddings=data[f"{n}_embeddings"],
            idx_1=data[f"{n}_idx_1"], idx_2=data[f"{n}_idx_2"])
        for n in names
    }
