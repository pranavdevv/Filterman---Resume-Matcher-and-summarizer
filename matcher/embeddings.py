"""Load and cache NLP and sentence-embedding models with TF-IDF fallback.

Why: Loading spaCy and SentenceTransformer once keeps analysis fast, and falling
back to TF-IDF guarantees the app remains usable if model download fails.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from spacy.language import Language

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SPACY_MODEL_NAME = "en_core_web_sm"


@lru_cache(maxsize=1)
def load_spacy_model(model_name: str = SPACY_MODEL_NAME) -> Language:
    """Load the spaCy English pipeline once per process."""
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' is not installed. Run: python -m spacy download {model_name}"
        ) from exc


@lru_cache(maxsize=1)
def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
) -> tuple[Any | None, str | None]:
    """Load SentenceTransformer; return (None, warning_message) if unavailable."""
    try:
        from sentence_transformers import SentenceTransformer

        # Try local cache first to avoid Hub network calls when already downloaded.
        try:
            model = SentenceTransformer(model_name, local_files_only=True)
            return model, None
        except Exception:  # noqa: BLE001 - fall back to downloading from HuggingFace Hub.
            model = SentenceTransformer(model_name)
            return model, None
    except Exception as exc:  # noqa: BLE001 - broad catch ensures graceful fallback.
        return None, (
            f"Could not load sentence-transformers '{model_name}' ({exc}). "
            "Falling back to TF-IDF cosine similarity."
        )


def encode_sentences(sentences: list[str], model: Any | None) -> np.ndarray:
    """Encode a list of sentences into L2-normalized dense or TF-IDF vectors."""
    if not sentences:
        return np.zeros((0, 1), dtype=np.float32)

    if model is not None:
        embeddings = model.encode(
            sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(sentences).toarray().astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def compute_similarity_matrix(
    sentences_a: list[str],
    sentences_b: list[str],
    model: Any | None,
) -> np.ndarray:
    """Compute pairwise cosine similarity matrix of shape (len(a), len(b))."""
    if not sentences_a or not sentences_b:
        return np.zeros((len(sentences_a), len(sentences_b)), dtype=np.float32)

    if model is not None:
        emb_a = encode_sentences(sentences_a, model)
        emb_b = encode_sentences(sentences_b, model)
        return np.matmul(emb_a, emb_b.T)

    # In TF-IDF fallback mode, fit a shared vocabulary across both sentence lists.
    combined = sentences_a + sentences_b
    emb_all = encode_sentences(combined, None)
    emb_a = emb_all[: len(sentences_a)]
    emb_b = emb_all[len(sentences_a) :]
    return np.matmul(emb_a, emb_b.T)
