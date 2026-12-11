"""Encode passages and queries consistently and search a shared exact cosine index."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from rag_eval.config import EmbeddingSettings, RetrievalSettings

Matrix = NDArray[np.float32]


@dataclass(frozen=True)
class Encoded:
    """Pair a vector matrix with wall-clock encoder time in seconds."""

    vectors: Matrix
    seconds: float


class Encoder:
    """Apply one embedding configuration to both sides of the retrieval comparison."""

    def __init__(self, model: EmbeddingSettings, settings: RetrievalSettings) -> None:
        """Load the configured SentenceTransformer or the offline lexical smoke-test encoder."""
        self.model = model
        self.batch_size = settings.batch_size
        self.encoder = None
        if model.model != "builtin:hash":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "Install the 'embeddings' extra for Hugging Face models."
                ) from error
            self.encoder = SentenceTransformer(
                model.model,
                revision=model.revision,
                device=settings.device,
                trust_remote_code=False,
            )

    def encode(self, texts: Sequence[str], *, queries: bool = False) -> Encoded:
        """Encode a nonempty sequence as contiguous, L2-normalized float32 vectors.

        Keep query and passage prefixes separate for asymmetric models such as E5.
        Validate against zero or nonfinite vectors before any cosine search can run.
        The reported time covers encoding and normalization, excluding model load.
        """
        if not texts:
            raise ValueError("The encoder requires at least one nonempty input.")
        start = perf_counter()
        prefix = self.model.query_prefix if queries else self.model.passage_prefix
        inputs = [f"{prefix}{item}" for item in texts]
        if self.encoder is not None:
            values = self.encoder.encode(
                inputs, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False
            )
        else:
            values = hash_vectors(inputs)
        vectors = np.ascontiguousarray(values, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError(f"{self.model.name} produced zero or nonfinite embeddings.")
        vectors /= norms
        return Encoded(vectors, perf_counter() - start)


def hash_vectors(texts: Sequence[str]) -> Matrix:
    """Provide repeatable token-count vectors for offline functionality checks.

    Use a stable hash rather than Python's process-randomized string hash. These
    vectors measure lexical overlap and are only intended to exercise the workflow.
    """
    vectors = np.zeros((len(texts), 256), dtype=np.float32)
    for row, text in zip(vectors, texts, strict=True):
        tokens = re.findall(r"\w+", text.casefold()) or [text]
        for token in tokens:
            column = blake2b(token.encode(), digest_size=1).digest()[0]
            row[column] += 1
    return vectors


class ExactIndex:
    """Search normalized vectors by inner product, which is equivalent to cosine."""

    def __init__(self, vectors: Matrix, kind: str) -> None:
        """Construct FAISS IndexFlatIP or keep the same embeddings for NumPy search."""
        self.vectors = vectors
        self.index = None
        if kind == "faiss":
            try:
                import faiss
            except ImportError as error:
                raise RuntimeError(
                    "Install 'embeddings' or 'llm' for FAISS, or select NumPy."
                ) from error
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def search(self, query: Matrix, k: int) -> list[int]:
        """Return ordered row IDs without sentinel IDs when K exceeds the corpus size."""
        k = min(k, len(self.vectors))
        if self.index is not None:
            _, indices = self.index.search(query.reshape(1, -1), k)
            return indices[0].tolist()
        scores = self.vectors @ query.reshape(-1)
        # Stable ranking makes NumPy ties reproducible with the same corpus order.
        return np.argsort(-scores, kind="stable")[:k].tolist()
