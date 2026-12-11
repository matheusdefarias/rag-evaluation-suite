"""Typed benchmark settings loaded from a portable, versionable TOML file."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataSettings:
    """Identify corpus and case files and govern text extraction and chunk boundaries."""

    corpus: Path
    queries: Path | None = None
    cache_dir: Path | None = None
    chunk_words: int = 150
    overlap_words: int = 30
    csv_max_rows: int = 0
    ocr_languages: list[str] = field(default_factory=list)
    ocr_dpi: int = 200
    ocr_gpu: bool = False


@dataclass(frozen=True)
class EmbeddingSettings:
    """Describe a model and the distinct inputs it expects for queries and passages."""

    name: str
    model: str
    query_prefix: str = ""
    passage_prefix: str = ""
    revision: str | None = None


@dataclass(frozen=True)
class RetrievalSettings:
    """Set the exact search implementation and the shared budget of retrieved chunks."""

    top_k: int = 5
    exact_index: str = "faiss"
    batch_size: int = 32
    query_batch_size: int = 1
    device: str | None = None


@dataclass(frozen=True)
class LLMSettings:
    """Control Ollama generation, optional judging, and how much evidence is disclosed."""

    models: list[str] = field(default_factory=list)
    embedding: str = ""
    base_url: str = "http://127.0.0.1:11434"
    judge: str = ""
    language: str = "the same language as the question"
    temperature: float = 0.0
    max_tokens: int = 512
    num_ctx: int = 8192
    max_context_chars: int = 8_000
    timeout_s: float = 180
    seed: int = 42
    save_context: bool = False


@dataclass(frozen=True)
class VectorSettings:
    """Specify one encoder, a query workload, and timing controls for all vector backends."""

    embedding: str = ""
    workload: str = "queries"
    holdout_fraction: float = 0.2
    query_limit: int = 0
    workers: int = 1
    warmup: int = 2
    repetitions: int = 1
    seed: int = 42
    batch_size: int = 256


@dataclass(frozen=True)
class BackendSettings:
    """Describe an isolated vector backend and optional values passed to its own client."""

    kind: str
    name: str
    url: str = ""
    token_env: str = ""
    ca_certs: str = ""
    index: str = ""
    build_params: dict[str, Any] = field(default_factory=dict)
    search_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Settings:
    """Bundle validated settings; shared fields apply identically across all suites."""

    data: DataSettings
    retrieval: RetrievalSettings
    llm: LLMSettings
    vector_db: VectorSettings
    embedding_models: list[EmbeddingSettings]
    backends: list[BackendSettings]
    output: Path

    def model(self, name: str) -> EmbeddingSettings:
        """Resolve a configured model alias, using the first model when left unspecified."""
        if not name:
            return self.embedding_models[0]
        for item in self.embedding_models:
            if item.name == name:
                return item
        raise ValueError(f"Unknown embedding model alias: {name!r}")


def load_settings(path: Path) -> Settings:
    """Read TOML and resolve relative paths from the directory containing that file.

    Fail on unknown keys and invalid ranges so a spelling mistake cannot silently alter
    an experiment. Authentication secrets are read separately at backend creation time.
    """
    path = path.resolve()
    with path.open("rb") as file:
        raw = tomllib.load(file)

    allowed = {"data", "retrieval", "llm", "vector_db", "embedding_models", "backends", "output"}
    if unknown := raw.keys() - allowed:
        raise ValueError(f"Unknown top-level configuration keys: {', '.join(sorted(unknown))}")
    folder = path.parent
    data = DataSettings(**raw.get("data", {}))
    data = DataSettings(
        **{
            **vars(data),
            "corpus": folder / data.corpus,
            "queries": folder / data.queries if data.queries else None,
            "cache_dir": folder / data.cache_dir if data.cache_dir else None,
        }
    )
    backends = []
    for value in raw.get("backends", []):
        backend = BackendSettings(**value)
        if backend.ca_certs:
            backend = BackendSettings(**{**value, "ca_certs": str(folder / backend.ca_certs)})
        backends.append(backend)
    models = []
    for spec in raw.get("embedding_models", []):
        model = EmbeddingSettings(**spec)
        # Only an explicit relative path should be resolved as a local model, since
        # identifiers such as BAAI/bge-m3 also contain a path separator.
        if model.model.startswith(("./", "../", ".\\", "..\\")):
            model = replace(model, model=str((folder / model.model).resolve()))
        models.append(model)
    settings = Settings(
        data=data,
        retrieval=RetrievalSettings(**raw.get("retrieval", {})),
        llm=LLMSettings(**raw.get("llm", {})),
        vector_db=VectorSettings(**raw.get("vector_db", {})),
        embedding_models=models,
        backends=backends,
        output=folder / raw.get("output", "artifacts"),
    )
    validate(settings)
    return settings


def validate(settings: Settings) -> None:
    """Reject settings that would cause inconsistent labels, invalid queries, or empty runs."""
    data, retrieval, llm, vector = (
        settings.data,
        settings.retrieval,
        settings.llm,
        settings.vector_db,
    )
    if not 0 <= data.overlap_words < data.chunk_words:
        raise ValueError("Require 0 <= data.overlap_words < data.chunk_words.")
    if data.csv_max_rows < 0 or data.ocr_dpi < 1:
        raise ValueError("CSV row limit must be nonnegative and OCR DPI must be positive.")
    if retrieval.exact_index not in {"faiss", "numpy"}:
        raise ValueError("retrieval.exact_index must be 'faiss' or 'numpy'.")
    if (
        min(
            retrieval.top_k,
            retrieval.batch_size,
            retrieval.query_batch_size,
            vector.workers,
            vector.batch_size,
            vector.repetitions,
            llm.max_tokens,
            llm.max_context_chars,
            llm.timeout_s,
        )
        <= 0
    ):
        raise ValueError("Sizes, timeouts, worker counts, and repetitions must be positive.")
    if not 0 < vector.holdout_fraction < 1 or min(vector.warmup, vector.query_limit) < 0:
        raise ValueError("Invalid holdout fraction, warmup count, or query limit.")
    if vector.workload not in {"queries", "holdout"}:
        raise ValueError("vector_db.workload must be 'queries' or 'holdout'.")
    if llm.temperature < 0 or llm.num_ctx <= llm.max_tokens:
        raise ValueError("LLM temperature must be nonnegative and num_ctx must exceed max_tokens.")
    if not settings.embedding_models:
        raise ValueError("Configure at least one [[embedding_models]] entry.")
    for items in (settings.embedding_models, settings.backends):
        names = [item.name for item in items]
        if len(names) != len(set(names)) or any(
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name) for name in names
        ):
            raise ValueError("Model aliases and backend names must be unique and filesystem-safe.")
    for backend in settings.backends:
        if backend.kind not in {"qdrant", "milvus", "elasticsearch"}:
            raise ValueError(f"Unsupported backend: {backend.kind}")
        if backend.name == "exact-baseline":
            raise ValueError("'exact-baseline' is reserved for the shared baseline.")
    settings.model(llm.embedding)
    settings.model(vector.embedding)
