"""Provide one command, one input convention, and one self-describing artifact format."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version
from uuid import uuid4

from rag_eval import __version__
from rag_eval.benchmarks import (
    Row,
    Workspace,
    evaluate_embeddings,
    evaluate_llms,
    evaluate_vector_databases,
)
from rag_eval.config import load_settings
from rag_eval.corpus import CorpusReader, load_cases

LOGGER = logging.getLogger(__name__)
RUNNERS = {
    "embeddings": evaluate_embeddings,
    "vector-db": evaluate_vector_databases,
    "llm": evaluate_llms,
}


def write_json(path: Path, payload: object) -> None:
    """Write UTF-8 JSON with stable indentation and readable non-ASCII text."""
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )


def write_csv(path: Path, rows: list[Row]) -> None:
    """Export the union of row fields, serializing ordered list cells as JSON arrays.

    A UTF-8 BOM keeps accents legible in common Windows spreadsheet viewers. Missing
    metrics are blank cells instead of zeroes. Field order follows first occurrence.
    """
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, list | dict)
                    else value
                    for key, value in row.items()
                }
            )


def write_results(directory: Path, mode: str, details: list[Row], summary: list[Row]) -> None:
    """Persist per-case observations and aggregated results together for each completed suite."""
    target = directory / mode
    target.mkdir()
    write_csv(target / "details.csv", details)
    write_csv(target / "summary.csv", summary)
    write_json(target / "summary.json", summary)


def inputs_digest(values: object) -> str:
    """Fingerprint normalized corpus chunks or evaluation cases without storing their contents."""
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def dependency_versions() -> dict[str, str]:
    """Record installed benchmark dependencies without importing optional GPU or network clients."""
    packages = (
        "numpy",
        "torch",
        "sentence-transformers",
        "transformers",
        "faiss-cpu",
        "pdfplumber",
        "easyocr",
        "qdrant-client",
        "pymilvus",
        "elasticsearch",
        "sacrebleu",
        "rouge-score",
    )
    installed = {}
    for name in packages:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            continue
    return installed


def run(mode: str, config: Path, output_override: Path | None) -> Path:
    """Load data once and run requested suites, preserving completed suites after a later failure."""
    settings = load_settings(config)
    modes = list(RUNNERS) if mode == "all" else [mode]
    requires_cases = (
        "llm" in modes
        or "embeddings" in modes
        or ("vector-db" in modes and settings.vector_db.workload == "queries")
    )
    if requires_cases and settings.data.queries is None:
        raise ValueError("Set data.queries to a case file for the selected evaluation.")
    if "llm" in modes and not settings.llm.models:
        raise ValueError("Set llm.models to one or more installed Ollama model tags.")
    if len(settings.llm.models) != len(set(settings.llm.models)) or any(
        not isinstance(tag, str) or not tag.strip() for tag in settings.llm.models
    ):
        raise ValueError("llm.models must contain unique, nonempty Ollama model tags.")

    root = (output_override or settings.output).resolve()
    if root.is_relative_to(settings.data.corpus.resolve()):
        raise ValueError("Keep the output directory outside the corpus so reports are not indexed.")
    chunks = CorpusReader(settings.data).load()
    cases = (
        load_cases(settings.data.queries, chunks)
        if requires_cases and settings.data.queries
        else []
    )
    started = datetime.now(UTC)
    directory = root / f"run-{started:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    reuse = (
        {
            settings.model(settings.llm.embedding).name,
            settings.model(settings.vector_db.embedding).name,
        }
        if mode == "all"
        else set()
    )
    workspace = Workspace(settings, chunks, cases, reuse)
    LOGGER.info("Loaded %d chunks and %d cases. Run: %s", len(chunks), len(cases), directory)
    manifest = {
        "version": __version__,
        "python": python_version(),
        "dependencies": dependency_versions(),
        "started_utc": started.isoformat(),
        "modes": modes,
        "config_file": str(config.resolve()),
        "settings": asdict(settings),
        "corpus": {
            "chunks": len(chunks),
            "documents": len({chunk.source for chunk in chunks}),
            "sha256": inputs_digest([asdict(chunk) for chunk in chunks]),
        },
        "cases": {"count": len(cases), "sha256": inputs_digest([asdict(case) for case in cases])},
        "completed": [],
        "status": "running",
    }
    manifest_path = directory / "run.json"
    write_json(manifest_path, manifest)
    try:
        for name in modes:
            LOGGER.info("Running %s", name)
            details, summary = RUNNERS[name](workspace)
            write_results(directory, name, details, summary)
            manifest["completed"].append(name)
            write_json(manifest_path, manifest)
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", failed_mode=name, error=str(error))
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(manifest_path, manifest)
    return directory


def main(argv: list[str] | None = None) -> int:
    """Parse user-facing options and produce a concise failure message unless debugging."""
    parser = argparse.ArgumentParser(description="Benchmark the components of a RAG system.")
    parser.add_argument(
        "mode",
        choices=(*RUNNERS, "all"),
        help="Choose embeddings, vector-db, llm, or all three suites.",
    )
    parser.add_argument(
        "-c", "--config", required=True, type=Path, help="Path to the TOML settings."
    )
    parser.add_argument("-o", "--output", type=Path, help="Override the configured output root.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show a traceback on failure.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        directory = run(args.mode, args.config, args.output)
    except KeyboardInterrupt:
        print("Evaluation interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        if args.verbose:
            raise
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    print(f"Results: {directory}")
    return 0
